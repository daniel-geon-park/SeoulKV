"""Assemble the SeoulKV4 device programs."""

from math import prod
import os
import torch

from seoulkv4 import _payload
from seoulkv4._heads import HeadLayout, TILE_ROWS
from seoulkv4._spec import middle_page_bytes
from seoulkv4._kernels.common.query_metadata import check_query_errors
from seoulkv4._kernels.query_prepare import abi as query_prepare_abi
from seoulkv4._kernels.stage1_fine import seoulkv4_stage1_live as stage1_live
from seoulkv4._kernels.stage15 import seoulkv4_stage15_fused as fused_stage15
from seoulkv4._kernels.stage16 import seoulkv4_stage16_fused as fused_stage16

PRODUCTION_PROGRAMS = (
    "query_prepare_coarse",
    "fine",
    "stage15",
    "refinement_attention",
)


def _ttnn():
    try:
        import ttnn
    except ImportError as exc:
        raise RuntimeError(
            "SeoulKV4 requires a caller-supplied Blackhole TTNN runtime (validated with 0.77.0)"
        ) from exc
    return ttnn


def _chain_mark(message):
    if os.environ.get("SKV4_CHAIN_DEBUG") == "1":
        print(f"[skv4-chain] {message}", flush=True)


def _length_page(tt, end):
    words = torch.zeros((1, 16), dtype=torch.int32)
    words[0, 0] = end
    return tt.from_torch(words, dtype=tt.uint32, layout=tt.ROW_MAJOR_LAYOUT)


def update_visible_length(state, zones):
    tt = state["ttnn"]
    tt.copy_host_to_device_tensor(
        _length_page(tt, zones.context - zones.padding), state["visible_end"]
    )
    for stage in state.get("stages", (state["stage1_state"],)):
        stage["attention_zones"] = zones
    state["selector"]["attention_overlap"]["zones"] = zones.metadata()


def _visible_end(ttnn, device, args):
    visible_end = None
    if args.append_enabled:
        visible_end = ttnn.to_device(
            _length_page(ttnn, args.visible_length),
            device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return visible_end


def initialize(ttnn, device, q, index, args):
    context, d = index._zones.context, index._spec.head_dim
    layout = HeadLayout(args.n_heads, args.n_kv_heads)
    group = TILE_ROWS
    slots = layout.n_kv_heads
    n = group * args.skv4_stage15_union_m

    static = index._materialize(ttnn, device)
    if static["residual2"].shape[-1] != middle_page_bytes(d // 4):
        raise ValueError(
            "Stage 1.6 middle-plane storage has the wrong physical page size"
        )
    if layout.requires_tile_join:
        from seoulkv4._kernels.stage1_coarse.seoulkv4_coarse_score import (
            prepare_operands,
        )

        static = prepare_operands(ttnn, device, static, d)
    from seoulkv4._kernels.shared import stage1

    stages, initial = stage1.prepare(ttnn, device, q, index, args, layout, static)
    stage1_state = stages[0]
    if layout.requires_tile_join:
        from seoulkv4._kernels.shared import pipeline

        state = pipeline.prepare(
            ttnn,
            device,
            index,
            args,
            layout,
            static,
            stages,
            initial,
            _visible_end(ttnn, device, args),
            names=PRODUCTION_PROGRAMS,
        )
        state["shared"]["coarse_key_bytes"] = sum(
            prod(cell["expanded"].shape)
            for cell in static["coarse"]
            if "expanded" in cell
        )
        check_status(state)
        state["programs"] = tuple(state["shared"]["programs"])
        return state
    for program in initial:
        program["run"]()
    ttnn.synchronize_device(device)
    candidates = stage1_state["candidates"]
    stage15_cluster_lookup = stage1_state["cluster_ids"]

    stage16_inputs = {
        "residual2": static["residual2"],
        "residual4": static["residual4"],
        "prefix2": None,
    }
    if args.skv4_debug_indices:
        # The host mirror is only needed to verify the live L1 rows.
        cells, payload = index._reference_bundle()
        prefix = _payload.reference_prefix(cells, payload)
        stage16_inputs["prefix2"] = prefix
        stage16_inputs["reference_prefix2_token"] = prefix.reshape(
            slots * context, d // 4
        )
    prepared_query = stage1_state["query_prepare"]
    stage16_inputs["q15"] = prepared_query["stage15"]
    kv8 = static["kv8"]
    # One compact L1 Q allocation serves every slot. The attention reader
    # uses global (slot,head) rows and builds its padded CB locally.
    q_sparse = [prepared_query["compact"]] * slots

    selector15 = fused_stage15.build_stage15(
        ttnn,
        device,
        stage16_inputs["q15"],
        stage16_inputs["prefix2"],
        stage15_cluster_lookup,
        slots=slots,
        context=context,
        n15=args.skv4_stage15_candidates,
        m15=args.skv4_stage15_m,
        union_m15=args.skv4_stage15_union_m,
        workers=args.skv4_stage15_workers,
        debug_snapshots=args.skv4_debug_indices,
        posting_lists=stage1_state["cells"],
        static_postings=[{"stats": dict(p)} for p in index._spec.postings],
        posting_bound_fn=index._posting_bound,
        device_postings=static["postings"],
        scratch_in_dram=args.append_enabled,
        middle_plane=None if args.append_enabled else static["residual2"],
        status=prepared_query["status"],
    )
    lookup = selector15["ids"]
    # The common per-head-control ABI still reserves this accessor. Union
    # kernels never read it, so reuse an existing L1 tensor.
    stage16_inputs["scores2"] = lookup
    stage16_inputs["union_inputs"] = {
        "dense_k": static["dense_k"],
        "prefix2": selector15["prefix2"],
        "query": prepared_query["matrix"],
        "input_counts": selector15["union_counts"],
        "live_mask": layout.tiles[0].mask,
        "local_middle": selector15["local_middle"],
    }
    visible_end = _visible_end(ttnn, device, args)
    selector = fused_stage16.build_full_stage16(
        ttnn,
        device,
        # The inherited `sq` accessor is unused by union kernels. Reuse
        # the existing compact allocation rather than allocate dead Q.
        prepared_query["compact"],
        stage16_inputs["residual2"],
        stage16_inputs["residual4"],
        lookup,
        stage16_inputs["scores2"],
        q_sparse,
        kv8,
        slots=slots,
        context=context,
        n16=n,
        m16=args.skv4_stage16_m,
        workers=4,
        local_m=args.skv4_stage16_local_m,
        group=group,
        topk=args.topk,
        debug_indices=args.skv4_debug_indices,
        profile_stop=10,
        sfpu_planes=8,
        per_head_input=False,
        union_inputs=stage16_inputs["union_inputs"],
        attention_zones=stage1_state["attention_zones"],
        visible_end=visible_end,
    )
    # Compile and initialize the complete direct-launch chain.
    _chain_mark("prepare A enqueue")
    selector15["run"]()
    _chain_mark("prepare A synchronize")
    ttnn.synchronize_device(device)
    stage1_live.verify_initial(ttnn, stage1_state, selector15)
    _chain_mark("prepare A complete; B enqueue")
    selector["run"]()
    _chain_mark("prepare B synchronize")
    ttnn.synchronize_device(device)
    _chain_mark("prepare B complete")
    return {
        "ttnn": ttnn,
        "programs": (*initial, selector15, selector),
        "stage1_state": stage1_state,
        "device": device,
        "kv8": kv8,
        "q_sparse": q_sparse,
        "candidates": candidates,
        "layout": layout,
        "group": layout.group,
        "slots": slots,
        "n_conc": args.n_conc,
        "n_kv_heads": args.n_kv_heads,
        "head_dim": d,
        "context": context,
        "topk": args.topk,
        "selector": selector,
        "visible_end": visible_end,
        "selector15": selector15,
        "stage16_inputs": stage16_inputs,
    }


def bind_query(state, q, args):
    expected = (state["n_conc"], 1, args.n_heads, state["head_dim"])
    if tuple(q.shape) != expected:
        raise ValueError(
            f"unexpected SeoulKV4 query shape {tuple(q.shape)}, expected {expected}"
        )
    stage1_live.bind_query(state["ttnn"], state["stage1_state"], q)


def enqueue(state):
    for name, op in zip(PRODUCTION_PROGRAMS, state["programs"], strict=True):
        _chain_mark(f"enqueue {name}")
        op["run"]()


def _derived_query_bytes(query):
    """Logical L1 output payload, excluding the raw input, static data and CBs."""
    operands = (
        *query["coarse"],
        *query["fine"],
        query["stage15"],
        query["matrix"],
        query["compact"],
    )
    # BF16 operands and byte-addressed norm/sum pages.
    return 2 * sum(prod(t.shape) for t in operands) + sum(
        prod(t.shape) for t in query["norm"]
    )


def metadata(state):
    zones = state["stage1_state"]["attention_zones"]
    dense = zones.dense_count
    d = state["head_dim"]
    from seoulkv4._spec import dense_pages

    stored = dense_pages(dense + zones.padding) * 2
    scratch_tier = "GDDR" if state.get("visible_end") is not None else "L1"
    layout = state["layout"]
    query_bytes = layout.n_heads * 2 * d
    query = state["stage1_state"]["query_prepare"]
    device_query = query.get("binding_source") == "device"
    implementation = (
        "Stage 1.5 -> source-owned GQA union -> matrix Stage 1.6 -> "
        "union matrix Stage II -> sparse attention"
    )
    common = {
        "implementation": (
            "Live Stage-I coarse -> runtime-dynamic merged Fine (cluster IDs) -> "
            "Stage1.5 CSR ingestion -> " + implementation
        ),
        "n_heads": layout.n_heads,
        "n_kv_heads": layout.n_kv_heads,
        "tiles_per_kv": layout.blocks,
        "attention_zones": zones.metadata(),
        "attention_score_reuse": 100,
        "attention_qk_tokens": dense,
        "attention_handoff_bytes_per_head": 768,
        "attention_key_storage": "dense FP8 K only, Stage II scores for retrieval",
        "attention_value_storage": "FP8 V pairs",
        "attention_stream_chunks": (dense + 127) // 128 + 1,
        "fp8_kv_bytes": layout.n_kv_heads * (zones.context + stored) * d,
        "fp8_k_bytes_saved": layout.n_kv_heads * (zones.context - stored) * d,
        "attention_t2_payload_bytes": (
            (2 * dense + 100)
            * state["n_conc"]
            * state["n_kv_heads"]
            * state["group"]
            * state["head_dim"]
        ),
        "device": "Blackhole p150a",
        "stage1": stage1_live.metadata(state["stage1_state"]),
        "query_preparation_included": True,
        "trace_programs": list(PRODUCTION_PROGRAMS),
        "query_binding": {
            "source": "device" if device_query else "host",
            "host_uploads_per_invocation": 0 if device_query else 1,
            "host_query_bytes": 0 if device_query else query_bytes,
            "device_query_payload_bytes": query_bytes if device_query else 0,
            "raw_query_tier": "T2/GDDR",
            "derived_query_tier": "T1/L1",
            "derived_query_bytes": _derived_query_bytes(query),
            "static_scale_bytes": (
                query_prepare_abi.scale_shape(layout.n_kv_heads)[0]
                * query_prepare_abi.SCALE_PAGE_BYTES
            ),
            "static_zero_bytes": 0,
            "attention_input": f"compact {2 * state['head_dim']}-B L1 row/head; diagonal CB built locally",
        },
        "implemented_stages": [
            "stage1_coarse",
            "stage1_fine",
            "stage1.5",
            "stage1.6",
            "stage2",
            "sparse_attention",
        ],
    }
    if "shared" in state:
        from seoulkv4._kernels.shared import pipeline

        stages = state["stages"]
        parallel = stages[0]["coarse_parallel"]
        common["stage1"]["program_count"] = len(state["stage1_state"]["programs"])
        # Keep the first-launch placement and expose all per-wave counts
        # separately. Uneven codebooks can clip different slot groups.
        common["stage1"]["query_prepare_workers"] = sum(
            len(stage["query_prepare"]["core_points"]) for stage in stages[:parallel]
        )
        common["stage1"]["coarse_worker_groups"] = [
            size
            for stage in stages[:parallel]
            for size in stage["coarse_worker_groups"]
        ]
        common["stage1"]["wave_coarse_worker_groups"] = [
            stage["coarse_worker_groups"] for stage in stages
        ]
        common["stage1"]["coarse_operand_l1_bytes"] = state["shared"][
            "coarse_key_bytes"
        ]
        common["stage1"]["wave_slots"] = [len(stage["tasks"]) for stage in stages]
        common["query_binding"]["derived_query_bytes"] = sum(
            _derived_query_bytes(stage["query_prepare"]) for stage in stages
        )
        return {**common, **pipeline.metadata(state)}
    return {
        **common,
        "stage15_input": "cluster IDs/counts from Fine; deduplicate token/mate headers before reading prefix rows",
        "stage15_cluster_ingest": {
            "owner": "stage1.5",
            "spill": 2,
            "program_count": 0,  # embedded reader phase, not an extra launch
            "reader_groups": len(state["selector15"]["cluster_ingest"]["parts"]),
            "internal_l1_tensor_count": state["selector15"]["cluster_ingest"][
                "internal_l1_tensor_count"
            ],
            "status": state["selector15"].get("cluster_ingest_status"),
            "dedup": "local spill2 mate ownership with selected-cluster bitmap; first-occurrence order",
            "key_prefix_bytes": state["head_dim"] // 4,
            "prefix_block_rows": state["selector15"]["stage15_prefix_block_rows"],
            "prefix_fetch_bytes": state["selector15"]["stage15_prefix_fetch_bytes"],
            "internal_l1_page_bytes": (
                state["selector15"]["cluster_ingest"]["prefix_page_bytes"]
                if scratch_tier == "L1"
                else 0
            ),
            "scorer_logical_block_bytes": state["head_dim"],
            "scorer_scratch_block_bytes": 256,
            "ingest_kind": state["selector15"]["cluster_ingest"]["kind"],
            "ingest_workers_per_cell": state["selector15"]["cluster_ingest"].get(
                "workers_per_cell"
            ),
            "ingest_handoff": "bulk ID spans to scorers, token-major prefix delivery to packed input CB",
            "gddr_request": "one metadata block per nonempty cluster, one prefix block per run per scorer",
            "status_columns": [
                "unique_keys",
                "error",
                "postings",
                "clusters",
                "prefix_bytes",
                "metadata_read_bytes",
                "metadata_requests",
                "start_low",
                "start_high",
                "end_low",
                "end_high",
                "prefix_requests",
            ],
            "cluster_layout": state["selector15"]["cluster_ingest"]["layouts"],
            "input_prefix_verified": state["selector15"]["cluster_ingest"].get(
                "input_prefix_verified", False
            ),
            "direct_count_verified": state["selector15"]["cluster_ingest"].get(
                "direct_count_verified", False
            ),
            "scorer_query_source": "L1",
            "fused_with_scorer": state["selector15"]["cluster_ingest_fused"],
        },
        "stage15_candidates": state["selector15"]["stage15_candidates"],
        "stage15_program_count": state["selector15"]["program_count"],
        "full_chain_program_count": (
            state.get("selector", {}).get("program_count", 1)
            + state["selector15"]["program_count"]
            + state["stage1_state"]["program_count"]
        ),
        "stage15_output_tensor_count": state["selector15"].get(
            "persistent_tensor_count"
        ),
        "stage15_middle_tiles_per_reader": state["selector15"][
            "middle_tiles_per_reader"
        ],
        "stage15_debug_snapshot_tensor_count": state["selector15"].get(
            "snapshot_tensor_count"
        ),
        "stage15_scratch_bytes_per_core": state["selector15"].get(
            "scratch_bytes_per_core"
        ),
        "stage15_retained_input_bytes_per_core": state["selector15"].get(
            "retained_input_bytes_per_core"
        ),
        "stage15_per_head": state["selector15"]["stage15_per_head"],
        "stage15_union_per_head": state["selector15"]["stage15_union_per_head"],
        "stage15_candidate_shards": state["selector15"]["stage15_shards"],
        "stage15_cluster_fetch_bytes": state["selector15"][
            "stage15_cluster_fetch_bytes"
        ],
        "stage15_keys_per_packed_tile": state["selector15"][
            "stage15_keys_per_packed_tile"
        ],
        "stage15_compact_query_tiles": state["selector15"][
            "stage15_compact_query_tiles"
        ],
        "stage15_aggregate_centering": state["selector15"][
            "stage15_aggregate_centering"
        ],
        "stage15_worker_cores_per_slot": state["selector15"][
            "spatial_workers_per_slot"
        ],
        "stage15_handoff": f"source-owned GQA union in {scratch_tier}; balanced live Stage-1.6 output",
        "stage15_selection": (
            "matrix scorers assemble W shard rows per head; local TopK-XL emits "
            "native score/position payloads without a scalar remap program. "
            "W-way payload merge emits top-2048/head; only the first "
            f"{state['selector15']['stage15_union_per_head']}/head enter the "
            "variable GQA union. Each head builds one bitmap; original scorers "
            "combine their source slices "
            "and compact cached prefixes; source counts balance four "
            "output partitions without score routing or candidate loss"
        ),
        "stage15_scoring": state["selector15"]["stage15_scoring"],
        "stage15_record_layout": state["selector15"].get(
            "stage15_record_layout", "key-major"
        ),
        "stage15_conversion_epoch": state["selector15"].get("stage15_conversion_epoch"),
        "stage15_conversion_batch": state["selector15"].get(
            "stage15_conversion_batch", 1
        ),
        "stage15_early_compact": state["selector15"].get(
            "stage15_early_compact", False
        ),
        "stage15_head_ready": state["selector15"].get("stage15_head_ready", False),
        "stage15_shared_query": state["selector15"].get("stage15_shared_query", False),
        "stage15_gddr_policy": state["selector15"]["stage15_gddr_policy"],
        "stage15_gather_batch": state["selector15"].get("stage15_gather_batch", 0),
        "stage15_frontier_ready": state["selector15"].get(
            "stage15_frontier_ready", False
        ),
        "stage15_early_bitmap": state["selector15"].get("stage15_early_bitmap", False),
        "stage15_prefix_delivery": state["selector15"]["stage15_prefix_delivery"],
        "stage15_route_l1_bytes": state["selector15"]["stage15_route_l1_bytes"],
        "stage15_packed_cache_l1_bytes": state["selector15"][
            "stage15_packed_cache_l1_bytes"
        ],
        "stage15_candidate_cache_l1_bytes": state["selector15"][
            "stage15_candidate_cache_l1_bytes"
        ],
        "stage15_scorer_shards": state["selector15"]["stage15_scorer_shards"],
        "stage2_input": "GQA union partitioned by original key shard",
        "stage16_input": f"source-owned {scratch_tier} union IDs + packed upper bits; no inherited scores",
        "stage16_input_count": "live balanced Stage-1.5 union count",
        "stage16_candidates": state["selector"]["stage16_candidates"],
        "stage16_dynamic_input_count": state.get("selector", {}).get(
            "stage16_dynamic_input_count", False
        ),
        "stage16_schedule": state.get("selector", {}).get("stage16_schedule", {}),
        "refinement_fusion": {
            "program_count": 1,
            "frontier_publication_ranks": state["selector"][
                "frontier_publication_ranks"
            ],
            "cb_bytes_per_core": state["selector"]["fusion_cb_bytes"],
            "list_packet_bytes": state["selector"]["list_packet_bytes"],
            "attention_separate_program": False,
            "attention_clean_compute_state": True,
        },
        "attention_overlap": state["selector"].get("attention_overlap"),
        "union_boundary": state.get("selector", {}).get(
            "union_boundary", "union-complete"
        ),
        "stage15_deferred_unswizzle": False,
        "stage15_deferred_prefetch": False,
        "stage16_per_head": state["selector"]["stage16_per_head"],
        "stage16_local_per_shard": state["selector"]["stage16_local_per_shard"],
        "stage2_candidates": f"dynamic union, at most {layout.group}*M16",
        "stage2_kernel": "fused-stage15",
        "program_count": state.get("selector", {}).get("program_count"),
        "stage16_scoring": state.get("selector", {}).get("stage16_scoring"),
        "stage16_gather": state.get("selector", {}).get("stage16_gather"),
        "stage16_middle_page_bytes": int(
            state["stage16_inputs"]["residual2"].shape[-1]
        ),
        "stage16_merge": state.get("selector", {}).get("stage16_merge"),
        "stage16_frontier_packet_bytes": state.get("selector", {}).get(
            "stage16_frontier_packet_bytes"
        ),
        "stage16_frontier_packets_per_slot": state.get("selector", {}).get(
            "stage16_frontier_packets_per_slot"
        ),
        "stage16_profile5_payload": state.get("selector", {}).get(
            "stage16_profile5_payload"
        ),
        "stage16_score_exchange_bytes_per_slot": state.get("selector", {}).get(
            "stage16_score_exchange_bytes"
        ),
        "stage16_score_exchange_remote_bytes_per_slot": state.get("selector", {}).get(
            "stage16_score_exchange_remote_bytes"
        ),
        "dispatch_mode": state.get("selector", {}).get("dispatch_mode"),
        "inter_program_handoff": (
            "interleaved L1 metadata: fused refinement -> attention top-100 IDs; "
            "separate compact L1 middle-bit pages; upper bits reuse Stage-1.5 L1"
            if state.get("selector", {}).get("program_count", 1) >= 2
            else None
        ),
        "retained_refinement_l1_bytes": (
            state.get("selector", {}).get("handoff_l1_bytes", 0)
            + state.get("selector", {}).get("middle_cache_l1_bytes", 0)
        ),
        "inter_program_handoff_l1_bytes": 0,
        "inter_program_metadata_l1_bytes": 0,
        "intra_program_topk_handoff": f"768B/head {scratch_tier} IDs and BF16 scores; one ready notification/head to clean attention workers",
        "stage16_middle_cache_l1_bytes": state.get("selector", {}).get(
            "middle_cache_l1_bytes", 0
        ),
        "stage2_middle_source": state.get("selector", {}).get("stage2_middle_source"),
        "union_profile_phase": "full",
        "stage2_workers_per_slot": 4,
        "stage2_k_dtype": "retained upper bits + low nibble -> two exact BF16 matrix operands",
        "direct_code_scoring": False,
        "direct_tile_assembly": True,
        "decode_maps": None,
        "stage2_stream_topk": state.get("selector", {}).get("stage2_stream_topk", True),
        "stage2_local_selection": state.get("selector", {}).get(
            "stage2_local_selection"
        ),
        "stage2_decode_partition": (
            "four candidate-quarter workers per original shard; decode each union key once, "
            "score four queries per FPU matmul, transpose score quarters to four symmetric "
            "head-local TopK-XL workers"
        ),
        "stage2_score_dtype": "BF16",
        "topk": state["topk"],
        "attention_kv_dtype": "FP8_E4M3 dense K and all V, BF16 retrieval scores",
        "candidate_pool_scope": "Stage-1.5 GQA union, then Stage-1.6/Stage-II GQA union",
        "stage16_handoff": state.get("selector", {}).get("stage16_handoff"),
        "stage2_prefix_handoff_l1_bytes": (
            state["selector15"]["stage15_prefix_bytes"] if scratch_tier == "L1" else 0
        ),
        "stage16_partition": "source-ordered deduplicated union balanced by live count across four workers",
        "stage16_local_selection": (
            "matrix score quarters return to one worker per GQA head; local TopK-XL; "
            "direct native sorted frontier -> head-root merge"
        ),
        "missing_stages": [],
        "stage2_intercore_noc": (
            f"Stage1.6 frontier per slot: {state['selector']['stage16_frontier_packets_per_slot']} x "
            f"{state['selector']['stage16_frontier_packet_bytes']} B direct native packets; "
            "winner counts select local shard prefixes; Stage II sends local top100 frontiers to head roots"
        ),
        "stage2_intermediate_scores": "L1 only",
        "topk_handoff": f"persistent {scratch_tier} final ID and score mailbox inside fused refinement/attention",
    }


def check_status(state):
    """Read compact sticky status only at an explicit host synchronization."""
    if "shared" in state:
        pools = state["shared"]["pools"]
        counts = pools[8].counts
    elif "selector15" in state:
        counts = state["selector15"]["cluster_ingest"]["counts"]
    else:
        return
    tt = state["ttnn"]
    packet = tt.to_torch(counts).reshape(-1, 16)
    if (packet[:, 1] != 0).any():
        # An error belongs to all work since the previous synchronization.
        # Acknowledge it only once the host has observed the entire packet.
        # Keep captured tensor addresses stable and leave successful runs alone.
        report = packet[:, :2].tolist()
        reset = [counts]
        if "shared" in state:
            report = (
                tt.to_torch(pools[2].counts).long().reshape(-1, 16)[:, [3, 1]].tolist()
            )
            reset = [pool.counts for pool in pools.values()]
            reset.extend(stage["query_prepare"]["status"] for stage in state["stages"])
        for tensor in reset:
            clear = tt.from_torch(
                torch.zeros(tuple(tensor.shape), dtype=torch.int32),
                dtype=tt.uint32,
                layout=tt.ROW_MAJOR_LAYOUT,
            )
            tt.copy_host_to_device_tensor(clear, tensor)
        tt.synchronize_device(state["device"])
        check_query_errors(report)
        if "shared" in state:
            raise RuntimeError(
                f"SeoulKV4 shared selection error (candidate capacity {pools[2].capacity}, "
                f"ingest counts/errors {report}, final status {packet[:, :4].tolist()})"
            )
        raise RuntimeError(f"SeoulKV4 ingestion error: {report}")
