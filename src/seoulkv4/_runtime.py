"""Assemble the SeoulKV4 device programs."""

from math import prod
import os
import torch

from seoulkv4._heads import HeadLayout
from seoulkv4._spec import middle_page_bytes
from seoulkv4._kernels.common.query_metadata import check_query_errors
from seoulkv4._kernels.query_prepare import abi as query_prepare_abi
from seoulkv4._kernels.stage1_fine import seoulkv4_stage1_live as stage1_live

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
    d = index._spec.head_dim
    layout = HeadLayout(args.n_heads, args.n_kv_heads)

    static = index._materialize(ttnn, device)
    if static["residual2"].shape[-1] != middle_page_bytes(d // 4):
        raise ValueError(
            "Stage 1.6 middle-plane storage has the wrong physical page size"
        )

    from seoulkv4._kernels.stage1_coarse.seoulkv4_coarse_score import (
        prepare_operands,
    )

    static = prepare_operands(ttnn, device, static, d)
    from seoulkv4._kernels.shared import stage1

    stages, initial = stage1.prepare(ttnn, device, q, index, args, layout, static)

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
        prod(cell["expanded"].shape) for cell in static["coarse"] if "expanded" in cell
    )
    check_status(state)
    state["programs"] = tuple(state["shared"]["programs"])
    return state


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
    layout = state["layout"]
    query_bytes = layout.n_heads * 2 * d
    query = state["stage1_state"]["query_prepare"]
    device_query = query.get("binding_source") == "device"
    common = {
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
        size for stage in stages[:parallel] for size in stage["coarse_worker_groups"]
    ]
    common["stage1"]["wave_coarse_worker_groups"] = [
        stage["coarse_worker_groups"] for stage in stages
    ]
    common["stage1"]["coarse_operand_l1_bytes"] = state["shared"]["coarse_key_bytes"]
    common["stage1"]["wave_slots"] = [len(stage["tasks"]) for stage in stages]
    common["query_binding"]["derived_query_bytes"] = sum(
        _derived_query_bytes(stage["query_prepare"]) for stage in stages
    )
    return {**common, **pipeline.metadata(state)}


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
