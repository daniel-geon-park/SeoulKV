"""Compile a single queue of producers and consumers for multi-tile KV groups."""

from math import prod

from seoulkv4._build.dm import allocate
from seoulkv4._kernels.shared import attention, ingest, pools, rank, score
from seoulkv4._kernels.stage1_coarse.seoulkv4_coarse_score import launch_descriptor
from seoulkv4._kernels.stage1_fine import seoulkv4_stage1_live as stage1_live


def prepare(tt, device, q, index, args, layout, static, first, visible_end):
    """Size everything from the index and schedule. Live lengths stay on device."""
    stages = [first]
    for wave in range(1, len(layout.waves)):
        stages.append(
            stage1_live.prepare(
                tt,
                device,
                q,
                args,
                index=index,
                static_buffers=static,
                wave=wave,
                raw=first["query_prepare"]["raw"],
            )
        )
    names, programs = [], []

    def add(name, op):
        names.append(name)
        programs.append(op)

    parallel = first["coarse_parallel"]
    for wave in range(0, len(stages), parallel):
        batch = stages[wave : wave + parallel]
        launches = [stage["programs"][0] for stage in batch]
        coarse = launches[0]
        if len(launches) > 1:
            # Disjoint Q producers and Coarse trees keep their own signals.
            # Fine consumes each wave with all of its original workers.
            ops = [stage["query_prepare"]["program"] for stage in batch]
            cells = [cell for stage in batch for cell in stage["coarse"]["states"]]
            ops.append(launch_descriptor(tt, cells))
            coarse = pools.program(
                tt,
                [v for item in launches for v in item["io"]],
                tt.ProgramDescriptor(
                    kernels=[v for op in ops for v in op.kernels],
                    cbs=[v for op in ops for v in op.cbs],
                    semaphores=[v for op in ops for v in op.semaphores],
                ),
            )
        add(f"query_prepare_coarse_w{wave}", coarse)
        for i, stage in enumerate(batch, wave):
            add(f"fine_w{i}", stage["programs"][1])
    start = len(programs) if parallel == 1 else 0

    # Per-KV input, in order of increasing score precision. Only the final
    # pool needs the position of each token in the preceding FP32 cache.
    inputs = {
        bits: pools.allocate_pool(tt, device, layout, limit, positions=bits == 8)
        for bits, limit in zip(
            (2, 4, 8), pools.capacities(layout, index._zones, args), strict=True
        )
    }
    # Each compaction publishes its own durable ID list before the next
    # producer can overwrite the transient pages. Stage II is the last reader.
    staging = allocate(
        tt,
        device,
        *pools.staging_shape(layout, index._spec, inputs),
        tt.uint32,
        l1=True,
    )
    bitmap, directory, partials, merge = ingest.build(
        tt, device, layout, stages, index._spec, static, inputs[2], pieces=staging
    )
    add("cluster_bitmap", bitmap)
    add("cluster_directory", directory)
    add("cluster_ingest", partials)
    add("cluster_compact", merge)
    scores, frontiers = {}, {}
    export = getattr(args, "skv4_debug_indices", False)
    for bits, name, keep, prefix in (
        (2, "stage15", args.skv4_stage15_m, args.skv4_stage15_union_m),
        (4, "stage16", args.skv4_stage16_m, args.skv4_stage16_m),
        (8, "stage2", args.topk, None),
    ):
        pool = inputs[bits]
        scores[bits] = score.buffers(
            tt,
            device,
            layout,
            pool,
            bits,
            fused=True,
            export=export,
            partial=staging if bits == 4 else None,
        )
        masks = rank.prefix_masks(tt, device, layout, pool) if bits == 2 else None
        selection, frontiers[bits] = rank.prepare(
            tt,
            device,
            layout,
            pool,
            scores[bits],
            page=args.skv4_stage15_candidates,
            keep=keep,
            masks=masks,
            prefix=prefix or 0,
            export_ranks=export,
        )
        launch = score.build(
            tt,
            device,
            index._spec,
            static,
            stages,
            pool,
            scores[bits],
            selection=selection,
            inherited=scores.get(4) if bits == 8 else None,
        )
        add(f"{name}_score_select", launch)
        if prefix is not None:
            join = rank.union(
                tt,
                device,
                layout,
                pool,
                frontiers[bits],
                inputs[bits * 2],
                prefix=prefix,
                masks=masks,
                pieces=staging if bits == 2 else None,
            )
            add(f"{name}_gather", join[0])
            add(f"{name}_union", join[1])

    packets = frontiers[8]
    output = attention.outputs(tt, device, layout, index._spec.head_dim)
    add(
        "attention",
        attention.build(tt, device, stages, static, packets, output, visible_end),
    )
    # Stage I has already executed during preparation. Initialize the remainder
    # before capture, without a host read between dependent programs.
    for op in programs[start:]:
        op["run"]()
    tt.synchronize_device(device)
    return {
        "ttnn": tt,
        "device": device,
        "layout": layout,
        "stage1_state": first,
        "stages": stages,
        "shared": dict(
            names=names,
            programs=programs,
            pools=inputs,
            scores=scores,
            frontiers=frontiers,
            page=args.skv4_stage15_candidates,
            m15=args.skv4_stage15_m,
            prefix=args.skv4_stage15_union_m,
            m16=args.skv4_stage16_m,
        ),
        "kv8": static["kv8"],
        "visible_end": visible_end,
        "group": layout.group,
        "slots": layout.n_kv_heads,
        "n_conc": args.n_conc,
        "n_kv_heads": layout.n_kv_heads,
        "head_dim": index._spec.head_dim,
        "context": index._zones.context,
        "topk": args.topk,
        "selector": dict(
            outputs=output,
            handoff_tensor=packets,
            debug_indices=packets if args.skv4_debug_indices else None,
            attention_overlap=dict(
                enabled=False, zones=first["attention_zones"].metadata()
            ),
        ),
    }


def metadata(state):
    shared, layout = state["shared"], state["layout"]
    waves = len(state["stages"])
    inputs = shared["pools"]
    return {
        "implementation": "Fine CID union per KV, fused scoring and paged selection, score-reuse attention",
        "score_select_fused": True,
        "score_handoff": "BF16 producer CB to rank CB via NoC",
        "trace_programs": list(shared["names"]),
        "full_chain_program_count": len(shared["programs"]),
        "query_waves": waves,
        "coarse_launches": sum(
            x.startswith("query_prepare_coarse_w") for x in shared["names"]
        ),
        "stage15_candidates": inputs[2].capacity,
        "stage15_page_size": shared["page"],
        "stage15_program_count": sum(
            name.startswith(("cluster_", "stage15_")) for name in shared["names"]
        ),
        "stage15_cluster_ingest": {
            "owner": f"one mask per query row and {pools.POSTING_WORKERS // layout.n_kv_heads} posting workers per KV head",
            "program_count": 4,
            "dedup": "union of selected CIDs in global posting order",
        },
        "stage15_per_head": shared["m15"],
        "stage15_union_per_head": shared["prefix"],
        "stage16_candidates": inputs[4].capacity,
        "stage16_per_head": shared["m16"],
        "stage16_dynamic_input_count": True,
        "stage2_candidates": inputs[8].capacity,
        "stage2_score_dtype": "BF16",
        "stage2_intermediate_scores": "FP32 partials in L1",
        "stage2_partial_bytes": layout.n_heads * inputs[4].stride * 4,
        "staging_l1_bytes": prod(shared["scores"][4].partial.shape) * 4,
        "score_bytes": sum(
            prod(item.rows.shape) * 2
            for item in shared["scores"].values()
            if item.rows is not None
        ),
        "candidate_pool_scope": "KV-wide across all Q tiles and waves",
        "attention_overlap": state["selector"]["attention_overlap"],
        "topk": state["topk"],
        "missing_stages": [],
    }
