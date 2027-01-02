"""Fuse all KV-wide joins into two programs after the resident Stage I loops."""

from math import prod

from seoulkv4._build.dm import allocate
from seoulkv4._kernels.shared.sequence import Flow, Refinement
from seoulkv4._kernels.shared import attention, ingest, pools, rank, score


def prepare(
    tt, device, index, args, layout, static, stages, initial, visible_end, *, names
):
    """Size everything from the index and schedule. Live lengths stay on device."""
    first = stages[0]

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
    stage15, refinement = Flow(), Flow()
    posting = ingest.build(
        tt,
        device,
        layout,
        stages,
        index._spec,
        static,
        inputs[2],
        pieces=staging,
        flow=stage15,
    )
    scores, frontiers, scoring, unions = {}, {}, {}, {}
    placement = Refinement.plan(device, layout, inputs[4], score.groups(stages)[0])
    export = getattr(args, "skv4_debug_indices", False)
    for bits, flow, keep, prefix in (
        (2, stage15, args.skv4_stage15_m, args.skv4_stage15_union_m),
        (4, refinement, args.skv4_stage16_m, args.skv4_stage16_m),
        (8, refinement, args.topk, None),
    ):
        pool = inputs[bits]
        budget = 110 if bits == 2 else placement.score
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
            budget=budget,
        )
        scoring[bits] = score.build(
            tt,
            device,
            index._spec,
            static,
            stages,
            pool,
            scores[bits],
            selection=selection,
            flow=flow,
            schedule=placement if bits != 2 else None,
            inherited=scores.get(4) if bits == 8 else None,
        )
        if prefix is not None:
            unions[bits] = rank.union(
                tt,
                device,
                layout,
                pool,
                frontiers[bits],
                inputs[bits * 2],
                prefix=prefix,
                masks=masks,
                pieces=staging if bits == 2 else None,
                flow=flow,
                budget=budget,
            )

    select = stage15.launch(tt, device, [*posting, scoring[2], *unions[2]], scoring[2])
    op = refinement.launch(
        tt, device, [scoring[4], *unions[4], scoring[8]], scoring[4], twin=True
    )
    packets = frontiers[8]
    output = attention.outputs(tt, device, layout, index._spec.head_dim)
    consumer = attention.build(
        tt, device, stages, static, packets, output, visible_end, schedule=placement
    )
    descs = (op["descriptor"], consumer["descriptor"])
    programs = (
        *initial,
        select,
        pools.program(
            tt,
            op["io"] + consumer["io"],
            tt.ProgramDescriptor(
                kernels=[x for d in descs for x in d.kernels],
                cbs=[x for d in descs for x in d.cbs],
                semaphores=[x for d in descs for x in d.semaphores],
            ),
        ),
    )
    # Prime only the four descriptors that will be captured.
    for op in programs:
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
            coarse_iterations=len(stages) // first["coarse_parallel"],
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
                enabled=True,
                zones=first["attention_zones"].metadata(),
                workers=placement.attention,
                waves=layout.n_heads // placement.attention,
                refinement_workers=placement.score,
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
        "coarse_launches": 1,
        "coarse_iterations": shared["coarse_iterations"],
        "fine_iterations": waves,
        "stage15_candidates": inputs[2].capacity,
        "stage15_page_size": shared["page"],
        "stage15_program_count": 1,
        "stage15_cluster_ingest": {
            "owner": f"one mask per query row and {pools.POSTING_WORKERS // layout.n_kv_heads} posting workers per KV head",
            "program_count": 1,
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
