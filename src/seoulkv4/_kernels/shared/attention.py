"""Stream attention on the published global Top-100 packet of each logical Q."""

from seoulkv4._heads import TILE_ROWS
from seoulkv4._kernels.common.core_ranges import core_ranges
from seoulkv4._kernels.common.cb_layout import direct_fp32_config
from seoulkv4._kernels.common.refinement_abi import RefinementCB
from seoulkv4._kernels.stage16 import hybrid_attention as hybrid
from seoulkv4._kernels.stage16.seoulkv4_stage16_fused import attention_compute_ct
from seoulkv4._kernels.shared.pools import program


def outputs(tt, device, layout, dim):
    return [
        tt.allocate_tensor_on_device(
            tt.Shape((layout.blocks, 32, TILE_ROWS, dim)),
            tt.bfloat16,
            tt.ROW_MAJOR_LAYOUT,
            device,
            tt.DRAM_MEMORY_CONFIG,
        )
        for _ in range(layout.n_kv_heads)
    ]


def build(tt, device, stages, static, packets, output, visible_end):
    # Attention reads only the final packets and one compact Q row per
    # logical head. Every Q worker fits at once on the same grid.
    zones = stages[0]["attention_zones"]
    growing = visible_end is not None
    dim = static["kv8"].shape[-1] // 2
    grid = device.compute_with_storage_grid_size()
    queries = [stage["query_prepare"]["compact"] for stage in stages]
    work = [
        (wave, slot, task, lane)
        for wave, stage in enumerate(stages)
        for slot, task in enumerate(stage["tasks"])
        for lane in range(task.rows)
    ]
    if len(work) > min(110, grid.x * grid.y):
        raise ValueError("attention heads exceed the usable worker grid")
    points = [(i % grid.x, i // grid.x) for i in range(len(work))]
    targets = core_ranges(tt, points)
    reads = dict(
        query=queries[0],
        ids=packets,
        dense=static["dense_k"],
        values=static["kv8"],
    )
    rc, rr = (hybrid.RC_GROW, hybrid.RR_GROW) if growing else (hybrid.RC, hybrid.RR)
    if growing:
        reads["visible_end"] = visible_end
    rr = rr.then(hybrid.RESIDENT_SLOT)
    wr = hybrid.WR.then(hybrid.OUTPUT_BLOCK)
    rargs, wargs = tt.RuntimeArgs(), tt.RuntimeArgs()
    addresses = {name: t.buffer_address() for name, t in reads.items()}
    query_bases = [query.buffer_address() for query in queries]
    for (x, y), (wave, slot, task, lane) in zip(points, work, strict=True):
        addresses["query"] = query_bases[wave]
        rargs[x][y] = rr.pack(
            **addresses,
            slot=task.kv,
            head=lane,
            query_slot=slot,
            packet_slot=task.first // TILE_ROWS,
        )
        wargs[x][y] = wr.pack(
            values=addresses["values"],
            output=output[task.kv].buffer_address(),
            slot=task.kv,
            head=lane,
            block=task.block,
        )
    writes = dict(values=static["kv8"], output=output[0])
    configs = (
        tt.ReaderConfigDescriptor(),
        direct_fp32_config(tt, tt.MathFidelity.HiFi2, RefinementCB.EXCHANGE_TILES)
        if hybrid.wide_accumulation(zones)
        else tt.ComputeConfigDescriptor(
            math_fidelity=tt.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        ),
        tt.WriterConfigDescriptor(),
    )
    ct = (
        rc.pack(tt, tensors=reads, context=zones.context, handoff_bytes=768),
        attention_compute_ct(dim),
        hybrid.WC.pack(tt, tensors=writes, context=zones.context),
    )
    kernels = [
        tt.KernelDescriptor(
            kernel_source=src,
            source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=targets,
            compile_time_args=words,
            runtime_args=args,
            config=cfg,
        )
        for src, words, args, cfg in zip(
            hybrid.sources(dim, zones, growing=growing, packets_ready=True),
            ct,
            (rargs, tt.RuntimeArgs(), wargs),
            configs,
            strict=True,
        )
    ]
    cbs = hybrid.circular_buffers(tt, targets, dim, zones, growing)
    return program(
        tt,
        [*reads.values(), *queries[1:], *output],
        tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]),
    )
