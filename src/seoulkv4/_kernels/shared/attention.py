"""Stream attention on the published global Top-100 packet of each logical Q."""

from seoulkv4._heads import TILE_ROWS
from seoulkv4._kernels.common.semaphore_layout import cpp_defines
from seoulkv4._kernels.shared.fusion import PacketSignal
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


def build(tt, device, stages, static, packets, output, visible_end, *, schedule=None):
    # Attention reads only the final packets and one compact Q row per
    # logical head. Reuse the dedicated workers across complete waves.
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
    start = schedule.score if schedule else 0
    width = schedule.attention if schedule else len(work)
    waves, tail = divmod(len(work), width)
    if tail or start + width > min(110, grid.x * grid.y):
        raise ValueError("attention heads exceed the usable worker grid")
    points = [(i % grid.x, i // grid.x) for i in range(start, start + width)]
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
    reader, writer = [[[] for _ in points] for _ in range(2)]
    for i, (wave, slot, task, lane) in enumerate(work):
        addresses["query"] = query_bases[wave]
        reader[i % width] += rr.pack(
            **addresses,
            slot=task.kv,
            head=lane,
            query_slot=slot,
            packet_slot=task.first // TILE_ROWS,
        )
        writer[i % width] += wr.pack(
            values=addresses["values"],
            output=output[task.kv].buffer_address(),
            slot=task.kv,
            head=lane,
            block=task.block,
        )
    for (x, y), r, w in zip(points, reader, writer, strict=True):
        rargs[x][y] = r
        wargs[x][y] = w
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
            hybrid.sources(
                dim,
                zones,
                growing=growing,
                packets_ready=True,
                waves=waves if schedule else 0,
                signals=cpp_defines(PacketSignal),
            ),
            ct,
            (rargs, tt.RuntimeArgs(), wargs),
            configs,
            strict=True,
        )
    ]
    cbs = hybrid.circular_buffers(tt, targets, dim, zones, growing)
    sems = [
        tt.SemaphoreDescriptor(
            id=int(PacketSignal.PACKET_BASE) + i, core_ranges=targets, initial_value=0
        )
        for i in range(waves if schedule else 0)
    ]
    return program(
        tt,
        [*reads.values(), *queries[1:], *output],
        tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems),
    )
