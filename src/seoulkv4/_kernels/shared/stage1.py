"""Batch Stage I launch descriptors over the same physical workers."""

from enum import IntEnum

from seoulkv4._kernels.common.core_ranges import core_ranges
from seoulkv4._kernels.shared.pools import program


class Signal(IntEnum):
    WAVE = 15


def _role(tt, config):
    if isinstance(config, tt.ComputeConfigDescriptor):
        return "compute"
    if isinstance(config, tt.ReaderConfigDescriptor):
        return "reader"
    if isinstance(config, tt.WriterConfigDescriptor):
        return "writer"
    return (
        "reader" if config.processor == tt.DataMovementProcessor.RISCV_1 else "writer"
    )


def _workers(tt, desc):
    workers = {}
    for kernel in desc.kernels:
        role = _role(tt, kernel.config)
        for rect in kernel.core_ranges.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    slot = (x, y), role
                    if slot in workers:
                        raise ValueError("multiple kernels on one Stage I worker")
                    workers[slot] = kernel
    return workers


def pack(rows):
    """Store an invariant word once. Varying operands are contiguous by wave."""
    width = max(len(r) for seq in rows for r in seq)
    for seq in rows:
        for row in seq:
            row.extend([0] * (width - len(row)))
    varying = sorted(
        {
            i
            for seq in rows
            for row in seq[1:]
            for i, x in enumerate(row)
            if x != seq[0][i]
        }
    )
    fixed = [i for i in range(width) if i not in varying]
    offsets = [0] * width
    for k, i in enumerate(fixed + varying):
        offsets[i] = k + (len(varying) << 16 if k >= len(fixed) else 0)
    data = [
        [seq[0][i] for i in fixed] + [r[i] for r in seq for i in varying]
        for seq in rows
    ]
    return offsets, data


def repeat(tt, device, launches):
    if len(launches) == 1:
        return launches[0]
    desc = launches[0]["descriptor"]
    passes = [_workers(tt, op["descriptor"]) for op in launches]
    if any(w.keys() != passes[0].keys() for w in passes):
        raise ValueError("Stage I waves have different active workers")
    workers = sorted({coord for coord, _ in passes[0]}, key=lambda p: (p[1], p[0]))
    index = {p: i for i, p in enumerate(workers)}
    coords = [device.worker_core_from_logical_core(tt.CoreCoord(*p)) for p in workers]
    peers = [c.x | c.y << 8 for c in coords]
    groups = {}
    for (point, role), kernel in passes[0].items():
        seq = [table[point, role] for table in passes]
        if any(
            k.kernel_source != kernel.kernel_source
            or k.compile_time_args != kernel.compile_time_args
            or k.defines != kernel.defines
            for k in seq[1:]
        ):
            raise ValueError(f"Stage I wave signature changed on {point} {role}")
        groups.setdefault((id(kernel), role), []).append((point, seq))
    kernels = []
    for (_, role), tasks in groups.items():
        kernel = tasks[0][1][0]
        rows = [[list(k.runtime_args[x][y]) for k in seq] for (x, y), seq in tasks]
        offsets, packed = pack(rows)
        args = tt.RuntimeArgs()
        mover = role != "compute"
        width = len(packed[0])
        if width + int(mover) > 341:
            raise ValueError("Stage I runtime argument overflow")
        for (point, _), words in zip(tasks, packed, strict=True):
            if mover:
                words.append(index[point])
            args.append(tt.CoreCoord(*point), words)
        ct = list(kernel.compile_time_args)
        params = dict(
            SKV4_CODEGEN_WAVES=len(launches),
            SKV4_WAVE_MAP=len(ct),
            SKV4_WAVE_RANK=width,
            SKV4_WAVE_PEERS=len(ct) + len(offsets),
            SKV4_WAVE_SIZE=len(peers),
            SKV4_WAVE_GROUP=device.compute_with_storage_grid_size().x,
            SKV4_CODEGEN_WAVE_DM=int(mover),
            SKV4_CODEGEN_WAVE_WRITER=int(role == "writer"),
            SKV4_SEM_WAVE=int(Signal.WAVE),
        )
        kernels.append(
            tt.KernelDescriptor(
                kernel_source=kernel.kernel_source,
                source_type=kernel.source_type,
                core_ranges=kernel.core_ranges,
                compile_time_args=ct + offsets + (peers if mover else []),
                defines=[*kernel.defines, *((k, str(v)) for k, v in params.items())],
                runtime_args=args,
                config=kernel.config,
            )
        )
    fence = tt.SemaphoreDescriptor(
        id=int(Signal.WAVE),
        core_ranges=core_ranges(tt, workers),
        initial_value=0,
    )
    return program(
        tt,
        [t for op in launches for t in op["io"]],
        tt.ProgramDescriptor(
            kernels=kernels, cbs=desc.cbs, semaphores=[*desc.semaphores, fence]
        ),
    )


def logical_order(layout, stages):
    """Expose Fine IDs and stage diagnostics in the same order as Q pages."""
    if layout.resident_waves == layout.waves:
        return stages
    owner = {task: (s, i) for s in stages for i, task in enumerate(s["tasks"])}
    result = []
    for stage, tasks in zip(stages, layout.waves, strict=True):
        slots = [owner[task] for task in tasks]
        ordered = dict(stage, tasks=tasks)
        for name in ("fine", "cells", "cluster_ids"):
            ordered[name] = [s[name][i] for s, i in slots]
        ordered["coarse"] = dict(
            stage["coarse"], states=[s["coarse"]["states"][i] for s, i in slots]
        )
        query = dict(stage["query_prepare"], tasks=tasks)
        for name in ("coarse", "norm", "fine"):
            query[name] = [s["query_prepare"][name][i] for s, i in slots]
        ordered["query_prepare"] = query
        result.append(ordered)
    return result


def prepare(tt, device, q, index, args, layout, static):
    from seoulkv4._kernels.stage1_coarse.seoulkv4_coarse_score import launch_descriptor
    from seoulkv4._kernels.stage1_fine import seoulkv4_stage1_live as live

    stages, destinations = [], {}
    raw = None
    for wave in range(len(layout.waves)):
        state = live.prepare(
            tt,
            device,
            q,
            args,
            index=index,
            static_buffers=static,
            wave=wave,
            raw=raw,
            initialize=False,
            destinations=destinations,
        )
        raw = state["query_prepare"]["raw"]
        stages.append(state)
    first = stages[0]
    parallel = first["coarse_parallel"]
    coarse_ops = []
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
            coarse = program(
                tt,
                [v for item in launches for v in item["io"]],
                tt.ProgramDescriptor(
                    kernels=[v for op in ops for v in op.kernels],
                    cbs=[v for op in ops for v in op.cbs],
                    semaphores=[v for op in ops for v in op.semaphores],
                ),
            )
        coarse_ops.append(coarse)
    coarse = repeat(tt, device, coarse_ops)
    fine = repeat(tt, device, [stage["programs"][1] for stage in stages])
    return logical_order(layout, stages), (coarse, fine)
