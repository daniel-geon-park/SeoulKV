"""Merge page winners before applying any logical-head union or final cutoff."""

from enum import IntEnum, unique

from seoulkv4._build.dm import allocate, dataflow_program
from seoulkv4._kernels.codegen.shared_rank import (
    FILTER_SHARDS,
    PACK_SHARDS,
    GATHER_PREFIX,
)
from seoulkv4._kernels.common.semaphore_layout import cpp_defines
from seoulkv4._kernels.shared.ingest import compact
from seoulkv4._kernels.shared import rank_sfpu
from seoulkv4._kernels.shared.pools import POSTING_WORKERS, ROWS, prefix_stride, program
from seoulkv4.config import STAGE16_PER_HEAD


@unique
class FilterSemaphore(IntEnum):
    FILTER_READY = 0


class WaveFilter(IntEnum):
    FILTER_READY = 4


def prefix_masks(tt, device, layout, pool):
    return allocate(
        tt,
        device,
        layout.n_heads * (1 + (pool.pages + 15) // 16),
        16,
        tt.uint32,
        l1=True,
    )


def prepare(
    tt,
    device,
    layout,
    pool,
    scores,
    *,
    page,
    keep,
    masks=None,
    prefix=0,
    export_ranks=True,
    budget=110,
):
    """Allocate the frontier and describe the rank consumer of score runs."""
    final = scores.bits == 8
    if not 12288 <= page <= 24576 or page % 768 or not 0 < keep <= 2048:
        raise ValueError("invalid page or frontier size for global selection")
    width = 192 if final else keep
    # Only diagnostic callers consume the full Stage 1.5 order.
    result = (
        allocate(tt, device, layout.n_heads, width, tt.uint32, l1=scores.bits != 2)
        if export_ranks or scores.bits != 2
        else None
    )
    if scores.bits == 2:
        if masks is None or keep != 2048 or not 0 < prefix <= keep:
            raise ValueError("Stage 1.5 needs a physical prefix of 2048 global ranks")
    elif masks is not None or (scores.bits, keep) not in (
        (4, STAGE16_PER_HEAD),
        (8, 100),
    ):
        raise ValueError("unexpected refinement score width, cutoff or mask")
    plan = rank_sfpu.plan(
        tt, device, layout, pool, scores, result, masks, prefix, budget=budget
    )
    return plan, result


def select(tt, device, layout, pool, scores, **kwargs):
    """Standalone test hook for injecting precomputed BF16 scores."""
    if scores.rows is None:
        raise ValueError("standalone selection requires materialized scores")
    plan, result = prepare(tt, device, layout, pool, scores, **kwargs)
    return (rank_sfpu.build(tt, device, layout, plan),), result


def _prefix(tt, device, layout, pool, output, masks, pieces, flow):
    workers = POSTING_WORKERS // layout.n_kv_heads
    owners = layout.n_kv_heads * workers
    stride = prefix_stride(layout, pool)
    max_mask = (stride + 30) // 16
    parts = allocate(tt, device, owners, 16, tt.uint32, l1=True)
    if pieces is None:
        pieces = allocate(tt, device, owners * stride, ROWS, tt.uint32, l1=True)
    # Control, all head slices including headers, OR, source batch, ID page.
    scratch = 128 + (layout.group * (max_mask + 1) + max_mask) * 64 + 32 * 128 + 128
    gather = flow(
        tt,
        device,
        GATHER_PREFIX,
        dict(
            counts=pool.counts,
            ids=pool.ids,
            masks=masks,
            next_counts=output.counts,
            pieces=pieces,
            parts=parts,
        ),
        pages=dict(counts=64, ids=128, masks=64, next_counts=64, pieces=128, parts=64),
        scalars=dict(pages=pool.pages, group=layout.group, workers=workers),
        jobs=[dict(kv=i // workers, lane=i % workers) for i in range(owners)],
        scratch=scratch,
    )
    pack = compact(
        tt,
        device,
        layout,
        output,
        pieces,
        parts,
        stride,
        workers=workers,
        too_few=128,
        too_many=64,
        flow=flow,
    )
    return program(tt, *gather), pack


def filter_counts(group, workers, keep):
    """Split long prefixes subject to an equal per-KV core budget."""
    # A second worker saves little until each RISC has at least 8 KiB
    # of earlier positions. Only split the longest prefixes.
    if workers < group:
        raise ValueError("every query needs its own union writer")
    grain = (16384 + 4 * keep - 1) // (4 * keep)
    cut = max(grain, group // 2, 2 * group - workers)
    return [1 + int(lane >= cut) for lane in range(group)]


def union(
    tt,
    device,
    layout,
    pool,
    frontier,
    output,
    *,
    prefix,
    masks=None,
    pieces=None,
    flow=dataflow_program,
    budget=110,
):
    if output.positions is None:
        assert masks is not None
        return _prefix(tt, device, layout, pool, output, masks, pieces, flow)
    if pieces is not None:
        raise ValueError("Stage 1.6 union needs the FP32 partials to stay live")
    keep = frontier.shape[-1]
    assert keep == prefix == STAGE16_PER_HEAD
    group = layout.group
    workers = min(POSTING_WORKERS, budget) // layout.n_kv_heads
    signals = FilterSemaphore if flow is dataflow_program else WaveFilter
    parts = allocate(tt, device, layout.n_heads, 16, tt.uint32, l1=True)
    pieces = allocate(tt, device, layout.n_heads * 4, keep, tt.uint32, l1=True)
    # Use a power-of-two mark table with an extra sentinel. Invalid
    # positions are reported by their own query before the join publishes.
    marks = 1 << max(6, pool.stride.bit_length())
    # The two dataflow processors own disjoint mark tables. The reader
    # hands off a completed table through its single scratch page.
    grid = device.compute_with_storage_grid_size()
    counts = filter_counts(
        group, min(budget, grid.x * grid.y) // layout.n_kv_heads, keep
    )
    paired = max(counts) > 1
    jobs = []
    for i in range(layout.n_heads):
        lane = i % group
        count = counts[lane]
        slot = len(jobs)
        if count > 1:
            xy = device.worker_core_from_logical_core(
                tt.CoreCoord(slot % grid.x, slot // grid.x)
            )
        for part in range(count):
            job = dict(kv=i // group, lane=lane)
            if paired:
                job.update(
                    slices=count,
                    part=part,
                    x=xy.x if count > 1 else 0,
                    y=xy.y if count > 1 else 0,
                )
            jobs.append(job)
    scratch = 64 + (group // 2 + 5) * keep * 4 + marks
    io, desc = flow(
        tt,
        device,
        FILTER_SHARDS,
        dict(counts=pool.counts, frontier=frontier, parts=parts, pieces=pieces),
        pages=dict(counts=64, frontier=4 * keep, parts=64, pieces=4 * keep),
        scalars=dict(keep=keep, group=group, marks=marks),
        jobs=jobs,
        writer_jobs=jobs,
        scratch=scratch + (64 + keep if paired else 0),
        preamble=cpp_defines(signals) + f"#define SKV4_CODEGEN_SPLIT {int(paired)}\n",
    )
    if paired:
        desc = tt.ProgramDescriptor(
            kernels=desc.kernels,
            cbs=desc.cbs,
            semaphores=[
                tt.SemaphoreDescriptor(
                    id=int(signals.FILTER_READY),
                    core_ranges=desc.kernels[0].core_ranges,
                    initial_value=0,
                )
            ],
        )
    gather = (io, desc)
    # Pack pages independently. Preserve the coordinates used by the FP32 cache.
    rows = (output.pages + workers - 1) // workers * ROWS
    pack = flow(
        tt,
        device,
        PACK_SHARDS,
        dict(
            ids=pool.ids,
            parts=parts,
            pieces=pieces,
            next_counts=output.counts,
            next_ids=output.ids,
            positions=output.positions,
        ),
        pages=dict(
            ids=128,
            parts=64,
            pieces=4 * keep,
            next_counts=64,
            next_ids=128,
            positions=128,
        ),
        scalars=dict(
            pages=pool.pages,
            stride=output.pages,
            keep=keep,
            group=group,
            workers=workers,
            minimum=STAGE16_PER_HEAD,
        ),
        jobs=[
            dict(kv=i // workers, lane=i % workers)
            for i in range(layout.n_kv_heads * workers)
        ],
        scratch=64 + group * 64 + keep * 4 + rows * 4 + 128 + 32 * 64,
    )
    return program(tt, *gather), program(tt, *pack)
