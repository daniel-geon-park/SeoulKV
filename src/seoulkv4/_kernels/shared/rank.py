"""Merge page winners before applying any logical-head union or final cutoff."""

from seoulkv4._build.dm import allocate, dataflow_program
from seoulkv4._kernels.codegen.shared_rank import (
    RANK_PAGE,
    LOCAL_SELECT,
    SELECT,
    FILTER_SHARDS,
    PACK_SHARDS,
    GATHER_PREFIX,
)
from seoulkv4._kernels.shared.ingest import compact
from seoulkv4._kernels.shared import rank_sfpu
from seoulkv4._kernels.shared.pools import program, ROWS
from seoulkv4.config import STAGE16_PER_HEAD


def prefix_masks(tt, device, layout, pool):
    return allocate(
        tt, device, layout.n_heads * (1 + (pool.pages + 15) // 16), 16, tt.uint32
    )


def select(tt, device, layout, pool, scores, *, page, keep, masks=None, prefix=0):
    final = scores.bits == 8
    if not 12288 <= page <= 24576 or page % 768 or not 0 < keep <= 2048:
        raise ValueError("invalid page or frontier size for global selection")
    width = 192 if final else keep
    result = allocate(tt, device, layout.n_heads, width, tt.uint32)
    if not final:
        if scores.bits == 2 and (
            masks is None or keep != 2048 or not 0 < prefix <= keep
        ):
            raise ValueError("Stage 1.5 needs a physical prefix of 2048 global ranks")
        if scores.bits == 4 and (keep != STAGE16_PER_HEAD or masks is not None):
            raise ValueError("Stage 1.6 needs the complete per-head frontier")
        op = rank_sfpu.build(tt, device, layout, pool, scores, result, masks, prefix)
        return (op,), result
    # A balanced set of adjacent score slabs per query. One independent
    # interval for each data movement RISC. No worker reads a peer's L1.
    grid = device.compute_with_storage_grid_size()
    # A core can own two adjacent jobs from different query heads. Preserve
    # full 32-bit source positions and derive the fan-in from the RISC budget.
    fan = min(8, 2 * min(110, grid.x * grid.y) // layout.n_heads)
    if fan < 2 or layout.n_heads * fan % 2:
        raise ValueError("selection needs a complete set of paired RISC jobs")
    head = (keep + 31) // 32 * 32
    runs = layout.n_heads * fan
    keys = allocate(tt, device, runs, head, tt.uint32)
    offsets = allocate(tt, device, runs, head, tt.uint32)
    tensors = dict(counts=pool.counts, run_keys=keys, run_pos=offsets)
    pages = dict(counts=64, run_keys=4 * head, run_pos=4 * head)
    jobs = [
        dict(kv=i // layout.group, head=i, lane=lane)
        for i in range(layout.n_heads)
        for lane in range(fan)
    ]
    local = dataflow_program(
        tt,
        device,
        LOCAL_SELECT,
        dict(**tensors, scores=scores.rows),
        pages=dict(**pages, scores=64),
        preamble=RANK_PAGE,
        scalars=dict(page=page, keep=keep, pages=pool.pages, fan=fan),
        jobs=jobs[0::2],
        writer_jobs=jobs[1::2],
        # BF16 input, retained positions, output keys, links, carry,
        # occupied keys and one slot index per possible BF16 bit pattern.
        scratch=64 + (page + head) * 6 + head * 12 + 4 * (2048 + 65536),
    )
    tensors["result"] = result
    pages["result"] = 4 * width
    if final:
        tensors["ids"] = pool.ids
        pages["ids"] = 128
    scratch = (
        64
        + 6 * head
        + max(
            fan * head * 8,
            768 + 128 * keep if final else 0,
        )
    )
    pair = dataflow_program(
        tt,
        device,
        SELECT,
        tensors,
        pages=pages,
        preamble=f"#define SKV4_CODEGEN_FINAL {int(final)}\n",
        scalars=dict(keep=keep, pages=pool.pages, fan=fan),
        jobs=[dict(kv=i // layout.group, head=i) for i in range(layout.n_heads)],
        scratch=scratch,
    )
    return (program(tt, *local), program(tt, *pair)), result


def _prefix(tt, device, layout, pool, output, masks):
    workers = 24
    owners = layout.n_kv_heads * workers
    stride = (pool.pages + workers - 1) // workers
    max_mask = (stride + 30) // 16
    parts = allocate(tt, device, owners, 16, tt.uint32)
    pieces = allocate(tt, device, owners * stride, ROWS, tt.uint32)
    # Control, all head slices including headers, OR, source batch, ID page.
    scratch = 128 + (layout.group * (max_mask + 1) + max_mask) * 64 + 32 * 128 + 128
    gather = dataflow_program(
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
    )
    return program(tt, *gather), pack


def union(tt, device, layout, pool, frontier, output, *, prefix, masks=None):
    if output.positions is None:
        assert masks is not None
        return _prefix(tt, device, layout, pool, output, masks)
    keep = frontier.shape[-1]
    assert keep == prefix == STAGE16_PER_HEAD
    group = layout.group
    workers = 24
    parts = allocate(tt, device, layout.n_heads, 16, tt.uint32)
    pieces = allocate(tt, device, layout.n_heads * 4, keep, tt.uint32)
    # Each query owns a 4-shard output and marks its predecessors locally.
    gather = dataflow_program(
        tt,
        device,
        FILTER_SHARDS,
        dict(counts=pool.counts, frontier=frontier, parts=parts, pieces=pieces),
        pages=dict(counts=64, frontier=4 * keep, parts=64, pieces=4 * keep),
        scalars=dict(keep=keep, group=group),
        jobs=[dict(kv=i // group, lane=i % group) for i in range(layout.n_heads)],
        scratch=64 + (group + 4) * keep * 4 + (pool.stride + 63) // 64 * 64,
    )
    # Pack pages independently. Preserve the coordinates used by the FP32 cache.
    rows = (output.pages + workers - 1) // workers * ROWS
    pack = dataflow_program(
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
