"""Merge page winners before applying any logical-head union or final cutoff."""

from seoulkv4._build.dm import allocate, dataflow_program
from seoulkv4._kernels.codegen.shared_rank import (
    RANK_PAGE,
    SELECT,
    UNION,
    GATHER_PREFIX,
)
from seoulkv4._kernels.shared.pools import program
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
    tensors = dict(counts=pool.counts, scores=scores.rows, result=result)
    pages = dict(counts=64, scores=64, result=4 * width)
    if masks is not None:
        assert scores.bits == 2 and 0 < prefix <= keep
        tensors["masks"] = masks
        pages["masks"] = 64
    if final:
        tensors["ids"] = pool.ids
        pages["ids"] = 128
    head = (keep + 31) // 32 * 32
    # Packed (16-bit key, local index) ping-pong buffers. Global positions
    # carried from earlier pages always remain full 32-bit words.
    scratch = 64 + (page + head) * 10 + head * 8 + 4 * (1024 + 64)
    pair = dataflow_program(
        tt,
        device,
        SELECT,
        tensors,
        pages=pages,
        preamble=f"#define SKV4_CODEGEN_MASKS {int(masks is not None)}\n"
        + f"#define SKV4_CODEGEN_FINAL {int(final)}\n"
        + RANK_PAGE,
        scalars=dict(page=page, keep=keep, pages=pool.pages, prefix=prefix),
        jobs=[dict(kv=i // layout.group, head=i) for i in range(layout.n_heads)],
        scratch=scratch,
    )
    return program(tt, *pair), result


def union(tt, device, layout, pool, frontier, output, *, prefix, masks=None):
    by_shard = output.positions is not None
    keep = frontier.shape[-1]
    tensors = dict(
        counts=pool.counts, ids=pool.ids, next_counts=output.counts, next_ids=output.ids
    )
    pages = dict(counts=64, ids=128, next_counts=64, next_ids=128)
    mask_bytes = ((pool.pages + 15) // 16) * 64
    if by_shard:
        tensors.update(frontier=frontier, positions=output.positions)
        pages.update(frontier=4 * keep, positions=128)
        scratch = 128 + keep * 4 + mask_bytes + 256 + 32 * 128
        scratch += 4 * layout.group * keep * 4
    else:
        assert masks is not None
        tensors["masks"] = masks
        pages["masks"] = 64
        # Counts, combined bitmap, one head packet, 32 ID pages and output.
        scratch = 128 + 2 * mask_bytes + 64 + 32 * 128 + 128
    pair = dataflow_program(
        tt,
        device,
        UNION if by_shard else GATHER_PREFIX,
        tensors,
        pages=pages,
        scalars=dict(
            pages=pool.pages,
            stride=output.pages,
            keep=keep,
            group=layout.group,
            prefix=prefix,
            minimum=STAGE16_PER_HEAD,
        ),
        jobs=[dict(kv=i) for i in range(layout.n_kv_heads)],
        scratch=scratch,
    )
    return program(tt, *pair)
