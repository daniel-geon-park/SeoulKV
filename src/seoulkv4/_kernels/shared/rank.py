"""Merge page winners before applying any logical-head union or final cutoff."""

from seoulkv4._build.dm import allocate, dataflow_program
from seoulkv4._kernels.codegen.shared_rank import RANK_PAGE, SELECT, UNION
from seoulkv4._kernels.shared.pools import program
from seoulkv4.config import STAGE16_PER_HEAD


def select(tt, device, layout, pool, scores, *, page, keep):
    final = scores.bits == 8
    if not 12288 <= page <= 24576 or page % 768 or not 0 < keep <= 2048:
        raise ValueError("invalid page or frontier size for global selection")
    width = 192 if final else keep
    result = allocate(tt, device, layout.n_heads, width, tt.uint32)
    tensors = dict(counts=pool.counts, scores=scores.rows, result=result)
    pages = dict(counts=64, scores=64, result=4 * width)
    if final:
        tensors["ids"] = pool.ids
        pages["ids"] = 128
    head = (keep + 31) // 32 * 32
    # Packed (16-bit key, local index) ping-pong buffers. Global positions
    # carried from earlier pages always remain full 32-bit words.
    scratch = 64 + (page + head) * 10 + head * 8 + 2048
    pair = dataflow_program(
        tt,
        device,
        SELECT,
        tensors,
        pages=pages,
        preamble=f"#define SKV4_CODEGEN_FINAL {int(final)}\n" + RANK_PAGE,
        scalars=dict(page=page, keep=keep, pages=pool.pages),
        jobs=[dict(kv=i // layout.group, head=i) for i in range(layout.n_heads)],
        scratch=scratch,
    )
    return program(tt, *pair), result


def union(tt, device, layout, pool, frontier, output, *, prefix):
    by_shard = output.positions is not None
    keep = frontier.shape[-1]
    tensors = dict(
        counts=pool.counts,
        ids=pool.ids,
        frontier=frontier,
        next_counts=output.counts,
        next_ids=output.ids,
    )
    pages = dict(counts=64, ids=128, frontier=4 * keep, next_counts=64, next_ids=128)
    scratch = 128 + keep * 4 + ((pool.pages + 15) // 16) * 64 + 256 + 32 * 128
    if by_shard:
        tensors["positions"] = output.positions
        pages["positions"] = 128
        scratch += 4 * layout.group * keep * 4
    pair = dataflow_program(
        tt,
        device,
        UNION,
        tensors,
        pages=pages,
        preamble=f"#define SKV4_CODEGEN_BY_SHARD {int(by_shard)}\n",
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
