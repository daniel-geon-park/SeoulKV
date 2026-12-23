"""Spill-2 ID/mate pages and four-token Stage 1.5 prefix pages."""

import numpy as np
import torch

from seoulkv4._postings import PAGE_BYTES, POSTING_LIMIT


def align64(n):
    return (int(n) + 63) // 64 * 64


def posting_mates(cell):
    """Other membership per CSR occurrence, or UINT32_MAX; reject non-spill2 CSR.

    Sorting is prefill-only. Stable ordering preserves the original CSR layout.
    Tokens with zero/one memberships are valid (sink/local and edge fixtures).
    """
    off = cell["offsets"].cpu().numpy().astype(np.int64)
    ids = cell["values"].cpu().numpy().astype(np.int64)
    if len(off) < 1 or off[0] != 0 or off[-1] != len(ids) or (np.diff(off) < 0).any():
        raise ValueError("invalid CSR offsets")
    if ((ids < 0) | (ids >= cell["context"])).any():
        raise ValueError("invalid CSR token ID")
    cluster = np.repeat(np.arange(len(off) - 1, dtype=np.int64), np.diff(off))
    order = np.argsort(ids, kind="stable")
    ordered = ids[order]
    if (
        len(ids) > 2
        and ((ordered[:-2] == ordered[1:-1]) & (ordered[1:-1] == ordered[2:])).any()
    ):
        raise ValueError("local ownership requires at most two memberships/token")
    pairs = np.flatnonzero(ordered[:-1] == ordered[1:])
    a, b = order[pairs], order[pairs + 1]
    if (cluster[a] == cluster[b]).any():
        raise ValueError("duplicate token inside one cluster")
    mates = np.full(len(ids), 0xFFFFFFFF, dtype=np.uint32)
    mates[a] = cluster[b]
    mates[b] = cluster[a]
    return torch.from_numpy(mates.astype(np.int64))


def local_encounter_union(cell, selected, workers=24):
    """Offline ownership proof; concatenation exactly preserves encounter order."""
    if workers < 1:
        raise ValueError("positive worker count required")
    selected = selected.long().tolist()
    nc = len(cell["offsets"]) - 1
    if any(c < 0 or c >= nc for c in selected):
        raise ValueError("invalid selected cluster")
    rank = {}
    for i, c in enumerate(selected):
        rank.setdefault(c, i)
    mates = posting_mates(cell).tolist()
    off = cell["offsets"].tolist()
    ids = cell["values"].tolist()
    parts = []
    for w in range(workers):
        out = []
        for i in range(
            len(selected) * w // workers, len(selected) * (w + 1) // workers
        ):
            c = selected[i]
            if rank[c] != i:
                continue  # repeated cluster selection, not another membership
            out.extend(
                ids[j]
                for j in range(off[c], off[c + 1])
                if rank.get(mates[j], len(selected)) > i
            )
        parts.append(torch.tensor(out, dtype=torch.long))
    return parts


PREFIX_BLOCK_ROWS = 4


def posting_stats(*, nc, memberships, maximum, page_bytes, pages, used, r0, r1, width):
    """Shared accounting for host packs and TT-Metal completion packets."""
    first = r0 - r0 % PREFIX_BLOCK_ROWS
    padded = (
        (r1 - first + PREFIX_BLOCK_ROWS - 1) // PREFIX_BLOCK_ROWS * PREFIX_BLOCK_ROWS
    )
    prefix = (r1 - r0) * width
    allocated = pages * page_bytes + padded * width
    return dict(
        clusters=nc,
        memberships=memberships,
        max_count=maximum,
        max_block_bytes=align64(maximum * 8),
        page_bytes=page_bytes,
        pages=pages,
        descriptor_t1_bytes=align64(nc * 4),
        prefix_bytes=width,
        first_token=first,
        token_rows=r1 - first,
        prefix_block_rows=PREFIX_BLOCK_ROWS,
        prefix_t2_bytes=prefix,
        token_id_t2_bytes=memberships * 4,
        mate_t2_bytes=memberships * 4,
        posting_metadata_bytes=8,
        id_padding_t2_bytes=used - memberships * 8,
        page_padding_t2_bytes=allocated - used - prefix,
        allocated_t2_bytes=allocated,
    )


def pack_cluster_blocks(cell, token_prefix, page_bytes=PAGE_BYTES):
    """Keep CSR order. Prefix rows are addressed by absolute token ID."""
    if token_prefix.device.type != "cpu" or token_prefix.dtype != torch.uint8:
        raise ValueError("expected CPU uint8 token prefixes")
    context = int(cell["context"])
    if token_prefix.ndim != 2 or token_prefix.shape[0] != context:
        raise ValueError("one prefix row is required per token")
    width = token_prefix.shape[1]
    if width not in (32, 48, 64):
        raise ValueError("unsupported 2-bit prefix width")
    r0, r1 = int(cell.get("r0", 0)), int(cell.get("r1", context))
    mates = posting_mates(cell).numpy()
    offsets = cell["offsets"].cpu().numpy().astype(np.int64)
    ids = cell["values"].cpu().numpy().astype(np.int64)
    if not 0 <= r0 <= r1 <= context or (ids < r0).any() or (ids >= r1).any():
        raise ValueError("invalid retrieval zone or posting ID")
    counts = np.diff(offsets)
    if counts.max(initial=0) > POSTING_LIMIT:
        raise ValueError("posting list exceeds 64 entries")
    sizes = (counts * 8 + 63) // 64 * 64
    page_bytes = max(64, align64(page_bytes), int(sizes.max(initial=0)))
    descriptors = np.zeros(align64(len(counts) * 4) // 4, dtype=np.uint32)
    pages = [np.zeros(page_bytes, dtype=np.uint8)]
    records = np.column_stack((ids, mates)).astype("<u4").view(np.uint8)
    pos = 0
    for cid, (n, size) in enumerate(zip(counts.tolist(), sizes.tolist())):
        if pos + size > page_bytes:
            pages.append(np.zeros(page_bytes, dtype=np.uint8))
            pos = 0
        line = ((len(pages) - 1) * page_bytes + pos) // 64
        if line >= 1 << 24:
            raise ValueError("posting offset exceeds descriptor range")
        descriptors[cid] = (line << 8) | n
        if n:
            pages[-1][pos : pos + n * 8] = records[
                offsets[cid] : offsets[cid + 1]
            ].reshape(-1)
        pos += size

    stats = posting_stats(
        nc=len(counts),
        memberships=len(ids),
        maximum=int(counts.max(initial=0)),
        page_bytes=page_bytes,
        pages=len(pages),
        used=int(sizes.sum()),
        r0=r0,
        r1=r1,
        width=width,
    )
    # The first/last block can straddle a sink or local boundary. Never
    # publish prefix bytes from the dense zones, including partial blocks.
    rows = torch.nn.functional.pad(
        token_prefix.reshape(context, width)[r0:r1],
        (0, 0, r0 - stats["first_token"], (-r1) % PREFIX_BLOCK_ROWS),
    ).contiguous()
    return dict(
        descriptors=torch.from_numpy(descriptors.view(np.int32).reshape(-1, 16)),
        pages=torch.from_numpy(np.stack(pages)),
        token_rows=rows.reshape(-1, width * PREFIX_BLOCK_ROWS),
        stats=stats,
    )


def encounter_union(cell, selected):
    """Untimed reference order; runtime derives this from block ID headers on device."""
    off = cell["offsets"].tolist()
    vals = cell["values"].tolist()
    seen = set()
    out = []
    for cid in selected.tolist():
        for token in vals[off[cid] : off[cid + 1]]:
            if token not in seen:
                seen.add(token)
                out.append(token)
    return torch.tensor(out, dtype=torch.long)
