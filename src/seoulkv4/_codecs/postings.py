"""Validate the Stage 1.5 archive ABI and convert pre-token-table archives on load."""

import torch

from seoulkv4._kernels.common.seoulkv4_cluster_blocks import (
    PREFIX_BLOCK_ROWS,
    pack_cluster_blocks,
    posting_stats,
)
from seoulkv4._native import posting_entries


def restore_postings(pack, info, width, *, legacy=False, csr=None):
    """Validate descriptors before following offsets, even with valid checksums."""
    nc = info.ncentroids
    fields = {"descriptors", "pages", "stats"}
    if not legacy:
        fields.add("token_rows")
    if set(pack) != fields:
        raise ValueError("invalid posting fields")
    stats = pack["stats"]
    if not isinstance(stats, dict) or any(type(v) is not int for v in stats.values()):
        raise ValueError("invalid posting manifest")
    for key in fields - {"stats"}:
        tensor = pack[key]
        if (
            not isinstance(tensor, torch.Tensor)
            or not tensor.is_contiguous()
            or tensor.device.type != "cpu"
        ):
            raise ValueError("invalid posting tensor")
    pages, page_bytes = stats.get("pages"), stats.get("page_bytes")
    desc, data = pack["descriptors"], pack["pages"]
    if (
        type(page_bytes) is not int
        or page_bytes < 16384
        or page_bytes % 64
        or type(pages) is not int
        or pages < 1
        or desc.dtype != torch.int32
        or desc.shape != (nc // 4, 16)
        or data.dtype != torch.uint8
        or data.shape != (pages, page_bytes)
        or stats.get("prefix_bytes", 64) != width
    ):
        raise ValueError("invalid posting storage")
    d = desc.view(-1, 4).long()
    count, size = d[:, 2], d[:, 3]
    headers = (count * 8 + 63) // 64 * 64
    expected = headers + (count * width + 63) // 64 * 64 if legacy else headers
    linear = d[:, 0] * page_bytes + d[:, 1]
    if (
        (d < 0).any()
        or (d[:, 0] >= pages).any()
        or (d[:, 1] % 64).any()
        or (d[:, 1] + size > page_bytes).any()
        or (linear[1:] < linear[:-1] + size[:-1]).any()
        or not torch.equal(size, expected)
        or int(count.sum()) != 2 * (info.r1 - info.r0)
        or not 0 <= info.r0 < info.r1 <= info.context
    ):
        raise ValueError("invalid posting descriptors")
    offsets, ids, mates, owners = posting_entries(pack)
    if csr is not None and (
        not torch.equal(csr["offsets"], offsets) or not torch.equal(csr["values"], ids)
    ):
        raise ValueError("posting data disagrees with CSR")
    a, b = ids.argsort().reshape(-1, 2).unbind(1)
    if (
        not torch.equal(ids[a], torch.arange(info.r0, info.r1))
        or not torch.equal(ids[a], ids[b])
        or (owners[a] == owners[b]).any()
        or not torch.equal(mates[a], owners[b])
        or not torch.equal(mates[b], owners[a])
    ):
        raise ValueError("invalid spill-2 pairing")

    if legacy:
        # Both occurrences must agree. Read each old cluster-local row as
        # aligned 16B pieces so D=192 needs no padded 64B gather.
        rank = torch.arange(len(ids)) - offsets[owners]
        starts = (linear + headers)[owners] + rank * width
        pieces = starts[:, None] // 16 + torch.arange(width // 16)
        old = data.view(-1, 16)[pieces].reshape(-1, width)
        if not torch.equal(old[a], old[b]):
            raise ValueError("inconsistent legacy prefix copies")
        prefix = torch.zeros((info.context, width), dtype=torch.uint8)
        prefix[info.r0 : info.r1] = old[a]
        return pack_cluster_blocks(
            dict(info.runtime(), offsets=offsets, values=ids), prefix
        )

    if stats != posting_stats(
        nc=nc,
        memberships=len(ids),
        maximum=int(count.max()),
        page_bytes=page_bytes,
        pages=pages,
        used=int(size.sum()),
        r0=info.r0,
        r1=info.r1,
        width=width,
    ):
        raise ValueError("invalid token table manifest")
    table = pack["token_rows"]
    blocks = (stats["token_rows"] + PREFIX_BLOCK_ROWS - 1) // PREFIX_BLOCK_ROWS
    if table.dtype != torch.uint8 or table.shape != (blocks, PREFIX_BLOCK_ROWS * width):
        raise ValueError("invalid token table")
    rows = table.view(-1, width)
    if (
        rows[: info.r0 - stats["first_token"]].any()
        or rows[stats["token_rows"] :].any()
    ):
        raise ValueError("nonzero token table padding")
    return pack
