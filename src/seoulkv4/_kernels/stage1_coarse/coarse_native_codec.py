"""Lossless shared int2 layout for native-BFP4 Coarse and packed Fine.

Only physical placement changes. Each 32-centroid block occupies 8*D bytes;
every source word belongs to one centroid. Fine reads a block once, copies
its D/16 words per selected centroid, and uses the same permutation on its
lower plane and Q. No duplicate persistent upper plane is needed.
"""

from functools import lru_cache

import torch

from seoulkv4._codecs.index import pack2, unpack2
from seoulkv4._kernels.stage15.stage15_sfpu_native import coordinate_order


def stripe_order(dim):
    """Map a fixed 16x16 workspace to 16 shorter stripes plus unused lanes."""
    i = torch.arange(256)
    w = dim // 16
    return torch.where(
        i % 16 < w, i // 16 * w + i % 16, dim + i // 16 * (16 - w) + i % 16 - w
    )


@lru_cache(maxsize=4)
def layout(dim=256):
    """Return physical-field -> original-coordinate labels and Fine order."""
    if dim != 256:
        from seoulkv4._spec import validate_dim

        validate_dim(dim)
        fields, order, _ = layout()
        perm = stripe_order(dim)
        fields = fields[: 32 * dim]
        physical = fields // 256 * dim + perm[fields % 256]
        row = perm[order[:dim]]
        fine = torch.cat((row, torch.arange(dim, 256)))[coordinate_order()]
        return physical, row, fine
    col = torch.arange(32)
    permutation = (
        2 * ((col % 8) // 2) + 16 * (col % 2) + (col // 8) % 2 + 8 * (col // 16)
    )
    native_order = (
        32 * torch.arange(8)[:, None] + torch.argsort(permutation)[None, :]
    ).flatten()
    labels = torch.arange(8192).reshape(32, 256)[:, coordinate_order()]
    stored = torch.empty_like(labels)
    for row in range(32):
        for column in range(256):
            tile, tc = divmod(column, 32)
            source_key = (
                16 * (row // 16) + (row // 8) % 2 + 2 * (tc // 16) + 4 * ((tc % 8) // 2)
            )
            source_col = 32 * tile + 2 * (row % 8) + tc % 2 + 16 * ((tc // 8) % 2)
            stored[source_key, source_col] = labels[row, native_order[column]]
    transpose = torch.arange(256).reshape(16, 16).T.contiguous().flatten()
    source = stored[:, torch.argsort(transpose)].reshape(16, 32, 16)
    fields = torch.empty_like(source)
    for pair in range(4):
        for row in range(4):
            face_row, half = divmod(row, 2)
            for page_half in range(2):
                page = 2 * pair + page_half
                for v in range(8):
                    fields[pair * 4 + row, :, 2 * v + page_half] = source[
                        face_row * 8 + v, :, 2 * page + half
                    ]

    flat = fields.flatten()
    word_labels = fields.reshape(512, 16)
    row_order = None
    for key in range(32):
        words = (word_labels[:, 0] // 256 == key).nonzero().flatten()
        base = (key // 16) * 64 + (key % 16) * 2
        offsets = torch.tensor(
            [0, 1, 32, 33, 128, 129, 160, 161, 256, 257, 288, 289, 384, 385, 416, 417]
        )
        assert torch.equal(words, base + offsets)
        assert (word_labels[words] // 256 == key).all()
        order = word_labels[words].flatten() % 256
        if row_order is None:
            row_order = order
        else:
            assert torch.equal(order, row_order)
    assert torch.equal(flat.sort().values, torch.arange(8192))
    return flat, row_order, row_order[coordinate_order()]


def prepack_upper(upper):
    """Pack canonical [centroid,D/4] int2 rows in 32-centroid native blocks."""
    codes = unpack2(upper.cpu())
    if len(codes) % 32:
        raise ValueError("native Coarse blocks require 32-centroid padding")
    dim = codes.shape[-1]
    fields = codes.reshape(-1, 32 * dim)[:, layout(dim)[0]]
    return pack2(fields).contiguous().reshape(-1, 8 * dim)


def prepack_fine_lower(lower):
    """Match the words copied from the shared upper block, D/4 bytes per key."""
    return pack2(unpack2(lower.cpu())[:, layout(lower.shape[-1] * 4)[1]]).contiguous()


def fine_coordinate_order(dim=256):
    from seoulkv4._kernels.codegen.plane_tiles import plane_order

    row = layout(dim)[1]
    return torch.cat((row, torch.arange(dim, 256)))[plane_order(dim)]
