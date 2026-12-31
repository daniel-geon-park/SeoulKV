"""Bit-preserving paired E4M3 pages for V and the non-retrieval K rows."""

import torch
from seoulkv4._spec import dense_pages

CODEC = "fp8-e4m3fn-ftz-saturate-paired-v-dense-k-v2"
LEGACY_CODEC = "fp8-e4m3fn-ftz-saturate-v1"


def pack_dense(rows):
    heads, count, d = rows.shape
    pages = dense_pages(count)
    out = rows.new_zeros((heads, 1, pages, 2 * d))
    out.view(heads, -1, d)[:, :count].copy_(rows)
    return out


def _check(x, shape):
    if (
        not isinstance(x, torch.Tensor)
        or x.device.type != "cpu"
        or x.dtype != torch.uint8
        or tuple(x.shape) != shape
        or not x.is_contiguous()
    ):
        raise ValueError(f"invalid FP8 record storage, expected {shape}")
    # Magnitude 0x7f is the only nonfinite E4M3FN encoding.
    for block in x.view(-1).split(1 << 22):
        if ((block & 127) == 127).any():
            raise ValueError("nonfinite FP8 records")


def validate(payload, spec):
    cell, heads, d = spec.cells[0], spec.n_kv_heads, spec.head_dim
    count = cell.context - cell.r1 + cell.r0
    _check(payload["kv8"], (heads, 1, cell.context // 2, 2 * d))
    _check(payload["dense_k"], (heads, 1, dense_pages(count), 2 * d))
    if payload["dense_k"].view(heads, -1, d)[:, count:].count_nonzero():
        raise ValueError("nonzero FP8 dense key padding")


def migrate(payload, cell, d):
    """Called only after the original archive's array checksums have passed."""
    t, lo, hi = cell.context, cell.r0, cell.r1
    if "dense_k" in payload or not 0 <= lo < hi <= t or t % 4:
        raise ValueError("invalid legacy FP8 layout")
    records = payload["kv8"]
    _check(records, (4, 1, t, 2 * d))
    v, k = records[:, 0].chunk(2, -1)
    payload["kv8"] = v.contiguous().view(4, 1, t // 2, 2 * d)
    payload["dense_k"] = pack_dense(torch.cat((k[:, :lo], k[:, hi:]), 1))
