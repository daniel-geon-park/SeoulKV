"""Versioned native index archives, independent of TTNN and original K/V."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from os import replace as atomic_replace
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from seoulkv4._codecs.complete import (
    CENTROID_LAYOUT as LAYOUT,
    LEGACY_CENTROID_LAYOUT,
    _flatten,
    _restore,
    interleave_legacy_centroids,
)
from seoulkv4._spec import CellSpec, IndexSpec, validate_lam, validate_probe_count
from seoulkv4._codecs.index import read_metadata
from seoulkv4._native import posting_bounds
from seoulkv4._codecs.postings import restore_postings
from seoulkv4._postings import POSTING_LAYOUT, WIDE_POSTING_LAYOUT

from seoulkv4._codecs import records

VERSION = 15
RECORD_CODEC = records.CODEC


def validate(spec, payload, *, legacy=False, wide=False):
    if (
        len(spec.cells) != 4
        or len(spec.postings) != 4
        or spec.backend not in ("torch", "tt-metal")
    ):
        raise ValueError("invalid native index specification")
    if spec.seed is not None and (
        type(spec.seed) is not int or not 0 <= spec.seed <= 2**63 - 1
    ):
        raise ValueError("invalid build seed")
    first = spec.cells[0]
    if any(
        type(n) is not int
        for cell in spec.cells
        for n in (cell.context, cell.r0, cell.r1)
    ):
        raise ValueError("expected integer native context and bounds")
    if not 6400 <= first.context <= 524288 or first.context % 4:
        raise ValueError("invalid native context")
    required = {
        "coarse",
        "fine",
        "postings",
        "posting_bounds",
        "query_scales",
        "residual2",
        "residual4",
        "kv8",
        "dense_k",
    }
    if set(payload) != required:
        raise ValueError("incomplete native payload")

    def tensor(x, shape, dtype):
        if (
            not isinstance(x, torch.Tensor)
            or tuple(x.shape) != tuple(shape)
            or x.dtype != dtype
            or x.device.type != "cpu"
            or not x.is_contiguous()
        ):
            raise ValueError(f"invalid native tensor: expected {shape}/{dtype}")

    t = first.context
    dim = spec.head_dim
    tensor(payload["query_scales"], (4, 32768), torch.uint8)
    tensor(payload["residual2"], (4 * t, dim // 4), torch.uint8)
    tensor(payload["residual4"], (4 * t, dim // 2), torch.uint8)
    records.validate(payload, first, dim)
    from seoulkv4._kernels.query_prepare.host import prepack_scale_tiles

    packet = payload["query_scales"]
    scales = (
        packet.view(torch.float32)
        .reshape(4, 8, 4, 16, 16)[:, :, :2, 0, :]
        .reshape(4, 256)[:, :dim]
    )
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("invalid raw key scales")
    if not torch.equal(packet, prepack_scale_tiles(scales)):
        raise ValueError("invalid packed query scale layout")
    for name in ("coarse", "fine", "postings", "posting_bounds"):
        if not isinstance(payload[name], list) or len(payload[name]) != 4:
            raise ValueError(f"four native {name} cells required")
    for info, stats, co, fi, pack, bounds in zip(
        spec.cells,
        spec.postings,
        payload["coarse"],
        payload["fine"],
        payload["postings"],
        payload["posting_bounds"],
        strict=True,
    ):
        nc = info.ncentroids
        if (
            (info.context, info.r0, info.r1) != (t, first.r0, first.r1)
            or not 0 <= info.r0 < info.r1 <= t
            or info.r1 - info.r0 < 2048
        ):
            raise ValueError("invalid native zones")
        if type(nc) is not int or not 32 <= nc <= 65536 or nc % 32:
            raise ValueError("invalid native centroid count")
        validate_probe_count(info.p, nc)
        validate_lam(info.lam)
        padded = (nc + 63) // 64 * 64
        if set(co) != {"upper", "scales", "residual"} or set(fi) != {"lower", "tables"}:
            raise ValueError("invalid native centroid buffers")
        tensor(co["upper"], (padded // 64, dim * 16), torch.uint8)
        tensor(co["scales"], (padded // 32, 64), torch.uint8)
        tensor(co["residual"], (padded // 32, 64), torch.uint8)
        tensor(fi["lower"], (nc, dim // 4), torch.uint8)
        tensor(fi["tables"], ((nc // 32 + 15) // 16, 64), torch.uint8)
        for x in (
            co["scales"].view(torch.float32),
            co["residual"].view(torch.bfloat16).float(),
            fi["tables"].view(torch.float32),
        ):
            if not torch.isfinite(x).all() or (x < 0).any():
                raise ValueError("invalid centroid scales/norms")
        if (
            not isinstance(stats, dict)
            or any(type(v) is not int for v in stats.values())
            or pack["stats"] != stats
        ):
            raise ValueError("invalid posting manifest")
        restored = restore_postings(pack, info, dim // 4, legacy=legacy, wide=wide)
        tensor(bounds, (33, 16), torch.int32)
        if not torch.equal(bounds, posting_bounds(pack, wide=legacy or wide)):
            raise ValueError("invalid posting allocation bounds")
        if legacy or wide:
            pack.clear()
            pack.update(restored)
            bounds.copy_(posting_bounds(pack))


def dump(path, spec, payload):
    validate(spec, payload)
    arrays = {}
    meta = dict(
        version=VERSION,
        posting_layout=POSTING_LAYOUT,
        layout=LAYOUT,
        record_codec=RECORD_CODEC,
        spec=asdict(spec),
        payload=_flatten(payload, arrays),
    )
    arrays["metadata"] = np.array(json.dumps(meta))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix="." + path.name, delete=False
        ) as f:
            temp = Path(f.name)
            np.savez(f, **arrays)
        atomic_replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def load(path):
    try:
        with np.load(path, allow_pickle=False) as archive:
            meta = read_metadata(archive)
            codec = RECORD_CODEC if meta.get("version") == VERSION else records.LEGACY_CODEC
            if (
                meta.get("version") not in (6, 9, 11, 13, VERSION)
                or meta.get("record_codec") != codec
                or meta.get("layout") not in (LAYOUT, LEGACY_CENTROID_LAYOUT)
            ):
                raise ValueError("unsupported native index format")
            legacy = meta["version"] < 11
            wide = meta["version"] == 11
            layout = WIDE_POSTING_LAYOUT if wide else POSTING_LAYOUT
            if not legacy and meta.get("posting_layout") != layout:
                raise ValueError("unsupported posting layout")
            raw = meta["spec"]
            spec = IndexSpec(
                tuple(CellSpec(**c) for c in raw["cells"]),
                tuple(raw["postings"]),
                raw["backend"],
                raw.get("seed"),
                raw["head_dim"] if meta["version"] != 6 else 256,
            )
            payload = _restore(meta["payload"], archive)
        if meta["version"] < VERSION:
            records.migrate(payload, spec.cells[0], spec.head_dim)
        validate(spec, payload, legacy=legacy, wide=wide)
        if legacy or wide:
            spec = replace(
                spec, postings=tuple(p["stats"] for p in payload["postings"])
            )
        if meta["layout"] == LEGACY_CENTROID_LAYOUT:
            interleave_legacy_centroids(payload)
        return spec, payload
    except (KeyError, TypeError, IndexError, RuntimeError) as exc:
        raise ValueError("malformed native index archive") from exc
