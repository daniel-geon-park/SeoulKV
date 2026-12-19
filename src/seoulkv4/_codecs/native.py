"""Version-six native index archives, independent of TTNN and original K/V."""

from dataclasses import asdict
import json
from pathlib import Path
from os import replace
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
from seoulkv4._spec import CellSpec, IndexSpec
from seoulkv4._native import posting_bounds, posting_entries

VERSION = 6
COMPACT = 9
RECORD_CODEC = "fp8-e4m3fn-ftz-saturate-v1"


def validate(spec, payload):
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
    tensor(payload["kv8"], (4, 1, t, 2 * dim), torch.uint8)
    if not torch.isfinite(payload["kv8"].view(torch.float8_e4m3fn).float()).all():
        raise ValueError("nonfinite FP8 records")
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
        if (
            type(nc) is not int
            or not 32 <= nc <= 65536
            or nc % 32
            or type(info.p) is not int
            or not 16 <= info.p <= min(512, nc)
            or info.p % 16
            or not np.isfinite(info.lam)
            or info.lam < 0
        ):
            raise ValueError("invalid native centroid/selector parameters")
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
        if set(pack) != {"descriptors", "pages", "stats"} or pack["stats"] != stats:
            raise ValueError("invalid posting manifest")
        page_bytes, pages = stats["page_bytes"], stats["pages"]
        if (
            type(page_bytes) is not int
            or page_bytes < 16384
            or page_bytes % 64
            or type(pages) is not int
            or pages < 1
        ):
            raise ValueError("invalid native pages")
        tensor(pack["descriptors"], (nc // 4, 16), torch.int32)
        tensor(pack["pages"], (pages, page_bytes), torch.uint8)
        d = pack["descriptors"].reshape(-1, 4).long()
        count, size = d[:, 2], d[:, 3]
        if (
            (d < 0).any()
            or (d[:, 0] >= pages).any()
            or (d[:, 1] % 64).any()
            or (d[:, 1] + size > page_bytes).any()
            or not torch.equal(
                size,
                ((8 * count + 63) // 64) * 64 + ((count * (dim // 4) + 63) // 64) * 64,
            )
            or int(count.sum()) != 2 * (info.r1 - info.r0)
        ):
            raise ValueError("invalid native posting descriptors")
        if stats.get("prefix_bytes", 64) != dim // 4:
            raise ValueError("posting width mismatch")
        linear = d[:, 0] * page_bytes + d[:, 1]
        if (linear[1:] < linear[:-1] + size[:-1]).any():
            raise ValueError("overlapping posting blocks")
        _, values, mates, owners, _ = posting_entries(pack)
        if (
            (values < info.r0).any()
            or (values >= info.r1).any()
            or (mates < 0).any()
            or (mates >= nc).any()
            or (mates == owners).any()
        ):
            raise ValueError("invalid posting membership/mate")
        order = values.argsort(stable=True)
        pairs = order.reshape(-1, 2)
        if (
            not torch.equal(values[pairs[:, 0]], torch.arange(info.r0, info.r1))
            or not torch.equal(values[pairs[:, 0]], values[pairs[:, 1]])
            or not torch.equal(mates[pairs[:, 0]], owners[pairs[:, 1]])
            or not torch.equal(mates[pairs[:, 1]], owners[pairs[:, 0]])
        ):
            raise ValueError("invalid spill-2 pairing")
        tensor(bounds, (33, 16), torch.int32)
        if not torch.equal(bounds, posting_bounds(pack)):
            raise ValueError("invalid posting allocation bounds")


def dump(path, spec, payload):
    validate(spec, payload)
    arrays = {}
    meta = dict(
        version=VERSION if spec.head_dim == 256 else COMPACT,
        layout=LAYOUT,
        record_codec=RECORD_CODEC,
        spec=asdict(spec),
        payload=_flatten(payload, arrays),
    )
    if spec.head_dim == 256:
        meta["spec"].pop("head_dim")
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
        replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def load(path):
    try:
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"]))
            if (
                meta.get("version") not in (VERSION, COMPACT)
                or meta.get("record_codec") != RECORD_CODEC
                or meta.get("layout") not in (LAYOUT, LEGACY_CENTROID_LAYOUT)
            ):
                raise ValueError("unsupported native index format")
            raw = meta["spec"]
            spec = IndexSpec(
                tuple(CellSpec(**c) for c in raw["cells"]),
                tuple(raw["postings"]),
                raw["backend"],
                raw.get("seed"),
                raw["head_dim"] if meta["version"] == COMPACT else 256,
            )
            payload = _restore(meta["payload"], archive)
        validate(spec, payload)
        if meta["layout"] == LEGACY_CENTROID_LAYOUT:
            interleave_legacy_centroids(payload)
        return spec, payload
    except (KeyError, TypeError, IndexError, RuntimeError) as exc:
        raise ValueError("malformed native index archive") from exc
