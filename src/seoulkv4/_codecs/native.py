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
RECORD_CODEC = "fp8-e4m3fn-ftz-saturate-v1"


def validate_routing(spec, routes):
    """Check optional frozen hierarchy against physical centroid IDs."""
    if not isinstance(routes, list) or len(routes) != 4:
        raise ValueError("four frozen routing descriptors required")
    for info, row in zip(spec.cells, routes, strict=True):
        if not isinstance(row, dict) or set(row) != {
            "codec", "coarse_centroids", "fine_centroids",
            "coarse_offsets", "fine_inverse",
        } or row["codec"] != "frozen-hierarchical-v1":
            raise ValueError("invalid frozen routing descriptor")
        coarse = row["coarse_centroids"]
        fine = row["fine_centroids"]
        inverse = row["fine_inverse"]
        offsets = row["coarse_offsets"]
        nc = info.ncentroids
        if (
            not isinstance(coarse, torch.Tensor)
            or coarse.ndim != 2 or coarse.shape[1] != 256
            or coarse.dtype != torch.float32
            or not isinstance(fine, torch.Tensor)
            or fine.shape != (nc, 256) or fine.dtype != torch.float32
            or not isinstance(inverse, torch.Tensor)
            or inverse.shape != (nc // 16, 16)
            or inverse.dtype != torch.int32
            or not isinstance(offsets, (list, tuple))
            or len(offsets) != len(coarse) + 1
            or any(type(x) is not int for x in offsets)
            or offsets[0] != 0 or offsets[-1] != nc
            or any(b - a == 1 or b < a for a, b in zip(offsets, offsets[1:]))
        ):
            raise ValueError("invalid frozen routing shapes")
        for value in (coarse, fine, inverse):
            if value.device.type != "cpu" or not value.is_contiguous():
                raise ValueError("frozen routing tensors must be contiguous CPU data")
        if (
            not torch.isfinite(coarse).all()
            or not torch.isfinite(fine).all()
            or not torch.equal(inverse.flatten().long().sort().values, torch.arange(nc))
        ):
            raise ValueError("invalid frozen routing values")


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
    if not required <= set(payload) or set(payload) - required - {"routing"}:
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
    tensor(payload["query_scales"], (4, 32768), torch.uint8)
    tensor(payload["residual2"], (4 * t, 64), torch.uint8)
    tensor(payload["residual4"], (4 * t, 128), torch.uint8)
    tensor(payload["kv8"], (4, 1, t, 512), torch.uint8)
    if not torch.isfinite(payload["kv8"].view(torch.float8_e4m3fn).float()).all():
        raise ValueError("nonfinite FP8 records")
    from seoulkv4._kernels.query_prepare.host import prepack_scale_tiles

    packet = payload["query_scales"]
    scales = (
        packet.view(torch.float32)
        .reshape(4, 8, 4, 16, 16)[:, :, :2, 0, :]
        .reshape(4, 256)
    )
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("invalid raw key scales")
    if not torch.equal(packet, prepack_scale_tiles(scales)):
        raise ValueError("invalid packed query scale layout")
    for name in ("coarse", "fine", "postings", "posting_bounds"):
        if not isinstance(payload[name], list) or len(payload[name]) != 4:
            raise ValueError(f"four native {name} cells required")
    if "routing" in payload:
        validate_routing(spec, payload["routing"])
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
        tensor(co["upper"], (padded // 64, 4096), torch.uint8)
        tensor(co["scales"], (padded // 32, 64), torch.uint8)
        tensor(co["residual"], (padded // 32, 64), torch.uint8)
        tensor(fi["lower"], (nc, 64), torch.uint8)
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
            or not torch.equal(size, ((8 * count + 63) // 64) * 64 + count * 64)
            or int(count.sum()) != 2 * (info.r1 - info.r0)
        ):
            raise ValueError("invalid native posting descriptors")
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
        version=VERSION,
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
        replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def load(path):
    try:
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"]))
            if (
                meta.get("version") != VERSION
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
            )
            payload = _restore(meta["payload"], archive)
        validate(spec, payload)
        if meta["layout"] == LEGACY_CENTROID_LAYOUT:
            interleave_legacy_centroids(payload)
        return spec, payload
    except (KeyError, TypeError, IndexError, RuntimeError) as exc:
        raise ValueError("malformed native index archive") from exc
