"""Versioned complete index archives; no TTNN runtime dependency."""

import hashlib
import json
from os import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from seoulkv4._codecs.index import COMPLETE_VERSION as VERSION
from seoulkv4._codecs.index import (
    _archive_arrays,
    load_index,
    open_archive,
    read_metadata,
)
from seoulkv4._codecs.postings import restore_postings
from seoulkv4._codecs import records
from seoulkv4._postings import POSTING_LAYOUT, WIDE_POSTING_LAYOUT
from seoulkv4._spec import IndexSpec, validate_dim

CENTROID_LAYOUT = "blackhole-native-group32-interleaved-v2"
LEGACY_CENTROID_LAYOUT = "blackhole-native-group32-v1"


def interleave_legacy_centroids(payload):
    """Migrate verified host bytes, preserving each word's 16 two-bit fields."""
    fields = np.arange(256, dtype=np.uint16)
    spread = (fields | fields << 4) & 0x0F0F
    spread = (spread | spread << 2) & 0x3333
    for stage, plane in (("coarse", "upper"), ("fine", "lower")):
        for cell in payload[stage]:
            data = cell[plane]
            if data.dtype != torch.uint8 or data.ndim != 2 or data.shape[1] % 4:
                raise ValueError(f"invalid legacy {stage} centroid plane")
            words = data.numpy().reshape(-1, 4)
            # Old word = eight codes from A followed by eight from B.
            # Each new nibble holds A in bits 0:1 and B in bits 2:3.
            pairs = spread[words[:, :2]] | (spread[words[:, 2:]] << 2)
            packed = pairs.astype("<u2", copy=False).view(np.uint8).reshape(data.shape)
            cell[plane] = torch.from_numpy(packed)


class LegacyIndexError(ValueError):
    """A Stage-I-only archive requires explicit original K/V conversion."""


def require_grouped_version(version):
    if version in (1, 2):
        raise LegacyIndexError(
            f"Stage-I v{version} needs offline migration to a grouped v3 fixture "
            "before calling SeoulKV4Index.from_legacy(path, k, v)"
        )


def _flatten(value, arrays, path="payload"):
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or not value.is_contiguous():
            raise ValueError("complete index tensors must be contiguous CPU data")
        data = value.numpy()
        arrays[path] = data
        return {"array": path, "sha256": hashlib.sha256(data.tobytes()).hexdigest()}
    if isinstance(value, dict):
        return {k: _flatten(v, arrays, path + "/" + k) for k, v in value.items()}
    if isinstance(value, list):
        return [_flatten(v, arrays, path + "/" + str(i)) for i, v in enumerate(value)]
    return value


def _restore(value, archive):
    if isinstance(value, dict):
        if set(value) == {"array", "sha256"}:
            if not isinstance(value["array"], str):
                raise ValueError("invalid index payload array name")
            data = archive[value["array"]]
            if hashlib.sha256(data.tobytes()).hexdigest() != value["sha256"]:
                raise ValueError("complete index payload checksum mismatch")
            return torch.from_numpy(data)
        return {k: _restore(v, archive) for k, v in value.items()}
    if isinstance(value, list):
        return [_restore(v, archive) for v in value]
    return value


def dump(path, cells, metadata, payload):
    dim = cells[0]["centroids"].shape[-1]
    metadata = dict(metadata, head_dim=dim, posting_layout=POSTING_LAYOUT)
    arrays = _archive_arrays(cells, metadata, version=VERSION)
    meta = json.loads(str(arrays["metadata"]))
    meta["payload"] = _flatten(payload, arrays)
    meta["record_codec"] = records.CODEC
    meta["layout"] = CENTROID_LAYOUT
    arrays["metadata"] = np.array(json.dumps(meta))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix="." + path.name, delete=False
        ) as temp:
            temp_path = Path(temp.name)
            np.savez(temp, **arrays)
        replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _validate_operands(cells, payload, dim):
    """Match the device pages to the CPU summary after any layout migration."""
    from seoulkv4._payload import coarse_arrays, fine_arrays
    from seoulkv4._kernels.query_prepare.host import prepack_scale_tiles

    def check(name, saved, expected):
        # The archive digest covers bytes only. A reshape or dtype change can
        # preserve the digest while changing the TT page size or its contents.
        if (
            not isinstance(saved, torch.Tensor)
            or saved.dtype != torch.uint8
            or not saved.is_contiguous()
            or not torch.equal(saved, expected)
        ):
            raise ValueError(f"packed operand disagrees with CPU summary: {name}")

    scales = payload.get("scales")
    if (
        not isinstance(scales, torch.Tensor)
        or scales.shape != (len(cells), dim)
        or scales.dtype != torch.float32
        or not torch.isfinite(scales).all()
        or (scales <= 0).any()
    ):
        raise ValueError("invalid raw key scales")
    check("query_scales", payload.get("query_scales"), prepack_scale_tiles(scales))
    for stage, pack in (("coarse", coarse_arrays), ("fine", fine_arrays)):
        pages = payload.get(stage)
        if not isinstance(pages, list) or len(pages) != len(cells):
            raise ValueError(f"invalid {stage} cell count")
        for head, (cell, saved) in enumerate(zip(cells, pages, strict=True)):
            expected = pack(cell)
            if not isinstance(saved, dict) or saved.keys() != expected.keys():
                raise ValueError(f"invalid {stage} buffers")
            for name, data in expected.items():
                check(f"{stage}/{head}/{name}", saved[name], data)


def load(path):
    with open_archive(path) as archive:
        meta = read_metadata(archive)
        require_grouped_version(meta["version"])
        if meta["version"] in (3, 4):
            raise LegacyIndexError(
                "Stage-I-only archive: use SeoulKV4Index.from_legacy(path, k, v)"
            )
        codec = (
            records.CODEC if meta.get("version") == VERSION else records.LEGACY_CODEC
        )
        if (meta.get("version"), meta.get("layout")) not in (
            (5, None),
            (VERSION, CENTROID_LAYOUT),
            (7, CENTROID_LAYOUT),
            (8, CENTROID_LAYOUT),
            (10, CENTROID_LAYOUT),
            (12, CENTROID_LAYOUT),
        ) or meta.get("record_codec") != codec:
            raise ValueError("unsupported complete index format")
        payload = _restore(meta.get("payload"), archive)
        if not isinstance(payload, dict):
            raise ValueError("missing or malformed complete index payload")
        for name in ("kv8", "residual2", "residual4"):
            if not isinstance(payload.get(name), torch.Tensor):
                raise ValueError(f"missing or malformed complete index tensor: {name}")
        if meta["version"] == VERSION and not isinstance(
            payload.get("dense_k"), torch.Tensor
        ):
            raise ValueError("missing or malformed dense keys")
        postings = payload.get("postings")
        if (
            not isinstance(postings, list)
            or not isinstance(meta.get("cells"), list)
            or len(postings) != len(meta["cells"])
            or not all(
                isinstance(p, dict) and isinstance(p.get("stats"), dict)
                for p in postings
            )
        ):
            raise ValueError("invalid complete index postings")
        if meta["version"] == 5:
            interleave_legacy_centroids(payload)
    cells, _ = load_index(path)
    dim = validate_dim(meta.get("head_dim") if meta["version"] >= 8 else 256)
    if any(c["centroids"].shape[-1] != dim for c in cells):
        raise ValueError("complete archive head dimension mismatch")
    legacy = meta["version"] < 10
    wide = meta["version"] == 10
    layout = WIDE_POSTING_LAYOUT if wide else POSTING_LAYOUT
    if not legacy and meta.get("posting_layout") != layout:
        raise ValueError("unsupported posting layout")
    _validate_operands(cells, payload, dim)
    spec = IndexSpec.from_host(cells, payload)
    if meta["version"] < VERSION:
        records.migrate(payload, spec.cells[0], dim)
    payload["postings"] = [
        restore_postings(pack, info, dim // 4, legacy=legacy, wide=wide, csr=cell)
        for pack, info, cell in zip(payload["postings"], spec.cells, cells, strict=True)
    ]
    return cells, meta, payload
