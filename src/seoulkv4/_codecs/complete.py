"""Versioned complete index archives; no TTNN runtime dependency."""

import hashlib
import json
from os import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from seoulkv4._codecs.index import _archive_arrays, load_index

VERSION = 5


class LegacyIndexError(ValueError):
    """A Stage-I-only archive requires explicit original K/V conversion."""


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
            data = archive[value["array"]]
            if hashlib.sha256(data.tobytes()).hexdigest() != value["sha256"]:
                raise ValueError("complete index payload checksum mismatch")
            return torch.from_numpy(data)
        return {k: _restore(v, archive) for k, v in value.items()}
    if isinstance(value, list):
        return [_restore(v, archive) for v in value]
    return value


def dump(path, cells, metadata, payload):
    arrays = _archive_arrays(cells, metadata, version=VERSION)
    meta = json.loads(str(arrays["metadata"]))
    meta["payload"] = _flatten(payload, arrays)
    meta["record_codec"] = "fp8-e4m3fn-ftz-saturate-v1"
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


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
        if meta.get("version") in (1, 2, 3, 4):
            raise LegacyIndexError(
                "Stage-I-only archive: use SeoulKV4Index.from_legacy(path, k, v)"
            )
        if (
            meta.get("version") != VERSION
            or meta.get("record_codec") != "fp8-e4m3fn-ftz-saturate-v1"
        ):
            raise ValueError("unsupported complete index format")
        payload = _restore(meta["payload"], archive)
    cells, _ = load_index(path)
    return cells, meta, payload
