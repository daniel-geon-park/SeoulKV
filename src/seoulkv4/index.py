"""Build or load a complete static cache/index without importing TTNN."""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real
from pathlib import Path

import torch

from seoulkv4 import _payload
from seoulkv4._spec import IndexSpec
from seoulkv4._codecs import complete
from seoulkv4._codecs.index import (
    QUERY_FIELDS,
    fingerprint,
    load_index,
    require_group_scale_cell,
)
from seoulkv4._index_build import build_stage1_cell, centroid_count
from seoulkv4._kernels.common.attention_zones import AttentionZones
from seoulkv4.config import DEFAULT_NPROBE, _KernelOptions


def _probe_counts(nprobe: int | Sequence[int], nc: int) -> tuple[int, ...]:
    if type(nprobe) is int:
        probes = (nprobe,) * 4
    elif isinstance(nprobe, Sequence) and not isinstance(nprobe, (str, bytes)):
        probes = tuple(nprobe)
    else:
        raise ValueError("nprobe must be an integer or four per-head integers")
    if len(probes) != 4 or any(
        type(p) is not int or not 16 <= p <= min(512, nc) or p % 16 for p in probes
    ):
        raise ValueError(
            f"each nprobe must be a multiple of 16 in [16, {min(512, nc)}]"
        )
    return probes


class SeoulKV4Index:
    """Own every static retrieval summary and FP8 K/V record for one cache."""

    def __init__(self, cells, metadata, *, payload):
        if len(cells) != 4:
            raise ValueError("SeoulKV4 requires four ordered index cells")
        self._zones = AttentionZones.from_fixture(
            cells, context=int(cells[0]["context"])
        )
        self._zones.count()
        self._cells = tuple(
            {
                name: value
                for name, value in require_group_scale_cell(cell).items()
                if name not in QUERY_FIELDS
            }
            for cell in cells
        )
        self._nprobe_source = metadata.get("nprobe_source")
        self._payload = payload
        self._spec = IndexSpec.from_host(self._cells, payload)
        context = self._zones.context
        if payload["kv8"].dtype != torch.uint8 or tuple(payload["kv8"].shape) != (
            4,
            1,
            context,
            512,
        ):
            raise ValueError("invalid FP8 attention record payload")
        for name, shape, dtype in (
            ("scales", (4, 256), torch.float32),
            ("residual2", (4 * context, 64), torch.uint8),
            ("residual4", (4 * context, 128), torch.uint8),
        ):
            if tuple(payload[name].shape) != shape or payload[name].dtype != dtype:
                raise ValueError(f"invalid static payload: {name}")
        if any(len(payload[name]) != 4 for name in ("coarse", "fine", "postings")):
            raise ValueError("four static cell payloads required")
        self._device = self._tt = self._device_payload = None
        self._bound_provider = None
        self._borrowers = 0
        self._closed = False

    @classmethod
    def _from_device(cls, spec, buffers, *, tt, device, posting_bound):
        if len(spec.cells) != 4 or len(spec.postings) != 4:
            raise ValueError("four native index cells required")
        required = {
            "coarse",
            "fine",
            "query_scales",
            "residual2",
            "residual4",
            "postings",
            "kv8",
        }
        if set(buffers) != required:
            raise ValueError("incomplete native static buffers")
        obj = cls.__new__(cls)
        obj._spec = spec
        obj._zones = AttentionZones.from_fixture(
            [c.runtime() for c in spec.cells], context=spec.cells[0].context
        )
        obj._nprobe_source = "device build"
        obj._cells = obj._payload = None
        obj._tt, obj._device, obj._device_payload = tt, device, buffers
        obj._bound_provider = posting_bound
        obj._borrowers = 0
        obj._closed = False
        return obj

    @classmethod
    def load(
        cls, path: str | Path, *, nprobe: int | Sequence[int] | None = None
    ) -> SeoulKV4Index:
        """Read a complete artifact; Stage-I-only files need from_legacy()."""
        cells, metadata, payload = complete.load(path)
        if nprobe is not None:
            if len(cells) != 4:
                raise ValueError("SeoulKV4 requires four ordered index cells")
            probes = _probe_counts(
                nprobe, min(len(cell["centroids"]) for cell in cells)
            )
            cells = [dict(cell, p=p) for cell, p in zip(cells, probes, strict=True)]
            metadata = dict(metadata, nprobe_source="load override")
        return cls(cells, metadata, payload=payload)

    @classmethod
    def from_legacy(cls, path, k, v, *, nprobe=None):
        """Complete an old Stage-I archive using original K/V, without clustering."""
        cls._validate_kv(k, v)
        cells, metadata = load_index(path)
        if len(cells) != 4 or any(c["context"] != k.shape[1] for c in cells):
            raise ValueError("legacy index and K/V context mismatch")
        for head, cell in enumerate(cells):
            if fingerprint(k[head]) != cell["key_hash"]:
                raise ValueError(f"Stage-I index K fingerprint mismatch at cell {head}")
        if nprobe is not None:
            probes = _probe_counts(nprobe, min(len(c["centroids"]) for c in cells))
            cells = [dict(c, p=p) for c, p in zip(cells, probes)]
            metadata = dict(metadata, nprobe_source="load override")
        cells = [
            {name: value for name, value in c.items() if name not in QUERY_FIELDS}
            for c in cells
        ]
        return cls(cells, metadata, payload=_payload.build(cells, k, v))

    def dump(self, path: str | Path) -> None:
        """Save all summaries and FP8 K/V, without requiring original inputs."""
        self._require_open()
        complete.dump(
            path, self._cells, {"nprobe_source": self._nprobe_source}, self._payload
        )

    @classmethod
    def build(
        cls,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        sink: int = 128,
        local: int = 256,
        nprobe: int | Sequence[int] = DEFAULT_NPROBE,
        lam: float = 0.0625,
        seed: int = 0,
        build_device: str | torch.device = "cpu",
    ) -> SeoulKV4Index:
        """Build a complete host artifact from CPU BF16 K/V [4,T,256]."""
        cls._validate_kv(k, v)
        context = k.shape[1]
        if not 6400 <= context <= 524288 or context % 4:
            raise ValueError("unsupported context for the fixed SeoulKV4 profile")
        if type(sink) is not int or type(local) is not int:
            raise ValueError("sink and local must be integer token counts")
        zones = AttentionZones(context, sink, local)
        retrieval_tokens = zones.local_begin - sink
        if retrieval_tokens < _KernelOptions.skv4_stage15_m:
            raise ValueError(
                f"retrieval zone needs at least {_KernelOptions.skv4_stage15_m} keys "
                "for the fixed Stage-1.5 profile"
            )
        nc = centroid_count(retrieval_tokens)
        if nc > 65536:
            raise ValueError(
                "centroid count exceeds the Fine selector's 16-bit positions"
            )
        probes = _probe_counts(nprobe, nc)
        if (
            isinstance(lam, bool)
            or not isinstance(lam, Real)
            or not (math.isfinite(lam) and lam >= 0)
        ):
            raise ValueError("lam must be finite and nonnegative")
        if type(seed) is not int or not 0 <= seed <= 2**63 - 1:
            raise ValueError("seed must be a nonnegative signed 64-bit integer")
        device = torch.device(build_device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("build_device must be a PyTorch CPU or CUDA device")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError(
                "build_device requests CUDA, but PyTorch CUDA is unavailable"
            )
        cells = [
            build_stage1_cell(
                k[head],
                p=p,
                lam=float(lam),
                seed=seed,
                r0=sink,
                r1=zones.local_begin,
                device=device,
            )
            for head, p in enumerate(probes)
        ]
        return cls(
            cells,
            {"nprobe_source": "explicit (build)"},
            payload=_payload.build(cells, k, v),
        )

    @staticmethod
    def _validate_kv(k, v):
        if not (
            isinstance(k, torch.Tensor)
            and k.device.type == "cpu"
            and k.dtype == torch.bfloat16
            and k.ndim == 3
            and k.shape[0] == 4
            and k.shape[2] == 256
        ):
            raise ValueError(
                "expected CPU BF16 post-RoPE K [4,T,256]; TT build is not implemented"
            )
        if not (
            isinstance(v, torch.Tensor)
            and v.device == k.device
            and v.dtype == k.dtype
            and v.shape == k.shape
        ):
            raise ValueError("V must match K's shape, dtype, and CPU device")
        if not torch.isfinite(k).all() or not torch.isfinite(v).all():
            raise ValueError("K/V must be finite")

    def _require_open(self):
        if self._closed:
            raise RuntimeError("SeoulKV4Index is closed")

    def _acquire(self, device):
        self._require_open()
        if self._device is not None and self._device.id() != device.id():
            raise ValueError("index is materialized on another MeshDevice")
        self._borrowers += 1

    def _release(self):
        self._borrowers -= 1

    def _materialize(self, tt, device):
        self._require_open()
        if self._device is not None:
            if self._device.id() != device.id():
                raise ValueError("index is materialized on another MeshDevice")
            return self._device_payload
        buffers = _payload.upload(tt, device, self._payload)
        self._tt, self._device, self._device_payload = tt, device, buffers
        return buffers

    def to(self, device):
        """Materialize static buffers once on the borrowed device; return self."""
        self._require_open()
        from seoulkv4._runtime import _ttnn

        self._materialize(_ttnn(), device)
        return self

    def close(self):
        if self._closed:
            return
        if self._borrowers:
            raise RuntimeError("close all SeoulKV4 borrowers before closing the index")
        if self._device is not None:
            self._tt.synchronize_device(self._device)
        self._device_payload = self._tt = self._device = self._payload = self._cells = (
            None
        )
        self._spec = self._bound_provider = None
        self._closed = True

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *args):
        self.close()

    def _runtime_cells(self):
        self._require_open()
        return [c.runtime() for c in self._spec.cells]

    def _posting_bound(self, slot, limit):
        from seoulkv4._kernels.stage15.seoulkv4_stage15_distributed_ingest import (
            posting_bound,
        )

        if self._bound_provider is not None:
            return self._bound_provider(slot, limit)
        return posting_bound(self._cells[slot]["offsets"], limit)

    def _reference_cells(self, q=None):
        self._require_open()
        if self._cells is None:
            raise RuntimeError("native reference inspection is not implemented yet")
        return self._live_cells(q)

    def _live_cells(self, q=None):
        """Private per-instance descriptors; the selector receives live device tags."""
        # Builders need CPU shape witnesses only when external Q/norm operands
        # are supplied. Device-first initialization must never read back Q.
        if q is None:
            q = torch.zeros((1, 1, 16, 256), dtype=torch.bfloat16)
        queries = q.reshape(4, 4, 256)
        return [
            dict(
                cell,
                q=queries[i],
                fine_scoring="post-scale-bf16",
                # Existing dynamic Fine builder needs a nonempty shape witness,
                # but never uploads these IDs when external tags are present.
                coarse_ids=torch.arange(int(cell["p"]), dtype=torch.int32),
                head_mask=torch.full((int(cell["p"]),), 15, dtype=torch.uint8),
            )
            for i, cell in enumerate(self._cells)
        ]

    def metadata(self) -> dict:
        self._require_open()
        return {
            **self._zones.metadata(),
            "summary_codec": "group-scale-32-v1",
            "nprobe": [cell.p for cell in self._spec.cells],
            "lambda": [cell.lam for cell in self._spec.cells],
            "key_hashes": [cell.key_hash for cell in self._spec.cells],
            "nprobe_source": self._nprobe_source,
            "complete": True,
            "format_version": complete.VERSION,
            "materialized": self._device is not None,
        }
