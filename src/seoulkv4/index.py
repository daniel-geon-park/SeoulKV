"""Build or load a complete static cache/index without importing TTNN."""

from __future__ import annotations

from dataclasses import replace
from collections.abc import Sequence
from pathlib import Path

import torch

from seoulkv4 import _payload
from seoulkv4._heads import TILE_ROWS, validate_kv_heads
from seoulkv4._postings import bound_cell
from seoulkv4._spec import (
    HEAD_DIMS,
    IndexSpec,
    validate_centroid_count,
    validate_context,
    validate_lam,
    validate_probe_count,
)
from seoulkv4._codecs import complete, native
from seoulkv4._codecs.index import (
    QUERY_FIELDS,
    fingerprint,
    load_index,
    open_archive,
    read_metadata,
    require_group_scale_cell,
)
from seoulkv4._index_build import build_stage1_cell, centroid_count
from seoulkv4._kernels.common.attention_zones import AttentionZones
from seoulkv4.config import DEFAULT_NPROBE, _KernelOptions


def _probe_counts(nprobe: int | Sequence[int], nc: int, heads: int) -> tuple[int, ...]:
    if type(nprobe) is int:
        probes = (nprobe,) * heads
    elif isinstance(nprobe, Sequence) and not isinstance(nprobe, (str, bytes)):
        probes = tuple(nprobe)
    else:
        raise ValueError("nprobe must be an integer or a sequence of per-head integers")
    if len(probes) != heads:
        raise ValueError(f"nprobe must contain {heads} per-head integers")
    for p in probes:
        validate_probe_count(p, nc)
    return probes


def _build_options(context, sink, local, nprobe, lam, seed, *, heads):
    validate_kv_heads(heads)
    validate_context(context)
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
    validate_centroid_count(nc)
    probes = _probe_counts(nprobe, nc, heads)
    validate_lam(lam)
    if type(seed) is not int or not 0 <= seed <= 2**63 - 1:
        raise ValueError("seed must be a nonnegative signed 64-bit integer")
    return zones, nc, probes


class SeoulKV4Index:
    """Own the retrieval summary, all FP8 values and only the dense FP8 keys."""

    def __init__(self, cells, metadata, *, payload):
        heads = validate_kv_heads(len(cells))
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
        # Legacy fixtures can have a larger research budget. Check the
        # effective value after any explicit load override, before casting.
        for cell in self._cells:
            validate_probe_count(cell["p"], len(cell["centroids"]))
        self._payload = payload
        self._spec = IndexSpec.from_host(self._cells, payload)
        d = self._spec.head_dim
        if any(c["centroids"].shape[-1] != d for c in self._cells):
            raise ValueError("inconsistent head dimensions")
        context = self._zones.context
        from seoulkv4._codecs import records

        records.validate(payload, self._spec)
        for name, shape, dtype in (
            ("scales", (heads, d), torch.float32),
            ("residual2", (heads * context, d // 4), torch.uint8),
            ("residual4", (heads * context, d // 2), torch.uint8),
        ):
            if tuple(payload[name].shape) != shape or payload[name].dtype != dtype:
                raise ValueError(f"invalid static payload: {name}")
        if any(len(payload[name]) != heads for name in ("coarse", "fine", "postings")):
            raise ValueError("expected one static payload per KV head")
        self._device = self._tt = self._device_payload = None
        self._bound_provider = None
        self._bound_cache = {}
        self._build_report = None
        self._inspection = None
        self._format_version = complete.VERSION
        self._borrowers = 0
        self._append_owner = False
        self._closed = False

    @classmethod
    def _from_device(cls, spec, buffers, *, tt, device, posting_bound=None):
        required = {
            "coarse",
            "fine",
            "query_scales",
            "residual2",
            "residual4",
            "postings",
            "kv8",
            "dense_k",
        }
        if not required <= set(buffers) or set(buffers) - required - {"posting_bounds"}:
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
        obj._bound_cache = {}
        obj._build_report = None
        obj._inspection = None
        obj._format_version = native.VERSION
        obj._borrowers = 0
        obj._append_owner = False
        obj._closed = False
        return obj

    @classmethod
    def _from_host_native(cls, spec, payload):
        obj = cls._from_device(spec, payload, tt=None, device=None)
        obj._payload, obj._device_payload = payload, None
        obj._nprobe_source = "native archive"
        return obj

    @classmethod
    def load(
        cls, path: str | Path, *, nprobe: int | Sequence[int] | None = None
    ) -> SeoulKV4Index:
        """Read a complete artifact; Stage-I-only files need from_legacy()."""
        with open_archive(path) as archive:
            version = read_metadata(archive)["version"]
        if version in (6, 9, 11, 13, native.VERSION):
            spec, payload = native.load(path)
            if nprobe is not None:
                probes = _probe_counts(
                    nprobe, min(c.ncentroids for c in spec.cells), spec.n_kv_heads
                )
                spec = replace(
                    spec,
                    cells=tuple(
                        replace(c, p=p) for c, p in zip(spec.cells, probes, strict=True)
                    ),
                )
            obj = cls._from_host_native(spec, payload)
            if nprobe is not None:
                obj._nprobe_source = "load override"
            return obj
        cells, metadata, payload = complete.load(path)
        if nprobe is not None:
            probes = _probe_counts(
                nprobe, min(len(cell["centroids"]) for cell in cells), len(cells)
            )
            cells = [dict(cell, p=p) for cell, p in zip(cells, probes, strict=True)]
            metadata = dict(metadata, nprobe_source="load override")
        return cls(cells, metadata, payload=payload)

    @classmethod
    def from_legacy(cls, path, k, v, *, nprobe=None):
        """Complete a grouped Stage-I archive using original K/V, without clustering."""
        cls._validate_kv(k, v)
        cells, metadata = load_index(path)
        complete.require_grouped_version(metadata["version"])
        validate_context(k.shape[1])
        if len(cells) != k.shape[0] or any(c["context"] != k.shape[1] for c in cells):
            raise ValueError("legacy index and K/V context mismatch")
        for head, cell in enumerate(cells):
            validate_centroid_count(len(cell["centroids"]))
            if fingerprint(k[head]) != cell.get("key_hash"):
                raise ValueError(f"Stage-I index K fingerprint mismatch at cell {head}")
        if nprobe is not None:
            probes = _probe_counts(
                nprobe, min(len(c["centroids"]) for c in cells), len(cells)
            )
            cells = [dict(c, p=p) for c, p in zip(cells, probes)]
            metadata = dict(metadata, nprobe_source="load override")
        cells = [
            bound_cell(
                {name: value for name, value in c.items() if name not in QUERY_FIELDS}
            )
            for c in cells
        ]
        return cls(cells, metadata, payload=_payload.build(cells, k, v))

    def dump(self, path: str | Path) -> None:
        """Save all summaries, FP8 values and dense keys without original inputs."""
        self._require_open()
        if self._format_version == native.VERSION:
            native.dump(path, self._spec, self._host_payload())
            return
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
        build_device: str | torch.device | None = None,
    ) -> SeoulKV4Index:
        """Build a complete index from CPU Torch or device TTNN BF16 K/V."""
        host = isinstance(k, torch.Tensor)
        if host != isinstance(v, torch.Tensor):
            raise ValueError("K/V must both be CPU Torch or both device TTNN tensors")
        if host:
            cls._validate_kv(k, v)
            tt = mesh = None
        else:
            from seoulkv4._runtime import _ttnn

            tt = _ttnn()
            mesh = cls._validate_device_kv(tt, k, v)
            if build_device is not None:
                raise ValueError("TTNN input chooses its MeshDevice; omit build_device")
        context = int(k.shape[1])
        zones, nc, probes = _build_options(
            context, sink, local, nprobe, lam, seed, heads=int(k.shape[0])
        )
        if not host:
            from seoulkv4._build.pipeline import build

            spec, buffers, report = build(
                tt,
                mesh,
                k,
                v,
                sink=sink,
                local=local,
                nc=nc,
                probes=probes,
                lam=lam,
                seed=seed,
            )
            index = cls._from_device(spec, buffers, tt=tt, device=mesh)
            index._build_report = report
            return index
        device = torch.device("cpu" if build_device is None else build_device)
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
    def _validate_device_kv(tt, k, v):
        if not isinstance(k, tt.Tensor) or not isinstance(v, tt.Tensor):
            raise ValueError(
                "expected device TTNN BF16 K/V [K,T,D] for D in (128, 192, 256)"
            )
        if (
            k.dtype != tt.bfloat16
            or v.dtype != tt.bfloat16
            or len(k.shape) != 3
            or k.shape[-1] not in HEAD_DIMS
            or tuple(v.shape) != tuple(k.shape)
        ):
            raise ValueError(
                "expected matching device TTNN BF16 K/V [K,T,D] for D in (128, 192, 256)"
            )
        validate_kv_heads(int(k.shape[0]))
        for tensor in (k, v):
            if not tt.is_tensor_storage_on_device(tensor) or not tensor.is_allocated():
                raise ValueError("TTNN K/V require allocated device storage")
            if tt.is_sharded(tensor):
                raise ValueError("sharded index-build inputs are not supported yet")
            if tensor.layout not in (tt.ROW_MAJOR_LAYOUT, tt.TILE_LAYOUT):
                raise ValueError("index build supports row-major/tile input")
        device = k.device()
        if len(device.get_device_ids()) != 1 or device.id() != v.device().id():
            raise ValueError("K/V must belong to the same single-board MeshDevice")
        return device

    @staticmethod
    def _validate_kv(k, v):
        if not (
            isinstance(k, torch.Tensor)
            and k.device.type == "cpu"
            and k.dtype == torch.bfloat16
            and k.ndim == 3
            and k.shape[2] in HEAD_DIMS
        ):
            raise ValueError(
                "expected CPU BF16 post-RoPE K [K,T,D] for D in (128, 192, 256)"
            )
        validate_kv_heads(k.shape[0])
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

    def _acquire(self, device, *, append=False):
        self._require_open()
        if self._device is not None and self._device.id() != device.id():
            raise ValueError("index is materialized on another MeshDevice")
        if self._append_owner or (append and self._borrowers):
            raise RuntimeError(
                "an appendable engine needs exclusive access to this index"
            )
        self._append_owner = append
        self._borrowers += 1

    def _release(self):
        self._borrowers -= 1
        self._append_owner = False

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
        self._spec = self._bound_provider = self._bound_cache = self._build_report = (
            self._inspection
        ) = None
        self._closed = True

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *args):
        self.close()

    def _runtime_cells(self):
        self._require_open()
        return [
            dict(c.runtime(), head_dim=self._spec.head_dim) for c in self._spec.cells
        ]

    def _posting_bound(self, slot, limit):
        from seoulkv4._kernels.stage15.seoulkv4_stage15_distributed_ingest import (
            posting_bound,
        )

        if self._bound_provider is not None:
            return self._bound_provider(slot, limit)
        if self._cells is None:
            if not 0 <= limit <= 512:
                raise ValueError("posting bound limit exceeds supported frontier")
            key = (slot, limit)
            if key not in self._bound_cache:
                if self._payload is not None:
                    self._bound_cache[key] = int(
                        self._payload["posting_bounds"][slot].flatten()[limit]
                    )
                else:
                    source = self._device_payload["posting_bounds"][slot]
                    page = self._tt.slice(
                        source, (limit // 16, 0), (limit // 16 + 1, 16)
                    )
                    self._bound_cache[key] = int(
                        self._tt.to_torch(page).flatten()[limit % 16]
                    )
            return self._bound_cache[key]
        return posting_bound(self._cells[slot]["offsets"], limit)

    def _reference_cells(self, q=None):
        self._require_open()
        return self._live_cells(q)

    def _host_payload(self):
        self._require_open()
        if self._payload is not None:
            return self._payload
        from seoulkv4._native import snapshot

        # An explicit diagnostic/export readback does not change materialization
        # or retain expanded CPU cache data in the normal device-built index.
        return snapshot(self._tt, self._device, self._device_payload, self._spec)

    def _reference_bundle(self):
        self._require_open()
        if self._cells is not None:
            return self._cells, self._payload
        if self._inspection is None:
            from seoulkv4._native import inspect

            self._inspection = inspect(self._spec, self._host_payload())
        return self._inspection

    def _live_cells(self, q=None):
        """Private per-instance descriptors; the selector receives live device tags."""
        # Builders need CPU shape witnesses only when external Q/norm operands
        # are supplied. Device-first initialization must never read back Q.
        k = self._spec.n_kv_heads
        if q is None:
            q = torch.zeros((k, TILE_ROWS, self._spec.head_dim), dtype=torch.bfloat16)
        queries = q.reshape(k, -1, self._spec.head_dim)
        cells, _ = self._reference_bundle()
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
            for i, cell in enumerate(cells)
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
            "head_dim": self._spec.head_dim,
            "n_kv_heads": self._spec.n_kv_heads,
            "build_backend": self._spec.backend,
            "build_seed": self._spec.seed,
            "build_seconds": self._build_report,
            "format_version": self._format_version,
            "materialized": self._device is not None,
        }
