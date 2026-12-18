"""Reusable synchronous TT-Metal builder for independent layer indexes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from time import perf_counter

from .config import DEFAULT_NPROBE
from .index import SeoulKV4Index, _build_options


class SeoulKV4IndexBuilder:
    """Borrow a single Blackhole mesh and reuse one fixed-shape build on CQ 0.

    Prepare once with actual device K/V, optionally capture, and call build
    for each layer. Each index owns its buffers and survives builder.close().
    Calls are synchronous, single-caller and outside any other trace capture.
    """

    def __init__(
        self,
        *,
        device,
        sink: int = 128,
        local: int = 256,
        nprobe: int | Sequence[int] = DEFAULT_NPROBE,
        lam: float = 0.0625,
        seed: int = 0,
    ):
        from ._runtime import _ttnn

        self._tt = _ttnn()
        self._device = device
        self._options = dict(sink=sink, local=local, nprobe=nprobe, lam=lam, seed=seed)
        self._closed = False
        self._queue = self._slots = self._spec = self._buffers = None
        self.last_build = None

    @property
    def captured(self):
        return self._queue is not None and self._queue.trace is not None

    def _validate(self, k, v):
        if self._closed:
            raise RuntimeError("index builder is closed")
        mesh = SeoulKV4Index._validate_device_kv(self._tt, k, v)
        if mesh.id() != self._device.id():
            raise ValueError("K/V must be on the builder's MeshDevice")
        if self._slots is not None and tuple(k.shape) != tuple(self._slots[0].shape):
            raise ValueError("K/V shape changed after preparation")

    def _stage(self, k, v):
        from ._build import encoding, publish

        rows = [encoding.row_storage(self._tt, self._device, t) for t in (k, v)]
        publish.copy_pairs(self._tt, self._device, zip(rows, self._slots, strict=True))

    def prepare(self, k, v):
        """Allocate and warm with real K/V. The caller may release them on return."""
        from ._build import pipeline
        from ._build.leaf_schedule import WORKERS
        from ._build.sequence import LayerSequence

        self._validate(k, v)
        if self._queue is not None:
            raise RuntimeError("builder is already prepared")
        tt, device = self._tt, self._device
        context = int(k.shape[1])
        zones, nc, probes = _build_options(context, **self._options)
        grid = device.compute_with_storage_grid_size()
        if (
            grid.x * grid.y != WORKERS
            or nc > 32768
            or not 65536 <= zones.local_begin - zones.sink <= 131072
        ):
            raise ValueError(
                "use SeoulKV4Index.build outside the fixed 110-worker profile"
            )
        self._options["nprobe"] = probes
        self._queue = LayerSequence(tt, device)
        try:
            self._slots = tuple(
                tt.allocate_tensor_on_device(
                    tt.Shape(tuple(k.shape)),
                    tt.bfloat16,
                    tt.ROW_MAJOR_LAYOUT,
                    device,
                    tt.DRAM_MEMORY_CONFIG,
                )
                for _ in range(2)
            )
            self._stage(k, v)
            self._spec, self._buffers, _ = pipeline.build(
                tt,
                device,
                *self._slots,
                sink=zones.sink,
                local=zones.local,
                nc=nc,
                probes=probes,
                lam=self._options["lam"],
                seed=self._options["seed"],
                queue=self._queue,
            )
        except BaseException:
            self._release()
            raise
        return self

    def capture(self):
        """Record all build producers once. Staging and publication remain dynamic."""
        from ._build.leaf_replay import can_trace

        if self._queue is None:
            raise RuntimeError("prepare the builder before capture")
        if not can_trace(self._tt, self._device):
            raise RuntimeError("reserve at least 4 MiB of free contiguous trace space")
        self._queue.record()
        return self

    def build(self, k, v) -> SeoulKV4Index:
        """Stage the current device inputs and return a new independent index."""
        from ._build import publish
        from ._build.sequence import CapacityMiss

        self.last_build = None
        start = perf_counter()
        self._validate(k, v)
        tt, device = self._tt, self._device
        try:
            if self._queue is None:
                self.prepare(k, v)
                staged = start
                mode = "prepare"
                if self._queue.initial_miss:
                    raise CapacityMiss(self._queue.initial_miss)
            else:
                self._stage(k, v)
                staged = perf_counter()
                mode = "trace" if self.captured else "prepared"
                self._queue.execute()
        except CapacityMiss as exc:
            # The bounded run has drained. Rebuild from the original tensors.
            index = SeoulKV4Index.build(k, v, **self._options)
            self.last_build = dict(
                mode="fallback", reason=str(exc), total=perf_counter() - start
            )
            return index
        completed = perf_counter()
        spec = replace(self._spec, postings=tuple(dict(s) for s in self._spec.postings))
        buffers = publish.snapshot(tt, device, self._buffers, spec)
        index = SeoulKV4Index._from_device(spec, buffers, tt=tt, device=device)
        end = perf_counter()
        self.last_build = dict(
            mode=mode,
            staging=staged - start,
            execution=completed - staged,
            publication=end - completed,
            total=end - start,
        )
        return index

    def _release(self):
        if self._queue is not None:
            self._queue.close()
        self._queue = self._slots = self._spec = self._buffers = None

    def close(self):
        """Drain the queue and release builder-owned buffers and trace."""
        self._release()
        self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("index builder is closed")
        return self

    def __exit__(self, *args):
        self.close()
