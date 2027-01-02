"""Public SeoulKV4 lifecycle; the caller owns the Tenstorrent device."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from seoulkv4 import _runtime
from seoulkv4._heads import HeadLayout, validate_q_heads
from seoulkv4._spec import validate_context
from seoulkv4._build.suffix import write_record
from seoulkv4.config import SeoulKV4Config, _KernelOptions
from seoulkv4.index import SeoulKV4Index
from seoulkv4.result import DecodeResult

if TYPE_CHECKING:
    import ttnn


class SeoulKV4:
    """Sparse decode over a frozen retrieval index with an optional growing dense suffix."""

    def __init__(
        self,
        *,
        device,
        index: SeoulKV4Index,
        config: SeoulKV4Config | None = None,
        visible_length: int | None = None,
        append_capacity: int | None = None,
    ):
        self._config = SeoulKV4Config() if config is None else config
        if not isinstance(self._config, SeoulKV4Config) or not isinstance(
            index, SeoulKV4Index
        ):
            raise TypeError("expected SeoulKV4Config and SeoulKV4Index")
        if device is None:
            raise ValueError("supply a caller-owned TTNN MeshDevice")
        context = index._zones.context
        validate_context(context)
        if visible_length is not None:
            index._zones.visible(visible_length)
        if append_capacity is not None and (
            type(append_capacity) is not int
            or visible_length is None
            or not visible_length <= append_capacity <= context
        ):
            raise ValueError(
                "append requires visible_length <= append_capacity <= allocated context"
            )
        index._acquire(device, append=append_capacity is not None)
        self._append_capacity = append_capacity
        self._device = device
        self._index = index
        self._args = _KernelOptions(
            context,
            self._config.stage15_capacity,
            self._config.debug,
            n_kv_heads=index._spec.n_kv_heads,
            visible_length=visible_length,
            append_enabled=append_capacity is not None,
        )
        self._state = None
        self._tt = None
        self._generation = 0
        self._has_result = False
        self._closed = False

    @staticmethod
    def _validate_query(q, *, device=None, head_dim=256):
        if isinstance(q, torch.Tensor):
            if (
                q.device.type != "cpu"
                or q.dtype != torch.bfloat16
                or q.ndim != 4
                or tuple(q.shape) != (1, 1, q.shape[2], head_dim)
            ):
                raise ValueError("expected CPU BF16 Q [1,1,H,D]")
            validate_q_heads(q.shape[2])
            # One reduction on the replay submission thread. aminmax propagates
            # NaNs and captures both signs of infinity without a per-element mask.
            lo, hi = q.aminmax()
            if not (math.isfinite(lo.item()) and math.isfinite(hi.item())):
                raise ValueError("CPU BF16 Q must be finite")
            return
        from seoulkv4._kernels.query_prepare.host import validate_device_query

        validate_device_query(_runtime._ttnn(), q, device=device, head_dim=head_dim)

    def _check_query(self, q):
        self._validate_query(
            q, device=self._device, head_dim=self._index._spec.head_dim
        )
        h = int(q.shape[2])
        if self._args.n_heads is None:
            HeadLayout(h, self._args.n_kv_heads)
        elif h != self._args.n_heads:
            raise ValueError("Q head count changed after initialization")
        return h

    def _require_open(self):
        if self._closed:
            raise RuntimeError("SeoulKV4 is closed")

    def _require_initialized(self):
        self._require_open()
        if self._state is None:
            raise RuntimeError("run(q) must initialize SeoulKV4 first")
        return self._state

    @property
    def initialized(self) -> bool:
        return self._state is not None

    @property
    def visible_length(self) -> int:
        self._require_open()
        return (
            self._args.context_len
            if self._args.visible_length is None
            else self._args.visible_length
        )

    def append(self, k, v, *, position=None) -> None:
        """Append one CPU BF16 [K,D] post-RoPE K and unrotated V to the dense suffix."""
        self._require_open()
        if self._append_capacity is None:
            raise RuntimeError(
                "reserve a dense suffix with visible_length and append_capacity"
            )
        if position is None:
            position = self.visible_length
        if (
            type(position) is not int
            or position != self.visible_length
            or position >= self._append_capacity
        ):
            raise ValueError(
                f"invalid append position {position} for length {self.visible_length} and capacity {self._append_capacity}"
            )
        for row in (k, v):
            if (
                not isinstance(row, torch.Tensor)
                or row.shape
                != (self._index._spec.n_kv_heads, self._index._spec.head_dim)
                or row.device.type != "cpu"
                or row.dtype != torch.bfloat16
                or not torch.isfinite(row).all()
            ):
                raise ValueError("expected a finite CPU BF16 [K,D] K/V row")
        tt = self._tt = _runtime._ttnn()
        buffers = self._index._materialize(tt, self._device)
        zones = self._index._zones
        dense_row = zones.sink + position - zones.local_begin
        write_record(
            tt,
            self._device,
            buffers["kv8"],
            buffers["dense_k"],
            k,
            v,
            position,
            dense_row,
        )
        # Keep an existing CPU archive mirror coherent without materializing
        # one for TT-built indexes. Invalidate only cached diagnostic views.
        if self._index._payload is not None:
            from seoulkv4._payload import fp8_bytes

            # Prefill may have created the archive tensors in inference mode
            # even when the caller performs decode outside that scope.
            with torch.inference_mode():
                for name, row, data in (
                    ("kv8", position, v),
                    ("dense_k", dense_row, k),
                ):
                    table = self._index._payload[name].view(k.shape[0], -1, k.shape[-1])
                    table[:, row].copy_(fp8_bytes(data))
        self._index._inspection = None
        self._set_visible_length(position + 1)

    def _discard_failed_run(self, position):
        # A failed ingest may leave sticky status in the workspace. Retry from
        # the last acknowledged row with a clean workspace and the same index.
        try:
            if self._tt is not None:
                self._tt.synchronize_device(self._device)
        finally:
            self._state = None
            self._generation += 1
            self._set_visible_length(position)

    def _bind_query(self, q):
        # Private benchmark trace bridge: binding stays outside capture/replay.
        self._check_query(q)
        _runtime.bind_query(self._require_initialized(), q, self._args)

    def _run_bound(self):
        state = self._require_initialized()
        # A partial submission may overwrite borrowed outputs even if it raises.
        self._generation += 1
        self._has_result = False
        _runtime.enqueue(state)
        self._has_result = True
        return DecodeResult(self, self._generation)

    def run(self, q: torch.Tensor | ttnn.Tensor) -> DecodeResult:
        """Build on the first invocation, then bind Q and enqueue without readback."""
        self._require_open()
        if self._state is None:
            # Reject invalid input before allocating anything. On a warm
            # workspace _bind_query already performs the full input check.
            args = replace(self._args, n_heads=self._check_query(q))
            self._tt = _runtime._ttnn()
            self._state = _runtime.initialize(
                self._tt, self._device, q, self._index, args
            )
            self._args = args
        self._bind_query(q)
        return self._run_bound()

    def _set_visible_length(self, end: int) -> None:
        """The owning layer cache publishes its written suffix on the decode queue."""
        self._require_open()
        if self._args.visible_length is None:
            raise RuntimeError("engine has no reserved dense window")
        if end != self._args.visible_length:
            zones = self._index._zones.visible(end)
            if self.initialized:
                _runtime.update_visible_length(self._state, zones)
            self._args = replace(self._args, visible_length=end)

    def synchronize(self) -> None:
        self._require_open()
        if self._tt is not None:
            self._tt.synchronize_device(self._device)
            if self._state is not None:
                try:
                    _runtime.check_status(self._state)
                except RuntimeError:
                    # Clearing a reported error must not make a failed result
                    # readable on a second attempt.
                    self._generation += 1
                    self._has_result = False
                    raise

    def metadata(self) -> dict:
        """Host-only configuration and program metadata; never reads device tensors."""
        self._require_open()
        return {
            **(_runtime.metadata(self._state) if self.initialized else {}),
            "initialized": self.initialized,
            "cache_layout": "flat",
            "index": self._index.metadata(),
        }

    def debug_snapshot(self) -> dict:
        """Read the latest logical final IDs from the explicit debug buffer."""
        state = self._require_initialized()
        if not self._config.debug:
            raise RuntimeError("debug_snapshot requires SeoulKV4Config(debug=True)")
        self.synchronize()
        if not self._has_result:
            raise RuntimeError("no valid decode result available")
        ids = self._tt.to_torch(state["selector"]["debug_indices"])
        layout = state["layout"]
        pages = ids.reshape(layout.n_kv_heads, -1, ids.shape[-1])
        return {"selected_ids": pages[:, : layout.group, : self._args.topk].long()}

    def close(self) -> None:
        """Release this instance's references after pending work; never close the device."""
        if self._closed:
            return
        try:
            self.synchronize()
        finally:
            self._closed = True
            self._index._release()
            self._state = self._index = None
            self._tt = self._device = None

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
