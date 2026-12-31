"""Borrowed view of the reusable native attention outputs."""

from __future__ import annotations

import weakref

import torch

from ._heads import TILE_ROWS


class DecodeResult:
    """One native tensor per KV head, valid until the next public run or close."""

    def __init__(self, owner, generation):
        self._owner_ref = weakref.ref(owner)
        self._generation = generation

    def _owner(self):
        owner = self._owner_ref()
        if owner is None or owner._closed or owner._generation != self._generation:
            raise RuntimeError(
                "SeoulKV4 result is no longer live; read back before the next run or close"
            )
        return owner

    @property
    def device_tensors(self) -> tuple:
        """Native layout per KV head: [ceil(G/4), 32, 4, D]. Do not retain across close."""
        return tuple(self._owner()._require_initialized()["selector"]["outputs"])

    def to_torch(self) -> torch.Tensor:
        """Synchronize and copy the head diagonal into a CPU [1,1,H,D] tensor."""
        owner = self._owner()
        owner.synchronize()
        # Host model autocast must preserve the BF16 wire format at readback.
        with torch.autocast("cpu", enabled=False):
            groups = []
            layout = owner._require_initialized()["layout"]
            lanes = torch.arange(TILE_ROWS)
            for item in self.device_tensors:
                rows = owner._tt.to_torch(item)
                diagonal = rows[:, lanes, lanes].flatten(0, 1)
                groups.append(diagonal[:layout.group])
            return torch.cat(groups, dim=0).reshape(1, 1, layout.n_heads, -1).contiguous()
