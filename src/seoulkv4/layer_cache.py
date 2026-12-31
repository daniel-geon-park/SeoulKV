"""One frozen prompt index and a growing dense suffix for serialized layer evaluation."""

from torch.nn.functional import pad

from .api import SeoulKV4
from .index import SeoulKV4Index


def _park_index(tt, buffers):
    """Keep per-layer static data in DRAM and bind its native tensor accessors once."""

    def move(tensor):
        return tt.to_memory_config(tensor, tt.DRAM_MEMORY_CONFIG)

    return {
        **buffers,
        "query_scales": move(buffers["query_scales"]),
        "coarse": [
            {name: move(t) for name, t in cell.items()} for cell in buffers["coarse"]
        ],
        "fine": [dict(cell, tables=move(cell["tables"])) for cell in buffers["fine"]],
        "postings": [
            dict(cell, descriptors=move(cell["descriptors"]))
            for cell in buffers["postings"]
        ],
    }


class LayerDecodeCache:
    """Own one frozen prompt index, an append-only dense suffix and one decode engine."""

    def __init__(self, tt, device, spec, buffers, length, capacity):
        self.tt = tt
        self.device = device
        self._index = SeoulKV4Index._from_device(spec, buffers, tt=tt, device=device)
        self._engine = SeoulKV4(
            device=device,
            index=self._index,
            visible_length=length,
            append_capacity=capacity,
        )
        self.capacity = capacity

    @property
    def length(self):
        self._require_open()
        return self._engine.visible_length

    def _require_open(self):
        if self._engine is None:
            raise RuntimeError("decode cache is closed")

    @classmethod
    def build(cls, device, k, v, *, capacity):
        """Build once on TT from CPU BF16 [K,T,D]; reserve a dense generation tail."""
        import ttnn as tt

        SeoulKV4Index._validate_kv(k, v)
        length = k.shape[1]
        if type(capacity) is not int or not 6400 <= length < capacity <= 262144:
            raise ValueError("expected 6400 <= prompt length < capacity <= 262144")
        storage = (capacity + 3) // 4 * 4

        def upload(x):
            return tt.from_torch(
                pad(x, (0, 0, 0, storage - length)),
                device=device,
                dtype=tt.bfloat16,
                layout=tt.ROW_MAJOR_LAYOUT,
                memory_config=tt.DRAM_MEMORY_CONFIG,
            )

        with SeoulKV4Index.build(
            upload(k), upload(v), local=256 + storage - length
        ) as index:
            buffers = _park_index(tt, index._device_payload)
            return cls(tt, device, index._spec, buffers, length, capacity)

    def append(self, k, v, *, position=None):
        """Append one post-RoPE K and unrotated V (CPU BF16 [K,D]) at length."""
        self._require_open()
        self._engine.append(k, v, position=position)

    def run(self, q):
        """Attend through the last appended row and return CPU BF16 [1,1,16,D]."""
        self._require_open()
        return self._engine.run(q).to_torch()

    def append_and_run(self, q, k, v, *, position):
        self._require_open()
        SeoulKV4._validate_query(
            q, device=self.device, head_dim=self._index._spec.head_dim
        )
        previous_length = self.length
        self.append(k, v, position=position)
        try:
            return self.run(q)
        except Exception:
            # A failed wire call does not acknowledge or consume this position.
            self._engine._discard_failed_run(previous_length)
            raise

    def close(self):
        if self._engine is not None:
            try:
                self._engine.close()
            finally:
                self._index.close()
                self._engine = self._index = self.tt = self.device = None
