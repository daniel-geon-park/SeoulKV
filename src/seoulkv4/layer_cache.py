"""One frozen prompt index and a growing dense suffix for serialized layer evaluation."""

import torch
from torch.nn.functional import pad

from .api import SeoulKV4
from .index import SeoulKV4Index
from ._build.dm import launch


def _place_working_tables(tt, buffers, memory):
    """Copy only the tables with an L1 consumer; all other native handles are shared."""

    def move(tensor):
        return tt.to_memory_config(tensor, memory)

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


def _append_record(tt, device, records, k, v, position):
    # One BF16 [V|K] page per head; use the index builder's exact E4M3 encoder.
    source = tt.from_torch(
        torch.cat((v, k), dim=-1),
        device=device,
        dtype=tt.bfloat16,
        layout=tt.ROW_MAJOR_LAYOUT,
    )
    stride = int(records.shape[-2])
    launch(
        tt,
        device,
        r"""
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t head = get_arg_val<uint32_t>(BUILD_RT_HEAD);
const uint32_t page = get_arg_val<uint32_t>(BUILD_RT_PAGE);
noc_async_read(get_noc_addr(head, source), base, 1024);
noc_async_read_barrier();
auto row = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(base);
auto record = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base + 1024);
for (uint32_t d = 0; d < 512; ++d) record[d] = fp8(row[d]);
noc_async_write(base + 1024, get_noc_addr(page, records), 512);
noc_async_write_barrier();
""",
        dict(source=source, records=records),
        pages=dict(source=1024, records=512),
        scalars={},
        jobs=[dict(head=h, page=h * stride + position) for h in range(4)],
        scratch=1536,
    )


class LayerDecodeCache:
    """Park an inactive layer in device DRAM so all layers can share Blackhole L1."""

    def __init__(self, tt, device, spec, buffers, length, capacity):
        self.tt = tt
        self.device = device
        self._spec = spec
        self._buffers = buffers
        self.length = length
        self.capacity = capacity

    @classmethod
    def build(cls, device, k, v, *, capacity):
        """Build once on TT from CPU BF16 [4,T,256]; reserve a dense generation tail."""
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
            buffers = _place_working_tables(
                tt, index._device_payload, tt.DRAM_MEMORY_CONFIG
            )
            return cls(tt, device, index._spec, buffers, length, capacity)

    def append_and_run(self, q, k, v, *, position):
        """Append one CPU BF16 K/V [4,256] and attend through that position."""
        if self._buffers is None:
            raise RuntimeError("decode cache is closed")
        if position != self.length or position >= self.capacity:
            raise ValueError(
                f"invalid append position {position} for length {self.length}"
            )
        SeoulKV4._validate_query(q, device=self.device)
        for row in (k, v):
            if (
                row.shape != (4, 256)
                or row.device.type != "cpu"
                or row.dtype != torch.bfloat16
                or not torch.isfinite(row).all()
            ):
                raise ValueError("expected a finite CPU BF16 [4,256] K/V row")
        # Retrieval never addresses the reserved local range, so only the final
        # attention record is needed here. A failed call can overwrite the same row.
        _append_record(self.tt, self.device, self._buffers["kv8"], k, v, position)
        active = _place_working_tables(self.tt, self._buffers, self.tt.L1_MEMORY_CONFIG)
        with SeoulKV4Index._from_device(
            self._spec, active, tt=self.tt, device=self.device
        ) as index:
            with SeoulKV4(
                device=self.device, index=index, visible_length=position + 1
            ) as engine:
                output = engine.run(q).to_torch()
        self.length += 1
        return output

    def close(self):
        self._buffers = self._spec = self.tt = self.device = None
