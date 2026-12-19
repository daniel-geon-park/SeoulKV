"""Append a single FP8 attention record per KV head at a common token position."""

import torch

from .dm import launch


def write_record(tt, device, records, k, v, position):
    # One BF16 [V|K] page per head; use the index builder's exact E4M3 encoder.
    source = tt.from_torch(
        torch.cat((v, k), dim=-1),
        device=device,
        dtype=tt.bfloat16,
        layout=tt.ROW_MAJOR_LAYOUT,
    )
    stride, width = tuple(records.shape)[-2:]
    launch(
        tt,
        device,
        r"""
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t head = get_arg_val<uint32_t>(BUILD_RT_HEAD);
const uint32_t page = get_arg_val<uint32_t>(BUILD_RT_PAGE);
constexpr uint32_t width = get_compile_time_arg_val(BUILD_CT_WIDTH);
noc_async_read(get_noc_addr(head, source), base, 2 * width);
noc_async_read_barrier();
auto row = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(base);
auto record = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base + 1024);
for (uint32_t d = 0; d < width; ++d) record[d] = fp8(row[d]);
noc_async_write(base + 1024, get_noc_addr(page, records), width);
noc_async_write_barrier();
""",
        dict(source=source, records=records),
        pages=dict(source=2 * width, records=width),
        scalars=dict(width=width),
        jobs=[dict(head=h, page=h * stride + position) for h in range(4)],
        scratch=1536,
    )
