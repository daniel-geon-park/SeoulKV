"""Append a single FP8 attention record per KV head at a common token position."""

import torch

from .dm import launch


def write_record(tt, device, records, dense_k, k, v, position, dense_position):
    # One BF16 [V|K] page per head; use the index builder's exact E4M3 encoder.
    with torch.autocast("cpu", enabled=False):
        rows = torch.cat((v, k), dim=-1)
    source = tt.from_torch(
        rows,
        device=device,
        dtype=tt.bfloat16,
        layout=tt.ROW_MAJOR_LAYOUT,
    )
    stride, width = tuple(records.shape)[-2:]
    key_stride = int(dense_k.shape[-2])
    launch(
        tt,
        device,
        r"""
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t head = get_arg_val<uint32_t>(BUILD_RT_HEAD);
const uint32_t value_row = get_arg_val<uint32_t>(BUILD_RT_VALUE_ROW);
const uint32_t key_row = get_arg_val<uint32_t>(BUILD_RT_KEY_ROW);
constexpr uint32_t width = get_compile_time_arg_val(BUILD_CT_WIDTH);
constexpr uint32_t dim = width / 2;
noc_async_read(source.get_noc_addr(head), base, 2 * width);
noc_async_read_barrier();
auto row = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(base);
auto record = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base + 1024);
for (uint32_t d = 0; d < width; ++d) record[d] = fp8(row[d]);
noc_async_write(base + 1024, records.get_noc_addr(value_row/2) + (value_row%2)*dim, dim);
noc_async_write(base + 1024 + dim, dense_k.get_noc_addr(key_row/2) + (key_row%2)*dim, dim);
noc_async_write_barrier();
""",
        dict(source=source, records=records, dense_k=dense_k),
        pages=dict(source=2 * width, records=width, dense_k=width),
        scalars=dict(width=width),
        jobs=[
            dict(
                head=h,
                value_row=h * 2 * stride + position,
                key_row=h * 2 * key_stride + dense_position,
            )
            for h in range(k.shape[0])
        ],
        scratch=1536,
    )
