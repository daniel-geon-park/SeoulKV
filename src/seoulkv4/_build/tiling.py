"""Row-major BF16 to 32-by-32 operand tiles, shared by both Lloyd levels."""

from enum import IntEnum

from seoulkv4._kernels.common.cb_layout import cpp_defines


class TileCB(IntEnum):
    ROWS = 2
    TILES = 3


def buffers(tt):
    return [(cb, tt.bfloat16, 2048, 8) for cb in TileCB]


HEADER = cpp_defines(TileCB)

TILE_OPERANDS = HEADER + r"""
constexpr uint32_t row_bytes = 512, tile_bytes = 2048, width = 8;
static_assert(MEM_ZEROS_SIZE >= row_bytes);
const auto src = TensorAccessor(rows_args, get_arg_val<uint32_t>(BUILD_RT_SRC), row_bytes);
const auto dst = TensorAccessor(tiles_args, get_arg_val<uint32_t>(BUILD_RT_DST), tile_bytes);
const uint32_t n = get_arg_val<uint32_t>(BUILD_RT_ROWS_COUNT);
#ifdef BUILD_RT_ROW_BASE
const uint32_t row_base = get_arg_val<uint32_t>(BUILD_RT_ROW_BASE);
#else
constexpr uint32_t row_base = 0;
#endif
for (uint32_t b = get_arg_val<uint32_t>(BUILD_RT_FIRST); b < get_arg_val<uint32_t>(BUILD_RT_LAST); ++b) {
    cb_reserve_back(SKV4_CB_ROWS, width);
    const uint32_t base = get_write_ptr(SKV4_CB_ROWS);
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t row = b * 32 + r;
        const uint64_t addr = row < n ? get_noc_addr(row_base + row, src) : get_noc_addr(MEM_ZEROS_BASE);
        noc_async_read(addr, base + r * row_bytes, row_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(SKV4_CB_ROWS, width);
    cb_wait_front(SKV4_CB_TILES, width);
    const uint32_t packed = get_read_ptr(SKV4_CB_TILES);
    for (uint32_t t = 0; t < width; ++t)
        noc_async_write(packed + t * tile_bytes, get_noc_addr((row_base / 32 + b) * width + t, dst), tile_bytes);
    noc_async_write_barrier();
    cb_pop_front(SKV4_CB_TILES, width);
}
"""

COMPUTE = HEADER + r"""
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"

void kernel_main() {
    constexpr uint32_t input = SKV4_CB_ROWS, output = SKV4_CB_TILES, width = 8;
    compute_kernel_hw_startup(input, output);
    tilize_init(input, width, output);
    for (uint32_t b = get_arg_val<uint32_t>(BUILD_RT_FIRST); b < get_arg_val<uint32_t>(BUILD_RT_LAST); ++b) {
        cb_wait_front(input, width);
        cb_reserve_back(output, width);
        tilize_block(input, width, output);
        cb_pop_front(input, width);
        cb_push_back(output, width);
    }
    tilize_uninit(input, output);
}
"""
