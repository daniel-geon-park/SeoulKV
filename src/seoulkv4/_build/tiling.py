"""Row-major BF16 to 32-by-32 operand tiles, shared by both Lloyd levels."""

from enum import IntEnum

from seoulkv4._kernels.common.cb_layout import cpp_defines
from .dm import BuildCB


class TileCB(IntEnum):
    ROWS = 2
    TILES = 3


def buffers(tt, dim=256):
    return [(cb, tt.bfloat16, 2048, 2 * (dim // 32)) for cb in TileCB]


HEADER = cpp_defines(TileCB)

TILE_OPERANDS = HEADER + f"#define TILE_READER {int(BuildCB.SCRATCH)}\n" + r"""
constexpr uint32_t width = SKV4_TILES;
#if BUILD_SCRATCH == TILE_READER
constexpr uint32_t row_bytes = 2 * SKV4_DIM;
static_assert(MEM_ZEROS_SIZE >= row_bytes);
const auto src = TensorAccessor(rows_args, LEAF_ARG(BUILD_RT_SRC), row_bytes);
const uint32_t n = LEAF_ARG(BUILD_RT_ROWS_COUNT);
#else
constexpr uint32_t tile_bytes = 2048;
const auto dst = TensorAccessor(tiles_args, LEAF_ARG(BUILD_RT_DST), tile_bytes);
#endif
#ifdef BUILD_RT_ROW_BASE
const uint32_t row_base = LEAF_ARG(BUILD_RT_ROW_BASE);
#else
constexpr uint32_t row_base = 0;
#endif
#if BUILD_SCRATCH == TILE_READER
#ifdef BUILD_RT_SOURCE_ROW
const uint32_t source_row = LEAF_ARG(BUILD_RT_SOURCE_ROW);
#else
const uint32_t source_row = row_base;
#endif
#endif
for (uint32_t b = LEAF_ARG(BUILD_RT_FIRST); b < LEAF_ARG(BUILD_RT_LAST); ++b) {
#if BUILD_SCRATCH == TILE_READER
    cb_reserve_back(SKV4_CB_ROWS, width);
    const uint32_t base = get_write_ptr(SKV4_CB_ROWS);
#ifdef BUILD_RT_ID_OFFSET
    const uint32_t live = LEAF_ARG(BUILD_RT_LIVE);
    if (live) {
        // Seed positions are relative to the unpadded bucket in rows.
        // Feed the same 32 rows to tilize and to the row-major arena.
        const uint32_t first = b*32, pos = LEAF_ARG(BUILD_RT_ID_OFFSET) + first;
        const uint32_t key_row = LEAF_ARG(BUILD_RT_KEY_ROW);
        const uint32_t count = live-first < 32 ? live-first : 32;
        const uint32_t index_base = get_write_ptr(BUILD_SCRATCH);
        auto ids = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(index_base);
        for (uint32_t p = 0; p*16 < pos%16 + count; ++p)
            noc_async_read<64>(indices.get_noc_addr(pos/16+p), index_base+64*p, 64);
        noc_async_read_barrier();
        for (uint32_t i = 0; i < 32; ++i) {
            const auto addr = i < count ? rows.get_noc_addr(key_row+ids[pos%16+i])
                                        : get_noc_addr(MEM_ZEROS_BASE);
            noc_async_read<row_bytes>(addr, base+i*row_bytes, row_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < 32; ++i)
            noc_async_write<row_bytes>(base+i*row_bytes, src.get_noc_addr(row_base+first+i), row_bytes);
        noc_async_write_barrier();
    } else
#endif
    {
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t row = b * 32 + r;
            const uint64_t addr = row < n ? src.get_noc_addr(source_row + row) : get_noc_addr(MEM_ZEROS_BASE);
            noc_async_read(addr, base + r * row_bytes, row_bytes);
        }
        noc_async_read_barrier();
    }
    cb_push_back(SKV4_CB_ROWS, width);
#else
    cb_wait_front(SKV4_CB_TILES, width);
    const uint32_t packed = get_read_ptr(SKV4_CB_TILES);
    for (uint32_t t = 0; t < width; ++t)
        noc_async_write(packed + t * tile_bytes, dst.get_noc_addr((row_base / 32 + b) * width + t), tile_bytes);
    noc_async_write_barrier();
    cb_pop_front(SKV4_CB_TILES, width);
#endif
}
"""

COMPUTE = HEADER + r"""
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"

void kernel_main() {
    constexpr uint32_t input = SKV4_CB_ROWS, output = SKV4_CB_TILES, width = SKV4_TILES;
    compute_kernel_hw_startup(input, output);
    tilize_init(input, width, output);
    for (uint32_t b = LEAF_ARG(BUILD_RT_FIRST); b < LEAF_ARG(BUILD_RT_LAST); ++b) {
        cb_wait_front(input, width);
        cb_reserve_back(output, width);
        tilize_block(input, width, output);
        cb_pop_front(input, width);
        cb_push_back(output, width);
    }
    tilize_uninit(input, output);
}
"""
