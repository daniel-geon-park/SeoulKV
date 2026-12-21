"""Align narrow DRAM gathers before publishing fixed-stride scorer tiles."""

# DRAM reads on Blackhole must land at the matching offset in a 64-byte
# line. One private 4 KiB CB holds 32 rows including the worst 48-byte
# offset. Copy only live fields into the fixed scorer layout in local L1.
GATHER = r"""
#include "api/dataflow/dataflow_api.h"
template <uint32_t bytes>
struct PlaneGather {
    uint32_t source[32];
    inline void issue(uint64_t addr, uint32_t row, uint32_t dst) {
        if constexpr (bytes % 64 == 0) {
            noc_async_read(addr, dst, 64);
            if constexpr (bytes == 128) noc_async_read(addr+64, dst+1024, 64);
        } else {
            const uint32_t offset = static_cast<uint32_t>(addr) & 63u;
            const uint32_t base = get_write_ptr(SKV4_CB_ROW_SCRATCH) + 128*row;
            source[row] = base + offset;
            noc_async_read(addr - offset, base, (offset + bytes + 63u) & ~63u);
        }
    }
    // Stage 1.6 zero-fills the unused suffix and clears its scratch pointers.
    // Each row has a private 64-byte slot. For an aligned short row the
    // original line can land there directly. Its padding lanes are ignored.
    inline void issue_middle(uint64_t addr, uint32_t row, uint32_t dst) {
        static_assert(bytes <= 64);
        if constexpr (bytes < 64) {
            if ((static_cast<uint32_t>(addr) & 63u) == 0) {
                source[row] = 0;  // Scratch addresses are always nonzero.
                noc_async_read(addr, dst, 64);
                return;
            }
        }
        issue(addr, row, dst);
    }
    inline void finish_middle_tile(uint32_t tile) {
        static_assert(bytes <= 64);
        if constexpr (bytes < 64) {
            noc_async_read_one_packet_set_state(
                get_noc_addr(get_write_ptr(SKV4_CB_ROW_SCRATCH)), bytes);
            for (uint32_t face = 0; face < 2; ++face) {
                #pragma GCC unroll 16
                for (uint32_t row = 0; row < 16; ++row) {
                    const uint32_t src = source[face * 16 + row];
                    if (src) noc_async_read_one_packet_with_state(
                        src, tile + face * 2048 + row * 64);
                }
            }
            noc_async_read_barrier();
        }
    }
    inline void finish(uint32_t tile, uint32_t live) {
        if constexpr (bytes % 64 != 0) {
            for (uint32_t row = 0; row < live; ++row) {
                const uint32_t dst = tile + (row/16)*2048 + (row%16)*64;
                noc_async_read(get_noc_addr(source[row]), dst, bytes > 64 ? 64 : bytes);
                if constexpr (bytes > 64)
                    noc_async_read(get_noc_addr(source[row]+64), dst+1024, bytes-64);
            }
            noc_async_read_barrier();
        }
    }
};
"""
