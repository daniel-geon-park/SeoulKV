"""Blocked two-bit GDDR gathers into the first and third faces of a scorer tile."""

GATHER = r"""
#include "api/dataflow/dataflow_api.h"
template <uint32_t row_bytes, uint32_t rows, uint32_t dst_stride>
struct PlaneGather {
    static_assert(rows == 4 || rows == 8);
    static_assert(dst_stride >= row_bytes);
    static constexpr uint32_t block_bytes = rows * row_bytes;
    static_assert(block_bytes % 64 == 0);
    static constexpr uint32_t slots = 32;
    static constexpr uint32_t scratch_bytes = slots * block_bytes + 63;
    const uint32_t ring;
    uint32_t previous = 0xffffffffu;
    uint32_t slot = slots - 1;
    uint32_t source[slots];

    explicit PlaneGather(uint32_t base) : ring((base + 63u) & ~63u) {}

    // At most 32 rows are outstanding. On a cross-tile hit the first row
    // needs the preceding slot, but at most 31 fresh reads can follow it.
    template <typename Accessor>
    inline void issue(const Accessor& plane, uint32_t key, uint32_t row) {
        const uint32_t block = key / rows;
        if (block != previous) {
            slot = (slot + 1) & (slots - 1);
            noc_async_read(get_noc_addr(block, plane), ring + slot * block_bytes, block_bytes);
            previous = block;
        }
        source[row] = ring + slot * block_bytes + (key % rows) * row_bytes;
    }

    // Caller fences GDDR reads first. Skip the two upper-plane faces.
    inline void finish(uint32_t tile, uint32_t live) {
        noc_async_read_one_packet_set_state(get_noc_addr(ring), row_bytes);
        for (uint32_t row = 0; row < live; ++row) {
            const uint32_t dst = tile + (row + (row / 16) * 16) * dst_stride;
            noc_async_read_one_packet_with_state(source[row], dst);
        }
        noc_async_read_barrier();
    }
};
"""
