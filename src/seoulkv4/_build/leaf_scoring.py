"""Spherical k-means assignment on Blackhole. The matrix engine feeds a local FP32 selector."""

from dataclasses import dataclass
from enum import IntEnum

from seoulkv4._spec import TilePlan
from . import leaf_routes
from .dm import cb_descriptors, worker_layout, job_access, packet_args
from seoulkv4._kernels.common.argument_abi import layout
from seoulkv4._kernels.common.cb_layout import cpp_defines


class CB(IntEnum):
    KEYS = 0
    CENTERS = 1
    SCORE = 2
    LABELS = 3
    ROUTES = 4


ARGS = layout(
    "keys",
    "centers",
    "output",
    "first",
    "last",
    "rows",
    "leaves",
    "track_changes",
    "routes",
    "key_row",
    "center_row",
    "route_page",
)
# Only fixed top-two uses the final four words in the job record.
SPILL = layout(*ARGS.fields, "tokens", "memberships", "offset", "leaf")
# A fixed schedule restores this value on ADVANCE. The first UPDATE
# changes it to 1 after every score writer has published its labels.
FRESH_HISTORY = 2
HEADER = (
    cpp_defines(CB)
    + SPILL.cpp_defines("LEAF")
    + f"#define LEAF_FRESH_HISTORY {FRESH_HISTORY}\n"
)
READER = r"""
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto ka = TensorAccessorArgs<0>();
    constexpr auto ca = TensorAccessorArgs<ka.next_compile_time_args_offset()>();
    constexpr uint32_t page = 2048, depth = SKV4_TILES;
    const auto keys = TensorAccessor(ka, LEAF_ARG(LEAF_KEYS), page);
    const auto centers = TensorAccessor(ca, LEAF_ARG(LEAF_CENTERS), page);
    const uint32_t key_start = LEAF_ARG(LEAF_KEY_ROW) / 32;
    const uint32_t center_start = LEAF_ARG(LEAF_CENTER_ROW) / 32;
    const uint32_t columns = (LEAF_ARG(LEAF_LEAVES) + 31) / 32;
    const uint32_t first = LEAF_ARG(LEAF_FIRST);
    for (uint32_t b = first; b < LEAF_ARG(LEAF_LAST); ++b) {
        cb_reserve_back(SKV4_CB_KEYS, depth);
        for (uint32_t k = 0; k < depth; ++k)
            noc_async_read(keys.get_noc_addr((key_start+b)*LEAF_STRIDE+k), get_write_ptr(SKV4_CB_KEYS)+k*page, page);
        noc_async_read_barrier();
        cb_push_back(SKV4_CB_KEYS, depth);
        // Bounded center sets remain in the input CB for subsequent keys.
        if (columns <= LEAF_CENTER_BLOCKS && b != first) continue;
        for (uint32_t c = 0; c < columns; ++c) {
            cb_reserve_back(SKV4_CB_CENTERS, depth);
            for (uint32_t k = 0; k < depth; ++k)
                noc_async_read(centers.get_noc_addr((center_start+c)*LEAF_STRIDE+k), get_write_ptr(SKV4_CB_CENTERS)+k*page, page);
            noc_async_read_barrier();
            cb_push_back(SKV4_CB_CENTERS, depth);
        }
    }
#ifdef EMIT_SCRATCH
    // After the last key read, publish the assigned rows while the
    // matrix engine finishes spill. A worker with no keys may own rows.
    constexpr auto sa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr auto da = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    constexpr uint32_t batch = 32, bytes = 2*SKV4_DIM;
    static_assert(batch*bytes <= EMIT_CAPACITY);
    // The previous top-one assignment has finished. Its private history
    // is dead until the next fresh assignment, which ignores those IDs.
    const uint32_t base = get_arg_val<uint32_t>(LEAF_PACKET_JOB) + EMIT_SCRATCH;
    const auto src = TensorAccessor(sa, LEAF_ARG(EMIT_CENT_BASE), bytes);
    const auto dst = TensorAccessor(da, LEAF_ARG(EMIT_CENTROIDS), bytes);
    const uint32_t row = LEAF_ARG(EMIT_CENTER_ROW), leaf = LEAF_ARG(EMIT_LEAF);
    const uint32_t last = LEAF_ARG(EMIT_CLAST);
    for (uint32_t c = LEAF_ARG(EMIT_CFIRST); c < last; c += batch) {
        const uint32_t size = last - c < batch ? last - c : batch;
        for (uint32_t i = 0; i < size; ++i)
            noc_async_read(src.get_noc_addr(row+c+i), base+bytes*i, bytes);
        noc_async_read_barrier();
        for (uint32_t i = 0; i < size; ++i)
            noc_async_write<bytes>(base+bytes*i, dst.get_noc_addr(leaf+c+i), bytes);
        noc_async_write_barrier();
    }
#endif
}
"""

COMPUTE = r"""
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/circular_buffer.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// SFPSWAP compares FP32 sign-magnitude bits directly. Its coupled index
// mode swaps equal values depending on their sign. Update IDs explicitly
// on changes of the winning word so ties keep the smaller centroid ID.
inline sfpi::vUInt maximum(sfpi::vUInt a, sfpi::vUInt b) {
    return sfpi::as<sfpi::vUInt>(
        sfpi::max(sfpi::as<sfpi::vFloat>(a), sfpi::as<sfpi::vFloat>(b)));
}

// Dst vectors contain the even or odd columns of four rows. Suppress
// the last incomplete face and any missing faces before comparing lanes.
inline __attribute__((always_inline)) void mask_tail(uint32_t live) {
    const sfpi::vUInt invalid = 0xff800000u;
    // Each column band shares a predicate across both row halves.
    // Keep Dst offsets constant even for a partially populated face.
    #pragma GCC unroll 4
    for (uint32_t band = 0; band < 4; ++band) {
        const uint32_t col = band * 16;
        if (live >= col + 16) continue;
        const uint32_t base = (band / 2) * 32 + (band % 2) * 8;
        #pragma GCC unroll 2
        for (uint32_t parity = 0; parity < 2; ++parity) {
            v_if ((sfpi::vConstTileId & 15) + int32_t(col + parity) >= int32_t(live)) {
                #pragma GCC unroll 4
                for (uint32_t v = 0; v < 8; v += 2) {
                    sfpi::dst_reg[base + v + parity].mode<sfpi::DataLayout::U32>() = invalid;
                    sfpi::dst_reg[base + 16 + v + parity].mode<sfpi::DataLayout::U32>() = invalid;
                }
            } v_endif;
        }
    }
}

// Broadcast a maximum score or a minimum unsigned centroid ID within
// the eight lanes of one row. SFPSWAP compares the raw sign-magnitude
// words, so positive, zero-extended 16-bit IDs keep their integer order.
template <bool score>
inline __attribute__((always_inline)) sfpi::vUInt reduce_lanes(sfpi::vUInt x, sfpi::vUInt y) {
    sfpi::vFloat a = sfpi::as<sfpi::vFloat>(x);
    sfpi::vFloat b = sfpi::as<sfpi::vFloat>(y);
    a = score ? sfpi::max(a, b) : sfpi::min(a, b);
    #pragma GCC unroll 3
    for (uint32_t step = 0; step < 3; ++step) {
        b = a;
        #pragma GCC unroll 4
        for (uint32_t j = 0; j < (1u << step); ++j)
            b = sfpi::subvec_shflror1(b);
        a = score ? sfpi::max(a, b) : sfpi::min(a, b);
    }
    return sfpi::as<sfpi::vUInt>(a);
}

// Tile 2 holds the best score and ID in each lane. First find the row
// maximum without moving IDs. Only lanes tied at that maximum participate
// in the second reduction. Tile 3 retains the spill-2 runners-up.
inline __attribute__((always_inline)) void merge_row(uint32_t i) {
    const sfpi::vUInt a = sfpi::dst_reg[64+i].mode<sfpi::DataLayout::U32>();
    const sfpi::vUInt b = sfpi::dst_reg[65+i].mode<sfpi::DataLayout::U32>();
    const sfpi::vUInt best = reduce_lanes<true>(a, b);
    sfpi::vUInt ai = sfpi::dst_reg[72+i].mode<sfpi::DataLayout::U32>();
    sfpi::vUInt bi = sfpi::dst_reg[73+i].mode<sfpi::DataLayout::U32>();
    v_if (best != a) { ai = 0xffffu; } v_endif;
    v_if (best != b) { bi = 0xffffu; } v_endif;
    sfpi::dst_reg[72+i].mode<sfpi::DataLayout::U32>() = reduce_lanes<false>(ai, bi);
}

inline __attribute__((always_inline)) void finish_row(uint32_t i, uint32_t first) {
    // Restore absolute IDs before the unsigned minimum reduction.
    sfpi::vUInt lane = (sfpi::as<sfpi::vUInt>(sfpi::vConstTileId) & 15u) + sfpi::vUInt(first);
    #pragma GCC unroll 2
    for (uint32_t p = 0; p < 2; ++p) {
        sfpi::vUInt ai = sfpi::dst_reg[72+i+p].mode<sfpi::DataLayout::U32>();
        ai = ai + lane + p;
        sfpi::dst_reg[72+i+p].mode<sfpi::DataLayout::U32>() = ai;
#if !LEAF_TOP_ONE
        // The parity merge overwrites even lanes. Save them in the now
        // idle first matrix tile before broadcasting the global winner.
        sfpi::vUInt a = sfpi::dst_reg[64+i+p].mode<sfpi::DataLayout::U32>();
        sfpi::dst_reg[i+p].mode<sfpi::DataLayout::U32>() = a;
        sfpi::dst_reg[8+i+p].mode<sfpi::DataLayout::U32>() = ai;
#endif
    }
    merge_row(i);
#if !LEAF_TOP_ONE
    // Only the lane owning the winner may promote its runner-up. The
    // next horizontal maximum then includes every possible second ID.
    #pragma GCC unroll 2
    for (uint32_t p = 0; p < 2; ++p) {
        sfpi::vUInt a = sfpi::dst_reg[i+p].mode<sfpi::DataLayout::U32>();
        sfpi::vUInt ai = sfpi::dst_reg[8+i+p].mode<sfpi::DataLayout::U32>();
        sfpi::vUInt winner = sfpi::dst_reg[72+i].mode<sfpi::DataLayout::U32>();
        sfpi::vUInt second = sfpi::dst_reg[104+i+p].mode<sfpi::DataLayout::U32>();
        v_if (ai == winner) {
            a = sfpi::dst_reg[96+i+p].mode<sfpi::DataLayout::U32>();
            ai = second + lane + p;
        } v_endif;
        sfpi::dst_reg[64+i+p].mode<sfpi::DataLayout::U32>() = a;
        sfpi::dst_reg[32+i+p].mode<sfpi::DataLayout::U32>() = ai;
    }
#endif
    sfpi::vUInt id = sfpi::dst_reg[72+i].mode<sfpi::DataLayout::U32>();
    // The FP32 packer preserves finite mantissas, including ID zero.
    sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>() = 0x3f800000u | id;
#if !LEAF_TOP_ONE
    #pragma GCC unroll 2
    for (uint32_t p = 0; p < 2; ++p) {
        sfpi::vUInt ai = sfpi::dst_reg[32+i+p].mode<sfpi::DataLayout::U32>();
        sfpi::dst_reg[72+i+p].mode<sfpi::DataLayout::U32>() = ai;
    }
    merge_row(i);
    sfpi::vUInt runner = sfpi::dst_reg[72+i].mode<sfpi::DataLayout::U32>();
    sfpi::dst_reg[i+1].mode<sfpi::DataLayout::U32>() = 0x3f800000u | runner;
#endif
}

// Initialize from the first face instead of comparing that face with
// a separate tile of negative infinities. A lane with no live candidate
// still sees the mask, and increasing IDs break ties as before.
template <bool initial>
inline void accumulate_pair() {
    #pragma GCC unroll 2
    for (uint32_t half = 0; half < 2; ++half) {
        #pragma GCC unroll 8
        for (uint32_t v = 0; v < 8; ++v) {
            const uint32_t i = half * 16 + v;
            sfpi::vUInt a, ai;
#if !LEAF_TOP_ONE
            sfpi::vUInt b, bi;
#endif
            if constexpr (initial) {
                a = sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>();
                ai = 0u;
#if !LEAF_TOP_ONE
                b = 0xff800000u;
                bi = 0u;
#endif
            } else {
                // IDs are relative to the current pair, modulo 2^32.
                a = sfpi::dst_reg[64+i].mode<sfpi::DataLayout::U32>();
                ai = sfpi::dst_reg[72+i].mode<sfpi::DataLayout::U32>();
                ai = ai - 64u;
#if !LEAF_TOP_ONE
                b = sfpi::dst_reg[96+i].mode<sfpi::DataLayout::U32>();
                bi = sfpi::dst_reg[104+i].mode<sfpi::DataLayout::U32>();
                bi = bi - 64u;
#endif
            }
            #pragma GCC unroll 4
            for (uint32_t j = initial ? 1 : 0; j < 4; ++j) {
                const uint32_t addr = i + 32*(j/2) + 8*(j%2);
                sfpi::vUInt x = sfpi::dst_reg[addr].mode<sfpi::DataLayout::U32>();
                const sfpi::vUInt best = maximum(x, a);
#if !LEAF_TOP_ONE
                const sfpi::vUInt runner = maximum(x, b);
#endif
                v_if (best != a) {
#if !LEAF_TOP_ONE
                    b = a;
                    bi = ai;
#endif
                    ai = 16u*j;
#if !LEAF_TOP_ONE
                } v_elseif (runner != b) {
                    b = runner;
                    bi = 16u*j;
#endif
                } v_endif;
                a = best;
            }
            sfpi::dst_reg[64+i].mode<sfpi::DataLayout::U32>() = a;
            sfpi::dst_reg[72+i].mode<sfpi::DataLayout::U32>() = ai;
#if !LEAF_TOP_ONE
            sfpi::dst_reg[96+i].mode<sfpi::DataLayout::U32>() = b;
            sfpi::dst_reg[104+i].mode<sfpi::DataLayout::U32>() = bi;
#endif
        }
    }
}

inline void accumulate_winners(uint32_t first, uint32_t remaining) {
    if (remaining < 64) mask_tail(remaining);
    if (first == 0) accumulate_pair<true>();
    else accumulate_pair<false>();
    if (remaining <= 64) {
        #pragma GCC unroll 2
        for (uint32_t half = 0; half < 2; ++half) {
            #pragma GCC unroll 4
            for (uint32_t v = 0; v < 8; v += 2)
                finish_row(half*16 + v, first);
        }
    }
}
}
#endif
void kernel_main() {
    constexpr uint32_t keys = SKV4_CB_KEYS, centers = SKV4_CB_CENTERS, score = SKV4_CB_SCORE;
    compute_kernel_hw_startup<SrcOrder::Reverse>(keys, centers, score);
    matmul_init(keys, centers, 1);
    const uint32_t leaves = LEAF_ARG(LEAF_LEAVES);
    const uint32_t columns = (leaves + 31) / 32;
    const uint32_t first = LEAF_ARG(LEAF_FIRST), last = LEAF_ARG(LEAF_LAST);
    const bool retain = columns <= LEAF_CENTER_BLOCKS;
    MATH(SFPU_UNARY_INIT(unused));
    for (uint32_t b = first; b < last; ++b) {
        cb_wait_front(keys, SKV4_TILES);
        cb_reserve_back(score, 1);
        tile_regs_acquire();
        for (uint32_t c = 0; c < columns;) {
            const uint32_t remaining = leaves - c * 32;
            constexpr uint32_t group = 64;
            const uint32_t ntiles = remaining >= group ? group/32 : (remaining+31)/32;
            for (uint32_t t = 0; t < ntiles; ++t) {
                const uint32_t offset = retain ? (c+t)*SKV4_TILES : 0;
                if (!retain || b == first) cb_wait_front(centers, offset + SKV4_TILES);
                for (uint32_t k = 0; k < SKV4_TILES; ++k)
                    matmul_tiles(keys, centers, k, offset+k, t);
                if (!retain) cb_pop_front(centers, SKV4_TILES);
            }
            MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,
                accumulate_winners,0,VectorMode::None,c*32,remaining));
            // Both inputs remain BF16 tiles. SFPU touches Dst only.
            // Complete its writes before the next pair reuses Dst0/1.
            MATH(TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU));
            // Dst2 and Dst3 hold the running winners. Zero the eight
            // matrix faces only when another pair reuses Dst0 and Dst1.
            // PACK releases the last pair with the rest of the section.
#ifdef TRISC_MATH
            if (remaining > group) {
                TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 0);
                TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 1);
                TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 2);
                TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 3);
                TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 4);
                TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 5);
                TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 6);
                TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 7);
            }
#endif
            c += ntiles;
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, score);
        tile_regs_release();
        cb_push_back(score, 1);
        cb_pop_front(keys, SKV4_TILES);
    }
    if (retain && first < last) cb_pop_front(centers, columns * SKV4_TILES);
}
"""

WRITER = (
    '#include "api/dataflow/dataflow_api.h"\n'
    + leaf_routes.HEADER
    + r"""
void kernel_main() {
    constexpr uint32_t rows = 32, page = 64;
    constexpr auto oa = TensorAccessorArgs<0>();
#if LEAF_LOCAL_HISTORY
    auto prior = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(
        get_arg_val<uint32_t>(LEAF_PACKET_JOB) + LEAF_LOCAL_HISTORY);
#else
    const auto output = TensorAccessor(oa, LEAF_ARG(LEAF_OUTPUT), page);
    [[maybe_unused]] const uint32_t key_row = LEAF_ARG(LEAF_KEY_ROW);
#endif
    const uint32_t n = LEAF_ARG(LEAF_ROWS);
#if !COARSE_PACKED_IDS
    const uint32_t route_page = LEAF_ARG(LEAF_ROUTE_PAGE);
    const uint32_t live = LEAF_ARG(LEAF_LEAVES);
    const uint32_t route_base = LEAF_ARG(LEAF_ROUTES);
    const auto routes = TensorAccessor(oa, route_base, page);
    const uint32_t groups = (live + 31) / 32;
#endif
    const uint32_t history = LEAF_ARG(LEAF_TRACK_CHANGES);
#if !COARSE_PACKED_IDS
    const uint32_t addr = get_write_ptr(SKV4_CB_ROUTES);
    auto slots = reinterpret_cast<volatile tt_l1_ptr LeafRoute*>(addr);
#endif
#if !LEAF_LOCAL_HISTORY
    const uint32_t base = get_write_ptr(SKV4_CB_LABELS);
    auto labels = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    const bool track = history != 0;
#endif
#if !COARSE_PACKED_IDS
    uint32_t moved = 0;
#endif
#if !LEAF_LOCAL_HISTORY
    // Use a separate scratch page for old IDs. Zero padding once per worker.
    constexpr uint32_t words = COARSE_PACKED_IDS ? page / sizeof(uint32_t) : rows*16;
    for (uint32_t w = 0; w < words; ++w) labels[w] = 0;
#endif
    const uint32_t first = LEAF_ARG(LEAF_FIRST);
    for (uint32_t b = first; b < LEAF_ARG(LEAF_LAST); ++b) {
        const uint32_t count = n - b*rows < rows ? n - b*rows : rows;
#if LEAF_LOCAL_HISTORY
        auto ids = prior + (b-first)*rows;
        clear_routes(slots, groups, true);
#else
        if (track && history != LEAF_FRESH_HISTORY) {
            for (uint32_t r = 0; r < count; ++r)
                noc_async_read(output.get_noc_addr(key_row+b*rows+r), base+(rows+r)*page, page);
            noc_async_read_barrier();
        }
#endif
        cb_wait_front(SKV4_CB_SCORE, 1);
        auto tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_SCORE));
#if COARSE_PACKED_IDS
        // Internal Lloyd assignments only. One page covers all 32 input rows.
        auto ids = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base);
        for (uint32_t r = 0; r < count; ++r)
            ids[r] = tile[(r/16)*512 + (r%16)*16] & 0xffu;
        cb_pop_front(SKV4_CB_SCORE, 1);
        noc_async_write(base, output.get_noc_addr(b), page);
#else
        for (uint32_t r = 0; r < count; ++r) {
            const uint32_t row = (r/16)*512 + (r%16)*16;
            const uint32_t next = tile[row] & 0xffffu;
#if LEAF_LOCAL_HISTORY
            // Fixed top-one jobs always track changes and publish routes.
            const uint32_t old = history == LEAF_FRESH_HISTORY ? 0xffffffffu : ids[r];
            ids[r] = next;
            moved |= old ^ next;
            route_one(slots, groups, r, next, old, true);
#else
            labels[r*16] = next;
#if !LEAF_TOP_ONE
            labels[r*16+1] = live > 1 ? tile[row+1] & 0xffffu : 0;
#endif
            if (track) {
                const uint32_t old = history == LEAF_FRESH_HISTORY
                    ? 0xffffffffu : labels[(rows+r)*16];
                labels[r*16+2] = old;
                moved |= next ^ old;
            }
#endif
        }
        cb_pop_front(SKV4_CB_SCORE, 1);
        if (route_base) {
#if !LEAF_LOCAL_HISTORY
            route_rows(addr, groups, count, track, labels);
#endif
            slots[0].moved = moved;
            for (uint32_t g = 0; g < groups; ++g)
                noc_async_write(addr+g*page, routes.get_noc_addr(route_page+b*groups+g), page);
        }
#if !LEAF_LOCAL_HISTORY
        for (uint32_t r = 0; r < count; ++r)
            noc_async_write(base+r*page, output.get_noc_addr(key_row+b*rows+r), page);
#endif
#endif
        noc_async_write_barrier();
    }
}
"""
)


# The stable partition is a permutation. Each live token has a unique
# output slot, so the final score writer can scatter the two IDs itself.
SPILL_WRITER = r"""
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto oa = TensorAccessorArgs<0>();
    constexpr uint32_t rows = 32, page = 64;
    const auto tokens = TensorAccessor(oa, LEAF_ARG(LEAF_TOKENS), page);
    const auto memberships = TensorAccessor(oa, LEAF_ARG(LEAF_MEMBERSHIPS), page);
    const uint32_t offset = LEAF_ARG(LEAF_OFFSET), leaf = LEAF_ARG(LEAF_LEAF);
    const uint32_t n = LEAF_ARG(LEAF_ROWS), live = LEAF_ARG(LEAF_LEAVES);
    const uint32_t base = get_write_ptr(SKV4_CB_LABELS), ids = base + rows*page;
    auto labels = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    const auto token = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids);
    constexpr uint32_t records = LEAF_PACKED_SPILL ? 8 : 1;
    constexpr uint32_t bytes = page/records;
    if constexpr (records == 1)
        for (uint32_t i = 0; i < rows*16; ++i) labels[i] = 0;
    for (uint32_t b = LEAF_ARG(LEAF_FIRST); b < LEAF_ARG(LEAF_LAST); ++b) {
        const uint32_t count = n - b*rows < rows ? n - b*rows : rows;
        for (uint32_t r = 0; r < count; ++r)
            noc_async_read(tokens.get_noc_addr(offset+b*rows+r), ids+r*page, page);
        cb_wait_front(SKV4_CB_SCORE, 1);
        noc_async_read_barrier();
        const auto tile = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_SCORE));
        for (uint32_t r = 0; r < count; ++r) {
            const uint32_t row = (r/16)*512 + (r%16)*16;
            const uint32_t dst = token[16*r] - LEAF_SINK;
            // Keep the source and destination offsets equal modulo 64.
            // Other score workers can own adjacent tokens of this page.
            const uint32_t offset = (dst%records)*bytes;
            const uint32_t pos = 16*r + offset/4;
            labels[pos] = leaf + (tile[row] & 0xffffu);
            labels[pos+1] = leaf + (live > 1 ? tile[row+1] & 0xffffu : 0);
            noc_async_write<bytes>(base+r*page+offset, memberships.get_noc_addr(dst/records)+offset, bytes);
        }
        cb_pop_front(SKV4_CB_SCORE, 1);
        noc_async_write_barrier();
    }
}
"""


@dataclass(frozen=True)
class ScoreGroup:
    key_tiles: object
    center_tiles: object
    labels: object
    size: int
    leaves: int
    track_changes: bool = False
    routes: object = None
    key_row: int = 0
    center_row: int = 0
    route_page: int = 0
    head_dim: int = 256


def score_program(
    tt, device, groups, ranges, *, top_one=False, packet=None, packed_ids=False,
    sink=None, publish=(), packed_spill=False,
):
    if packed_ids and (
        not top_one
        or packet is not None
        or len(groups) != 1
        or groups[0].leaves > 128
        or groups[0].key_row
        or groups[0].track_changes
        or groups[0].routes is not None
    ):
        raise ValueError("Packed IDs require one untracked Coarse group with <=128 centers")
    grid = device.compute_with_storage_grid_size()
    ranges = list(ranges)
    layout_key = (tt, grid.x, grid.y, 0, len(ranges))
    points, cores = worker_layout(*layout_key)
    if packet is not None:
        args = packet_args(tt, points, packet.address())
    else:
        args = tt.RuntimeArgs()
        # Adjacent workers share a bucket. Bind its addresses once, then copy
        # the two changing bounds into each worker's own runtime argument vector.
        first_word, last_word = ARGS.offset("first"), ARGS.offset("last")
        rows = [
            ARGS.pack(
                keys=b.key_tiles.buffer_address(),
                centers=b.center_tiles.buffer_address(),
                output=b.labels.buffer_address(),
                first=0,
                last=0,
                rows=b.size,
                key_row=b.key_row,
                center_row=b.center_row,
                route_page=b.route_page,
                leaves=b.leaves,
                track_changes=int(b.track_changes),
                routes=b.routes.buffer_address() if b.routes is not None else 0,
            )
            for b in groups
        ]
        for coord, (i, first, last) in zip(points, ranges, strict=True):
            row = rows[i]
            row[first_word], row[last_word] = first, last
            args.append(coord, row)

    first = groups[0]
    plan = TilePlan(first.head_dim)
    stride = int(first.key_tiles.shape[-1]) // 32
    if any(
        g.head_dim != plan.dim or int(t.shape[-1]) != stride * 32
        for g in groups for t in (g.key_tiles, g.center_tiles)
    ) or stride < plan.tiles:
        raise ValueError("inconsistent Lloyd operand widths")

    # Limit the arena to 512 KiB at D256. Stream larger live codebooks.
    center_blocks = 32
    if packet is None:
        center_blocks = min(center_blocks, max((g.leaves + 31) // 32 for g in groups))

    def kernel(source, config, tensors):
        compile_args = []
        for tensor in tensors:
            compile_args.extend(tt.TensorAccessorArgs(tensor).get_compile_time_args())
        return tt.KernelDescriptor(
            kernel_source=(
                plan.defines()
                + f"#define LEAF_STRIDE {stride}\n"
                + f"#define LEAF_CENTER_BLOCKS {center_blocks}\n"
                + f"#define LEAF_TOP_ONE {int(top_one)}\n"
                f"#define COARSE_PACKED_IDS {int(packed_ids)}\n"
                + job_access(packet is not None)
                + HEADER
                + source
            ),
            source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores,
            compile_time_args=compile_args,
            runtime_args=args,
            config=config,
        )

    if (sink is not None) != (packet is not None and not top_one):
        raise ValueError("Only fixed Leaf spill requires the sink offset")
    if len(publish) != (2 if sink is not None else 0):
        raise ValueError("Fixed Leaf spill needs both center tables")
    reader = packet.emit_header + READER if publish else READER
    history_offset = packet.history_offset if packet else 0
    # The fixed top-one writer keeps its IDs locally. Its only external
    # writes use the route table, whose memory type may differ from labels.
    writer_table = first.routes if history_offset else first.labels
    writer = (
        f"#define LEAF_SINK {int(sink)}u\n"
        f"#define LEAF_PACKED_SPILL {int(packed_spill)}\n" + SPILL_WRITER
        if sink is not None
        else f"#define LEAF_LOCAL_HISTORY {history_offset}\n" + WRITER
    )
    kernels = [
        kernel(
            reader, tt.ReaderConfigDescriptor(), (first.key_tiles, first.center_tiles, *publish)
        ),
        kernel(
            COMPUTE,
            tt.ComputeConfigDescriptor(
                math_fidelity=tt.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
            ),
            (),
        ),
        kernel(writer, tt.WriterConfigDescriptor(), (writer_table,)),
    ]
    max_groups = max(
        ((g.leaves + 31) // 32 for g in groups if g.routes is not None), default=1
    )
    if packet is not None:
        max_groups = packet.route_capacity if top_one else 1
    cbs = cb_descriptors(
        *layout_key,
        (
            (CB.KEYS, tt.bfloat16, 2048, plan.tiles),
            (CB.CENTERS, tt.bfloat16, 2048, center_blocks * plan.tiles),
            (CB.SCORE, tt.float32, 4096, 4),
            *(() if history_offset else ((CB.LABELS, tt.uint32, 2048, 2),)),
            (CB.ROUTES, tt.uint32, 64, max_groups),
        ),
    )
    inputs = [first.key_tiles, first.center_tiles, writer_table, *publish]
    program = tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    return inputs, program


def score(tt, device, groups, ranges, *, top_one=False, defer_sync=False):
    inputs, program = score_program(tt, device, groups, ranges, top_one=top_one)
    tt.generic_op(inputs, program)
    if not defer_sync:
        tt.synchronize_device(device)
    return inputs, program
