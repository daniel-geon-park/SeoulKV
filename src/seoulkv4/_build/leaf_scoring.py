"""Spherical k-means assignment on Blackhole. The matrix engine feeds a local FP32 selector."""

from dataclasses import dataclass
from enum import IntEnum

from seoulkv4._kernels.common.argument_abi import layout
from seoulkv4._kernels.common.cb_layout import cpp_defines
from seoulkv4._kernels.common.core_ranges import core_ranges


class CB(IntEnum):
    KEYS = 0
    CENTERS = 1
    SCORE = 2
    LABELS = 3


ARGS = layout(
    "keys", "centers", "output", "first", "last", "rows", "leaves", "track_changes"
)
HEADER = cpp_defines(CB) + ARGS.cpp_defines("LEAF")
READER = r"""
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto ka = TensorAccessorArgs<0>();
    constexpr auto ca = TensorAccessorArgs<ka.next_compile_time_args_offset()>();
    constexpr uint32_t page = 2048, depth = 8;
    const auto keys = TensorAccessor(ka, get_arg_val<uint32_t>(LEAF_KEYS), page);
    const auto centers = TensorAccessor(ca, get_arg_val<uint32_t>(LEAF_CENTERS), page);
    const uint32_t columns = (get_arg_val<uint32_t>(LEAF_LEAVES) + 31) / 32;
    for (uint32_t b = get_arg_val<uint32_t>(LEAF_FIRST); b < get_arg_val<uint32_t>(LEAF_LAST); ++b) {
        cb_reserve_back(SKV4_CB_KEYS, depth);
        for (uint32_t k = 0; k < depth; ++k)
            noc_async_read(get_noc_addr(b*depth+k, keys), get_write_ptr(SKV4_CB_KEYS)+k*page, page);
        noc_async_read_barrier();
        cb_push_back(SKV4_CB_KEYS, depth);
        for (uint32_t c = 0; c < columns; ++c) {
            cb_reserve_back(SKV4_CB_CENTERS, depth);
            for (uint32_t k = 0; k < depth; ++k)
                noc_async_read(get_noc_addr(c*depth+k, centers), get_write_ptr(SKV4_CB_CENTERS)+k*page, page);
            noc_async_read_barrier();
            cb_push_back(SKV4_CB_CENTERS, depth);
        }
    }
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
inline sfpi::vUInt ordered_score(sfpi::vUInt bits) {
    sfpi::vUInt mask = 0x80000000u;
    v_if (sfpi::as<sfpi::vInt>(bits) < 0) { mask = 0xffffffffu; } v_endif;
    return bits ^ mask;
}

inline sfpi::vUInt score_bits(sfpi::vUInt ordered) {
    sfpi::vUInt mask = 0xffffffffu;
    v_if (sfpi::as<sfpi::vInt>(ordered) < 0) { mask = 0x80000000u; } v_endif;
    return ordered ^ mask;
}

// SFPI integer comparisons use signed differences. Compare bounded halves
// separately so opposite-sign FP32 scores cannot overflow that difference.
inline sfpi::vBool higher(sfpi::vUInt lhs, sfpi::vUInt rhs) {
    sfpi::vUInt hi = sfpi::shft(lhs, -16), rh = sfpi::shft(rhs, -16);
    return (hi > rh) || ((hi == rh) && ((lhs & 0xffffu) > (rhs & 0xffffu)));
}

// Dst vectors contain the even or odd columns of four rows. Suppress
// the last incomplete face and any missing faces before comparing lanes.
inline void mask_tail(uint32_t live) {
    const sfpi::vUInt invalid = 0xff800000u;
    for (uint32_t band = live / 16; band < (live > 64 ? 8u : 4u); ++band) {
        const uint32_t col = band * 16;
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t base = (band / 2) * 32 + (band % 2) * 8 + half * 16;
            if (col >= live) {
                #pragma GCC unroll 8
                for (uint32_t v = 0; v < 8; ++v)
                    sfpi::dst_reg[base + v].mode<sfpi::DataLayout::U32>() = invalid;
            } else {
                #pragma GCC unroll 2
                for (uint32_t parity = 0; parity < 2; ++parity) {
                    v_if ((sfpi::vConstTileId & 15) + int32_t(col + parity) >= int32_t(live)) {
                        #pragma GCC unroll 4
                        for (uint32_t v = 0; v < 8; v += 2)
                            sfpi::dst_reg[base + v + parity].mode<sfpi::DataLayout::U32>() = invalid;
                    } v_endif;
                }
            }
        }
    }
}

#if LEAF_TOP_ONE
// A subvector holds the eight even (or odd) columns of one key.
// Compare both the score and the original ID as rotations change tie order.
template <uint32_t distance>
inline __attribute__((always_inline)) void reduce_row(uint32_t i) {
    sfpi::vUInt a = sfpi::dst_reg[64+i].mode<sfpi::DataLayout::U32>();
    sfpi::vUInt ai = sfpi::dst_reg[72+i].mode<sfpi::DataLayout::U32>();
    sfpi::vUInt b = sfpi::dst_reg[64+i+(distance == 0)].mode<sfpi::DataLayout::U32>();
    sfpi::vUInt bi = sfpi::dst_reg[72+i+(distance == 0)].mode<sfpi::DataLayout::U32>();
    #pragma GCC unroll 4
    for (uint32_t j = 0; j < distance; ++j) {
        b = sfpi::subvec_shflror1(b);
        bi = sfpi::subvec_shflror1(bi);
    }
    v_if (higher(b, a)) {
        ai = bi;
        a = b;
    } v_elseif ((a == b) && (bi < ai)) {
        ai = bi;
    } v_endif;
    sfpi::dst_reg[64+i].mode<sfpi::DataLayout::U32>() = a;
    sfpi::dst_reg[72+i].mode<sfpi::DataLayout::U32>() = ai;
}

// Keep tile 2 live across all centroid pairs. Tiles 0 and 1 are the
// next pair of FP32 accumulators, so clear them before reusing Dst.
inline void accumulate_winners(uint32_t first, uint32_t last) {
    if (first == 0) {
        #pragma GCC unroll 32
        for (uint32_t v = 0; v < 32; ++v)
            sfpi::dst_reg[64+v] = 0.f;
    }
        #pragma GCC unroll 2
    for (uint32_t half = 0; half < 2; ++half) {
        #pragma GCC unroll 8
        for (uint32_t v = 0; v < 8; ++v) {
            const uint32_t i = half * 16 + v;
            sfpi::vUInt a = sfpi::dst_reg[64+i].mode<sfpi::DataLayout::U32>();
            sfpi::vUInt ai = sfpi::dst_reg[72+i].mode<sfpi::DataLayout::U32>();
            // IDs within a lane arrive in ascending order.
            #pragma GCC unroll 4
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t addr = i + 32*(j/2) + 8*(j%2);
                sfpi::vUInt x = ordered_score(sfpi::dst_reg[addr].mode<sfpi::DataLayout::U32>());
                v_if (higher(x, a)) {
                    a = x;
                    ai = sfpi::vUInt(first) + 16*j;
                } v_endif;
                sfpi::dst_reg[addr] = 0.f;
            }
            sfpi::dst_reg[64+i].mode<sfpi::DataLayout::U32>() = a;
            sfpi::dst_reg[72+i].mode<sfpi::DataLayout::U32>() = ai;
        }
    }
    if (last) {
        #pragma GCC unroll 2
        for (uint32_t half = 0; half < 2; ++half) {
            #pragma GCC unroll 4
            for (uint32_t v = 0; v < 8; v += 2) {
                const uint32_t i = half*16 + v;
                sfpi::vUInt lane = sfpi::as<sfpi::vUInt>(sfpi::vConstTileId) & 15u;
                sfpi::vUInt ai = sfpi::dst_reg[72+i].mode<sfpi::DataLayout::U32>();
                sfpi::vUInt bi = sfpi::dst_reg[73+i].mode<sfpi::DataLayout::U32>();
                sfpi::dst_reg[72+i].mode<sfpi::DataLayout::U32>() = ai + lane;
                sfpi::dst_reg[73+i].mode<sfpi::DataLayout::U32>() = bi + lane + 1u;
                reduce_row<0>(i);
                reduce_row<1>(i);
                reduce_row<2>(i);
                reduce_row<4>(i);
                sfpi::vUInt id = sfpi::dst_reg[72+i].mode<sfpi::DataLayout::U32>();
                sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>() = 0x3f800000u | id;
            }
        }
    }
}
#else
inline void best_group(uint32_t columns) {
    // A lane competes over offsets 0, 16, ... 48 (or 112 for four tiles).
    // Visit IDs in order, retaining the writer's FP32 ordering including signed zero.
    for (uint32_t face = 0; face < 2; ++face) {
        #pragma GCC unroll 8
        for (uint32_t v = 0; v < 8; ++v) {
            const uint32_t i = 16 * face + v;
            sfpi::vUInt a = ordered_score(sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>());
            sfpi::vUInt b = ordered_score(sfpi::dst_reg[i+8].mode<sfpi::DataLayout::U32>());
            sfpi::vUInt ai = 0, bi = 16;
            v_if (higher(b, a)) {
                sfpi::vUInt tmp = a;
                a = b; b = tmp; ai = 16; bi = 0;
            } v_endif;
            #pragma GCC unroll 2
            for (uint32_t j = 0; j < 2; ++j) {
                sfpi::vUInt x = ordered_score(sfpi::dst_reg[32+i+8*j].mode<sfpi::DataLayout::U32>());
                v_if (higher(x, a)) {
                    b = a; bi = ai; a = x; ai = 32 + 16*j;
                } v_elseif (higher(x, b)) {
                    b = x; bi = 32 + 16*j;
                } v_endif;
            }
            sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>() = score_bits(a);
            sfpi::dst_reg[i+8].mode<sfpi::DataLayout::U32>() = score_bits(b);
            // Embed IDs in finite FP32 mantissas to carry them through the score packer.
            sfpi::dst_reg[32+i].mode<sfpi::DataLayout::U32>() = 0x3f800000u | ai;
            sfpi::dst_reg[32+i+8].mode<sfpi::DataLayout::U32>() = 0x3f800000u | bi;
        }
    }
}
#endif
}
#endif
void kernel_main() {
    constexpr uint32_t keys = SKV4_CB_KEYS, centers = SKV4_CB_CENTERS, score = SKV4_CB_SCORE;
    compute_kernel_hw_startup<SrcOrder::Reverse>(keys, centers, score);
    matmul_init(keys, centers, 1);
    const uint32_t leaves = get_arg_val<uint32_t>(LEAF_LEAVES);
    const uint32_t columns = (leaves + 31) / 32;
    MATH(SFPU_UNARY_INIT(unused));
    for (uint32_t b = get_arg_val<uint32_t>(LEAF_FIRST); b < get_arg_val<uint32_t>(LEAF_LAST); ++b) {
        cb_wait_front(keys, 8);
#if LEAF_TOP_ONE
        cb_reserve_back(score, 1);
        tile_regs_acquire();
#endif
        for (uint32_t c = 0; c < columns;) {
            const uint32_t remaining = leaves - c * 32;
            constexpr uint32_t group = 64;
            const uint32_t ntiles = remaining >= group ? group/32 : (remaining+31)/32;
            // Each group publishes one page for top-1 or two for top-2,
            // even at the tail, so records never straddle a CB wrap.
#if !LEAF_TOP_ONE
            cb_reserve_back(score, LEAF_SCORE_PAGES);
            tile_regs_acquire();
#endif
            for (uint32_t t = 0; t < ntiles; ++t) {
                cb_wait_front(centers, 8);
                for (uint32_t k = 0; k < 8; ++k) matmul_tiles(keys, centers, k, k, t);
                cb_pop_front(centers, 8);
            }
#if LEAF_TOP_ONE
            if (remaining < group) {
                MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,mask_tail,0,VectorMode::None,remaining));
            }
            MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,
                accumulate_winners,0,VectorMode::None,c*32,remaining <= group));
            reconfig_data_format<SrcOrder::Reverse>(keys, centers);
#else
            if (remaining > 32) {
                if (remaining < group) {
                    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,mask_tail,0,VectorMode::None,remaining));
                }
                MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,best_group,0,VectorMode::None,group));
                reconfig_data_format<SrcOrder::Reverse>(keys, centers);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < (LEAF_TOP_ONE ? 1u : ntiles); ++t) pack_tile(t, score);
            tile_regs_release();
            cb_push_back(score, LEAF_SCORE_PAGES);
#endif
            c += ntiles;
        }
#if LEAF_TOP_ONE
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, score);
        tile_regs_release();
        cb_push_back(score, 1);
#endif
        cb_pop_front(keys, 8);
    }
}
"""

WRITER = r"""
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t rows = 32, page = 64;
    constexpr auto oa = TensorAccessorArgs<0>();
    const auto output = TensorAccessor(oa, get_arg_val<uint32_t>(LEAF_OUTPUT), page);
    const uint32_t n = get_arg_val<uint32_t>(LEAF_ROWS);
    const uint32_t live = get_arg_val<uint32_t>(LEAF_LEAVES);
    const uint32_t base = get_write_ptr(SKV4_CB_LABELS);
    auto labels = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    const bool track = get_arg_val<uint32_t>(LEAF_TRACK_CHANGES);
    // Use a separate scratch page for old IDs. Zero padding once per worker.
    for (uint32_t w = 0; w < rows*16; ++w) labels[w] = 0;
    for (uint32_t b = get_arg_val<uint32_t>(LEAF_FIRST); b < get_arg_val<uint32_t>(LEAF_LAST); ++b) {
        const uint32_t count = n - b*rows < rows ? n - b*rows : rows;
        if (track) {
            for (uint32_t r = 0; r < count; ++r)
                noc_async_read(get_noc_addr(b*rows+r, output), base+(rows+r)*page, page);
            noc_async_read_barrier();
        }
#if LEAF_TOP_ONE
        cb_wait_front(SKV4_CB_SCORE, 1);
        auto tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_SCORE));
        for (uint32_t r = 0; r < count; ++r) {
            labels[r*16] = tile[(r/16)*512+(r%16)*16] & 0xffffu;
            if (track) labels[r*16+2] = labels[(rows+r)*16];
        }
        cb_pop_front(SKV4_CB_SCORE, 1);
#else
        uint32_t best[rows] = {}, second[rows] = {};
        for (uint32_t r = 0; r < count; ++r) labels[16*r] = labels[16*r+1] = 0;
        for (uint32_t first = 0; first < live;) {
            constexpr uint32_t lanes = LEAF_TOP_ONE ? 16 : 32;
            const bool reduced = live - first > lanes;
            cb_wait_front(SKV4_CB_SCORE, LEAF_SCORE_PAGES);
            auto tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_SCORE));
            const uint32_t cols = reduced ? lanes : live - first;
            for (uint32_t r = 0; r < count; ++r) {
                uint32_t a = best[r], s = second[r], ai = labels[r*16], si = labels[r*16+1];
                const uint32_t row = (r/16)*512 + (r%16)*16;
                for (uint32_t c = 0; c < cols; ++c) {
                    const uint32_t offset = row + (c/16)*256 + c%16;
                    const uint32_t bits = tile[offset];
                    const uint32_t value = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
#if LEAF_TOP_ONE
                    if (value < a) continue;
                    const uint32_t id = reduced ? first + c + (tile[offset+256] & 127u) : first + c;
                    if (value > a || id < ai) { a = value; ai = id; }
#else
                    if (value < s) continue;
                    const uint32_t id = reduced
                        ? first + c%16 + (tile[1024 + offset] & 63u) : first + c;
                    if (value > a || (value == a && id < ai)) { s=a; si=ai; a=value; ai=id; }
                    else if (value > s || (value == s && id < si)) { s=value; si=id; }
#endif
                }
                best[r]=a; second[r]=s; labels[r*16]=ai; labels[r*16+1]=si;
            }
            cb_pop_front(SKV4_CB_SCORE, LEAF_SCORE_PAGES);
            first += LEAF_TOP_ONE ? 128 : 64;
        }
#endif
        for (uint32_t r = 0; r < count; ++r)
            noc_async_write(base+r*page, get_noc_addr(b*rows+r, output), page);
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


def score_program(tt, device, groups, ranges, *, top_one=False):
    grid = device.compute_with_storage_grid_size()
    args = tt.RuntimeArgs()
    points = []
    for worker, (i, first, last) in enumerate(ranges):
        x, y = worker % grid.x, worker // grid.x
        points.append((x, y))
        b = groups[i]
        args[x][y] = ARGS.pack(
            keys=b.key_tiles.buffer_address(),
            centers=b.center_tiles.buffer_address(),
            output=b.labels.buffer_address(),
            first=first,
            last=last,
            rows=b.size,
            leaves=b.leaves,
            track_changes=int(b.track_changes),
        )
    cores = core_ranges(tt, points)

    def kernel(source, config, tensors):
        compile_args = []
        for tensor in tensors:
            compile_args.extend(tt.TensorAccessorArgs(tensor).get_compile_time_args())
        return tt.KernelDescriptor(
            kernel_source=(
                f"#define LEAF_TOP_ONE {int(top_one)}\n"
                f"#define LEAF_SCORE_PAGES {1 if top_one else 2}\n"
                + HEADER + source
            ),
            source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores,
            compile_time_args=compile_args,
            runtime_args=args,
            config=config,
        )

    first = groups[0]
    kernels = [
        kernel(
            READER, tt.ReaderConfigDescriptor(), (first.key_tiles, first.center_tiles)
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
        kernel(WRITER, tt.WriterConfigDescriptor(), (first.labels,)),
    ]
    cbs = [
        tt.CBDescriptor(
            total_size=size * pages,
            core_ranges=cores,
            format_descriptors=[
                tt.CBFormatDescriptor(
                    buffer_index=int(cb), data_format=dtype, page_size=size
                )
            ],
        )
        for cb, dtype, size, pages in (
            (CB.KEYS, tt.bfloat16, 2048, 8),
            (CB.CENTERS, tt.bfloat16, 2048, 16),
            (CB.SCORE, tt.float32, 4096, 4),
            (CB.LABELS, tt.uint32, 2048, 2),
        )
    ]
    inputs = [first.key_tiles, first.center_tiles, first.labels]
    program = tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    return inputs, program


def score(tt, device, groups, ranges, *, top_one=False, defer_sync=False):
    inputs, program = score_program(tt, device, groups, ranges, top_one=top_one)
    tt.generic_op(inputs, program)
    if not defer_sync:
        tt.synchronize_device(device)
    return inputs, program
