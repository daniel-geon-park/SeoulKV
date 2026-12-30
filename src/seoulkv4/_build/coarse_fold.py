"""Ordered FP32 fold of worker partials, one centroid per job iteration."""

from enum import IntEnum

from seoulkv4._kernels.common.cb_layout import cpp_defines
from .dm import BuildCB


class FoldCB(IntEnum):
    PARTIALS = 2
    TOTAL = 3
    RECIPROCAL = 4


def buffers(tt):
    # One tile carries four 256-coordinate partials. Raw bits preserve FP32.
    return (
        (FoldCB.PARTIALS, tt.uint32, 4096, 8),
        (FoldCB.TOTAL, tt.bfloat16, 2048, 1),
        (FoldCB.RECIPROCAL, tt.uint32, 4096, 1),
    )


HEADER = cpp_defines(FoldCB)

DATAFLOW = HEADER + f"#define FOLD_READER {int(BuildCB.SCRATCH)}\n" + r"""
const uint32_t count = get_compile_time_arg_val(BUILD_CT_COUNT);
constexpr uint32_t workers = get_compile_time_arg_val(BUILD_CT_WORKERS);
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
for (uint32_t c = get_arg_val<uint32_t>(BUILD_RT_FIRST); c < last; ++c) {
#if BUILD_SCRATCH == FOLD_READER
    // Keep four consecutive worker rows per raw FP32 tile. The next
    // centroid can enter the stream while its predecessor is packed.
    constexpr uint32_t in = SKV4_CB_PARTIALS;
    for (uint32_t w = 0; w < workers; w += 4) {
        const uint32_t live = workers - w < 4 ? workers - w : 4;
        cb_reserve_back(in, 1);
        const uint32_t input = get_write_ptr(in);
        for (uint32_t j = 0; j < live; ++j)
            noc_async_read<4*SKV4_DIM>(sums.get_noc_addr((w+j)*count+c), input+j*1024, 4*SKV4_DIM);
        noc_async_read_barrier();
        cb_push_back(in, 1);
    }
#else
    // The other data mover can gather all counts independently.
    const uint32_t cfirst = get_compile_time_arg_val(BUILD_CT_CFIRST);
    const uint32_t base = get_write_ptr(BUILD_SCRATCH);
    const uint32_t output_row = base + workers*64;
    auto cnt = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(base);
    constexpr uint32_t out = SKV4_CB_TOTAL;
    for (uint32_t w = 0; w < workers; ++w)
        noc_async_read<64>(counts.get_noc_addr(w*count+c), base+w*64, 64);
    noc_async_read_barrier();
    uint32_t n = 0;
    for (uint32_t w = 0; w < workers; ++w) n += cnt[w*16];
    // Pass the same rounded reciprocal used by the scalar implementation.
    FloatWord reciprocal;
    reciprocal.f = n ? 1.f / float(n) : 0.f;
    cb_reserve_back(SKV4_CB_RECIPROCAL, 1);
    auto tag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_RECIPROCAL));
    tag[0] = reciprocal.u;
    cb_push_back(SKV4_CB_RECIPROCAL, 1);
    cb_wait_front(out, 1);
    if (!n) {
        noc_async_read(previous.get_noc_addr(cfirst+c), output_row, 2*SKV4_DIM);
        noc_async_read_barrier();
    }
    // Preserve the old row byte-for-byte for an empty centroid.
    const uint32_t src = n ? get_read_ptr(out) : output_row;
    noc_async_write(src, output.get_noc_addr(cfirst+c), 2*SKV4_DIM);
    noc_async_write_barrier();
    cb_pop_front(out, 1);
#endif
}
"""

COMPUTE = HEADER + r"""
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void fold_partials(uint32_t first, uint32_t live) {
    // Tile 0 holds four input faces, tile 1 holds the running sum.
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < SKV4_TILES; ++i) {
        sfpi::vFloat acc = first ? sfpi::vFloat(0.0f) : sfpi::vFloat(sfpi::dst_reg[32+i]);
        acc = acc + sfpi::vFloat(sfpi::dst_reg[i]);
        if (live > 1) acc = acc + sfpi::vFloat(sfpi::dst_reg[8+i]);
        if (live > 2) acc = acc + sfpi::vFloat(sfpi::dst_reg[16+i]);
        if (live > 3) acc = acc + sfpi::vFloat(sfpi::dst_reg[24+i]);
        sfpi::dst_reg[32+i] = acc;
    }
}

// The first face of tile 1 contains one complete FP32 sum. Reuse tile 0
// for the squares. Keep the mean and its ordered norm in Dst.
[[gnu::noinline, gnu::noclone]] void mean_and_norm(uint32_t reciprocal) {
    const sfpi::vFloat scale = sfpi::as<sfpi::vFloat>(sfpi::vUInt(reciprocal));
    #pragma GCC unroll 8
    for (uint32_t j = 0; j < SKV4_TILES; ++j) {
        sfpi::vFloat x = sfpi::dst_reg[32+j];
        sfpi::vFloat mean = x * scale;
        sfpi::dst_reg[32+j] = mean;
        sfpi::dst_reg[40+j] = mean * mean;
    }
    // SFPTRANSP also permutes L4..L7. Finish using the broadcast scale
    // before the first transpose, even though only L0..L3 hold the row.
    #pragma GCC unroll 8
    for (uint32_t j = 0; j < SKV4_TILES; ++j) {
        // Feed all four inputs the same squares. Each subvector will
        // have the same ordered norm, so rescaling needs no transpose.
        sfpi::vFloat a = sfpi::dst_reg[40+j], b = sfpi::dst_reg[40+j];
        sfpi::vFloat c = sfpi::dst_reg[40+j], d = sfpi::dst_reg[40+j];
        sfpi::subvec_transp(a, b, c, d);
        const uint32_t base = (j/2)*8 + (j&1);
        sfpi::dst_reg[base] = a;
        sfpi::dst_reg[base+2] = b;
        sfpi::dst_reg[base+4] = c;
        sfpi::dst_reg[base+6] = d;
    }
    // Lane zero must see each coordinate in ascending order. Round the
    // square before the addition, as in the former RISC loop.
    sfpi::vFloat norm = 0.f;
    for (uint32_t row = 0; row < 2*SKV4_TILES; ++row) {
        sfpi::vFloat even = sfpi::dst_reg[2*row], odd = sfpi::dst_reg[2*row+1];
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) {
            norm = norm + even;
            norm = norm + odd;
            norm = sfpi::subvec_shflror1(norm);
        }
    }
    sfpi::dst_reg[40] = norm;
}

[[gnu::noinline, gnu::noclone]] void normalize_center() {
    const sfpi::vFloat norm = sfpi::dst_reg[40];
    const sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(norm);
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vUInt(0x5f3759dfu) - sfpi::shft(bits, -1));
    for (uint32_t i = 0; i < 4; ++i) y = y * (1.5f - 0.5f * norm * y * y);
    v_if (norm < FOLD_EPSILON * FOLD_EPSILON) { y = 1.f / FOLD_EPSILON; }
    v_elseif (bits >= 0x7f800000u) { y = 0.f; } v_endif;

    // Only lane zero of each subvector visited coordinates in order.
    v_if ((sfpi::vConstTileId & 15) != 0) { y = 0.f; } v_endif;
    sfpi::vFloat next = y;
    #pragma GCC unroll 7
    for (uint32_t i = 0; i < 7; ++i) {
        next = sfpi::subvec_shflror1(next);
        y = y + next;
    }
    #pragma GCC unroll 8
    for (uint32_t j = 0; j < SKV4_TILES; ++j) {
        sfpi::vFloat mean = sfpi::dst_reg[32+j];
        sfpi::vUInt u = sfpi::as<sfpi::vUInt>(mean * y);
        u = u + 0x7fffu + (sfpi::shft(u, -16) & 1u);
        sfpi::dst_reg[32+j].mode<sfpi::DataLayout::U32>() = u & 0xffff0000u;
    }
}
}
#endif

void kernel_main() {
    constexpr uint32_t in = SKV4_CB_PARTIALS, out = SKV4_CB_TOTAL;
    compute_kernel_hw_startup(in, in, out);
    copy_tile_to_dst_init_short(in);
    MATH(SFPU_UNARY_INIT(unused));
    const uint32_t workers = get_arg_val<uint32_t>(BUILD_RT_PARTS);
    for (uint32_t c = get_arg_val<uint32_t>(BUILD_RT_FIRST);
         c < get_arg_val<uint32_t>(BUILD_RT_LAST); ++c) {
        tile_regs_acquire();
        for (uint32_t w = 0; w < workers; w += 4) {
            cb_wait_front(in, 1);
            copy_tile(in, 0, 0);
            MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
                fold_partials, 0, VectorMode::None, w == 0, workers - w));
            cb_pop_front(in, 1);
        }
        cb_wait_front(SKV4_CB_RECIPROCAL, 1);
        [[maybe_unused]] const uint32_t scale = read_tile_value(SKV4_CB_RECIPROCAL, 0, 0);
        cb_pop_front(SKV4_CB_RECIPROCAL, 1);
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
            mean_and_norm, 0, VectorMode::None, scale));
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
            normalize_center, 0, VectorMode::None));
        tile_regs_commit();
        cb_reserve_back(out, 1);
        tile_regs_wait();
        pack_tile(1, out);
        tile_regs_release();
        cb_push_back(out, 1);
    }
}
"""

def compute(epsilon):
    # This constant was also compile-time in the previous RISC kernel.
    # Keep it static through SFPI's conditional reciprocal selection.
    return f"#define FOLD_EPSILON {float(epsilon).hex()}f\n" + COMPUTE
