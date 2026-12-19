"""Ordered FP32 fold of worker partials, one centroid per job iteration."""

from enum import IntEnum

from seoulkv4._kernels.common.cb_layout import cpp_defines


class FoldCB(IntEnum):
    PARTIALS = 2
    TOTAL = 3


def buffers(tt):
    # One tile carries four 256-coordinate partials. Raw bits preserve FP32.
    return ((FoldCB.PARTIALS, tt.uint32, 4096, 8), (FoldCB.TOTAL, tt.float32, 4096, 1))


HEADER = cpp_defines(FoldCB)

DATAFLOW = HEADER + r"""
const uint32_t count = get_compile_time_arg_val(BUILD_CT_COUNT);
const uint32_t cfirst = get_compile_time_arg_val(BUILD_CT_CFIRST);
const uint32_t workers = get_compile_time_arg_val(BUILD_CT_WORKERS);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t output_row = base + 4 * 64;
auto cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(output_row);
constexpr uint32_t in = SKV4_CB_PARTIALS;
constexpr uint32_t out = SKV4_CB_TOTAL;
for (uint32_t c = get_arg_val<uint32_t>(BUILD_RT_FIRST);
     c < get_arg_val<uint32_t>(BUILD_RT_LAST); ++c) {
    uint32_t n = 0;
    for (uint32_t w = 0; w < workers; w += 4) {
        const uint32_t live = workers - w < 4 ? workers - w : 4;
        cb_reserve_back(in, 1);
        const uint32_t input = get_write_ptr(in);
        for (uint32_t j = 0; j < live; ++j) {
            const uint32_t page = (w+j)*count + c;
            noc_async_read(get_noc_addr(page, sums), input + j*1024, 4*SKV4_DIM);
            noc_async_read(get_noc_addr(page, counts), base + j*64, 64);
        }
        noc_async_read_barrier();
        cb_push_back(in, 1);
        for (uint32_t j = 0; j < live; ++j) n += cnt[j*16];
    }
    cb_wait_front(out, 1);
    if (!n) {
        noc_async_read(get_noc_addr(cfirst+c, previous), output_row, 2*SKV4_DIM);
        noc_async_read_barrier();
    } else {
        auto sum = reinterpret_cast<volatile tt_l1_ptr float*>(get_read_ptr(out));
        float norm = 0;
        for (uint32_t d = 0; d < SKV4_DIM; ++d) {
            sum[d] /= float(n);
            norm += sum[d] * sum[d];
        }
        FloatWord epsilon;
        epsilon.u = get_compile_time_arg_val(BUILD_CT_EPSILON_BITS);
        float inv = invnorm(norm, epsilon.f);
        for (uint32_t d = 0; d < SKV4_DIM; ++d) row[d] = to_bf16(sum[d]*inv);
    }
    cb_pop_front(out, 1);
    noc_async_write(output_row, get_noc_addr(cfirst+c, output), 2*SKV4_DIM);
    noc_async_write_barrier();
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
        tile_regs_commit();
        cb_reserve_back(out, 1);
        tile_regs_wait();
        pack_tile(1, out);
        tile_regs_release();
        cb_push_back(out, 1);
    }
}
"""
