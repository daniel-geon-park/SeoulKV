"""Blackhole SFPU transforms for the two rounding steps of centroid packing."""

from enum import IntEnum

from seoulkv4._kernels.common.cb_layout import cpp_defines

from .dm import BuildCB


class CentroidCB(IntEnum):
    INPUT = 2
    OUTPUT = 3


def buffers(tt):
    return [
        (CentroidCB.INPUT, tt.uint32, 4096, 2),
        (CentroidCB.OUTPUT, tt.uint32, 4096, 1),
    ]


HEADER = cpp_defines(CentroidCB)
ROW = HEADER + f"#define ROW_READER {int(BuildCB.SCRATCH)}\n" + r"""
constexpr uint32_t in = SKV4_CB_INPUT, out = SKV4_CB_OUTPUT;
const uint32_t first = 16 * get_arg_val<uint32_t>(BUILD_RT_FIRST);
const uint32_t last = 16 * get_arg_val<uint32_t>(BUILD_RT_LAST);
#if BUILD_SCRATCH == ROW_READER
for (uint32_t c = first; c < last; c += 8) {
    cb_reserve_back(in, 1);
    const uint32_t tile = get_write_ptr(in);
    for (uint32_t j = 0; j < 8; ++j)
        noc_async_read(get_noc_addr(c+j, source), tile + 512*j, 512);
    noc_async_read_barrier();
    cb_push_back(in, 1);
}
#else
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
auto packet = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 8*192);
for (uint32_t c = first; c < last; c += 8) {
    cb_wait_front(out, 1);
    const auto data = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(out));
    for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t addr = base + 192*j;
        auto packed = reinterpret_cast<tt_l1_ptr uint32_t*>(addr);
        auto levels = reinterpret_cast<tt_l1_ptr uint16_t*>(addr + 128);
        const uint32_t peak = data[128*j + 1];
        const float a = from_bf16(peak) < 1e-9f ? 1e-9f : from_bf16(peak);
        const float step = a / 8.f;
        for (uint32_t i = 0; i < 16; ++i) {
            volatile float product = (float(i) + 0.5f) * step;
            levels[i] = half_word(product - a);
        }
        // The signed extremum is in bin 0 or 15. Both have the same
        // magnitude. All bins round to zero when the clamp is active.
        packet[c%16 + j] = (levels[15] & 0x7fffu) | uint32_t(peak >= 0x7f80u) << 15;
        for (uint32_t i = 0; i < 32; ++i)
            packed[i] = data[128*j + 4*i] | (data[128*j + 4*i+2] << 16);
        noc_async_write(addr, get_noc_addr(c+j, rows), 160);
    }
    if (c % 16)
        noc_async_write(base+8*192, get_noc_addr(c/64, ranges) + (c%64/16)*64, 64);
    noc_async_write_barrier();
    cb_pop_front(out, 1);
}
#endif
"""

INCLUDES = HEADER + r"""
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
using sfpi::vFloat;
using sfpi::vUInt;

[[gnu::always_inline]] inline vUInt word(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>();
}
[[gnu::always_inline]] inline void store(uint32_t i, vUInt value) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>() = value;
}
"""

ROW_MATH = r"""
// Eight rows of 128 BF16 pairs in tile 0. Encode positive magnitudes
// as mantissas of normal floats so NaNs also reach the error flag.
[[gnu::noinline, gnu::noclone]] void row_max() {
    for (uint32_t r = 0; r < 8; ++r) {
        vFloat peak = 1.f;
        #pragma GCC unroll 4
        for (uint32_t i = 0; i < 4; ++i) {
            vUInt x = word(4*r + i);
            peak = sfpi::max(peak, sfpi::as<vFloat>((x & 0x7fffu) | 0x3f800000u));
            peak = sfpi::max(peak, sfpi::as<vFloat>((sfpi::shft(x, -16) & 0x7fffu) | 0x3f800000u));
        }
        sfpi::dst_reg[32+r] = peak;
    }
    #pragma GCC unroll 2
    for (uint32_t i = 32; i < 40; i += 4) {
        vFloat a = sfpi::dst_reg[i], b = sfpi::dst_reg[i+1];
        vFloat c = sfpi::dst_reg[i+2], d = sfpi::dst_reg[i+3];
        sfpi::subvec_transp(a, b, c, d);
        vFloat peak = sfpi::max(sfpi::max(a, b), sfpi::max(c, d));
        vFloat next = peak;
        #pragma GCC unroll 7
        for (uint32_t j = 0; j < 7; ++j) {
            next = sfpi::subvec_shflror1(next);
            peak = sfpi::max(peak, next);
        }
        #pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) sfpi::dst_reg[i+j] = peak;
        a = sfpi::dst_reg[i];
        b = sfpi::dst_reg[i+1];
        c = sfpi::dst_reg[i+2];
        d = sfpi::dst_reg[i+3];
        sfpi::subvec_transp(a, b, c, d);
        store(i, sfpi::as<vUInt>(a) & 0x7fffu);
        store(i+1, sfpi::as<vUInt>(b) & 0x7fffu);
        store(i+2, sfpi::as<vUInt>(c) & 0x7fffu);
        store(i+3, sfpi::as<vUInt>(d) & 0x7fffu);
    }
}

// Each integer boundary times the BF16 row step is represented exactly.
[[gnu::always_inline]] inline vUInt bin(vFloat x, vFloat a) {
    vFloat shifted = x + a;
    vFloat q = 0.f;
    v_if (shifted >= a) { q = 8.f; } v_endif;
    vFloat step = a * 0.125f;
    #pragma GCC unroll 3
    for (uint32_t delta = 4; delta; delta >>= 1) {
        vFloat trial = q + float(delta);
        v_if (shifted >= trial * step) { q = trial; } v_endif;
    }
    return sfpi::as<vUInt>(q + 8388608.f) & 15u;
}

[[gnu::always_inline]] inline vUInt row_pair(vUInt x, vFloat a) {
    return bin(sfpi::as<vFloat>(sfpi::shft(x, 16)), a) |
           sfpi::shft(bin(sfpi::as<vFloat>(x & 0xffff0000u), a), 4);
}

inline void quantize_rows() {
    row_max();
    for (uint32_t r = 0; r < 8; ++r) {
        vUInt peak = word(32+r);
        store(64 + 4*r + 1, peak);
        vFloat a = sfpi::max(sfpi::as<vFloat>(sfpi::shft(peak, 16)), vFloat(1e-9f));
        for (uint32_t j = 0; j < 4; j += 2) {
            uint32_t k = 4*r + j;
            store(64+k, row_pair(word(k), a) | sfpi::shft(row_pair(word(k+1), a), 8));
        }
    }
}
}
#endif
"""

ROW_COMPUTE = INCLUDES + ROW_MATH + r"""
void kernel_main() {
    constexpr auto in = SKV4_CB_INPUT, out = SKV4_CB_OUTPUT;
    const uint32_t first = get_arg_val<uint32_t>(BUILD_RT_FIRST);
    const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
    compute_kernel_hw_startup(in, in, out);
    copy_tile_to_dst_init_short(in);
    MATH(SFPU_UNARY_INIT(unused));
    for (uint32_t batch = first*2; batch < last*2; ++batch) {
        cb_wait_front(in, 1);
        tile_regs_acquire();
        copy_tile(in, 0, 0);
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
            quantize_rows, 0, VectorMode::None));
        tile_regs_commit();
        cb_pop_front(in, 1);
        cb_reserve_back(out, 1);
        tile_regs_wait();
        pack_tile(2, out);
        tile_regs_release();
        cb_push_back(out, 1);
    }
}
"""
