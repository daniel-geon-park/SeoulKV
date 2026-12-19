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
ROW = (
    HEADER
    + f"#define ROW_READER {int(BuildCB.SCRATCH)}\n"
    + r"""
constexpr uint32_t in = SKV4_CB_INPUT, out = SKV4_CB_OUTPUT;
const uint32_t first = 16 * get_arg_val<uint32_t>(BUILD_RT_FIRST);
const uint32_t last = 16 * get_arg_val<uint32_t>(BUILD_RT_LAST);
#if BUILD_SCRATCH == ROW_READER
for (uint32_t c = first; c < last; c += 8) {
    cb_reserve_back(in, 1);
    const uint32_t tile = get_write_ptr(in);
    constexpr uint32_t bytes = 2*get_compile_time_arg_val(BUILD_CT_DIM);
    for (uint32_t j = 0; j < 8; ++j) {
        noc_async_read(get_noc_addr(c+j, source), tile + 512*j, bytes);
        if constexpr (bytes < 512)
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), tile+512*j+bytes, 512-bytes);
    }
    noc_async_read_barrier();
    constexpr uint32_t width = get_compile_time_arg_val(BUILD_CT_DIM)/32;
    if constexpr (width < 8) {
        // Widen 16 stripes before SFPU row packing changes the word order.
        // Gaps only duplicate live values or contain zero, preserving maxima.
        for (uint32_t j = 0; j < 8; ++j) {
            auto row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + 512*j);
            for (uint32_t stripe = 16; stripe-- > 1; )
                for (uint32_t i = width; i-- > 0; )
                    row[8*stripe+i] = row[width*stripe+i];
        }
    }
    cb_push_back(in, 1);
}
#else
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
auto packet = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
for (uint32_t c = first; c < last; c += 8) {
    cb_wait_front(out, 1);
    const auto data = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(out));
    for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t peak = data[64*j] >> 16;
        const float a = from_bf16(peak);
        packet[c%16 + j] = (half_word(a * 0.9375f) & 0x7fffu) |
                           (uint32_t(peak >= 0x7f80u) << 15);
        noc_async_write(get_read_ptr(out) + 256*j, get_noc_addr(c+j, rows), 256);
    }
    if (c % 16)
        noc_async_write(base, get_noc_addr(c/64, ranges) + (c%64/16)*64, 64);
    noc_async_write_barrier();
    cb_pop_front(out, 1);
}
#endif
"""
)

INCLUDES = (
    HEADER
    + r"""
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
)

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
    // Each output word carries four adjacent codes and a copy of the
    // BF16 row peak. The group stage reconstructs rounded FP16 levels
    // in registers without a per-coordinate table lookup.
    for (uint32_t r = 0; r < 8; ++r) {
        vUInt peak = word(32+r);
        vFloat a = sfpi::max(sfpi::as<vFloat>(sfpi::shft(peak, 16)), vFloat(1e-9f));
        for (uint32_t j = 0; j < 4; j += 2) {
            uint32_t k = 4*r + j;
            store(64+2*r+j/2, row_pair(word(k), a) |
                sfpi::shft(row_pair(word(k+1), a), 8) | (sfpi::as<vUInt>(a) & 0xffff0000u));
        }
    }
}
}
#endif
"""

ROW_COMPUTE = (
    INCLUDES
    + ROW_MATH
    + r"""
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
)

GROUP = (
    HEADER
    + r"""
const uint32_t nc = get_compile_time_arg_val(BUILD_CT_NC);
const uint32_t upper_groups = get_compile_time_arg_val(BUILD_CT_UPPER_GROUPS);
constexpr auto in = SKV4_CB_INPUT, out = SKV4_CB_OUTPUT;
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
constexpr uint32_t dim = get_compile_time_arg_val(BUILD_CT_DIM);
constexpr uint32_t plane = dim/4, group_rows = get_compile_time_arg_val(BUILD_CT_PAGE)/plane;
constexpr uint32_t order_off = 0, range_off = 128, rn_off = 192;
constexpr uint32_t scale_off = rn_off + 64, table_off = scale_off + 64;
auto order = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + order_off);
auto keys = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + range_off);
auto rn = reinterpret_cast<tt_l1_ptr uint16_t*>(base + rn_off);
auto scale = reinterpret_cast<tt_l1_ptr float*>(base + scale_off);
auto table = reinterpret_cast<tt_l1_ptr float*>(base + table_off);
for (uint32_t d = 0; d < 16; ++d) scale[d] = 0;
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
for (uint32_t g = get_arg_val<uint32_t>(BUILD_RT_FIRST); g < last; ++g) {
    table[g%16] = 0;
    if (g*32 < nc) {
        noc_async_read(get_noc_addr(g*2, permutation), base + order_off, 64);
        noc_async_read(get_noc_addr(g*2+1, permutation), base + order_off + 64, 64);
        noc_async_read_barrier();
        // Stable ordering puts the largest magnitude at the end of the group.
        noc_async_read(get_noc_addr(order[31]/64, ranges) + (order[31]%64/16)*64,
                       base + range_off, 64);
        noc_async_read_barrier();
        const float recovered = half_float(keys[order[31]%16] & 0x7fffu) * (16.f/15.f);
        const float a = recovered < 1e-9f ? 1e-9f : recovered;
        // Division rounds to FP32. Correct the two shared-scale boundaries
        // where multiplication alone can disagree for a binary16 source.
        const float step = a * 0.125f;
        auto boundary = [step](uint32_t i) {
            FloatWord b;
            b.f = step * float(i);
            // At most one adjacent float can round across either boundary.
            if (b.f / step < float(i)) return b.u + 1;
            --b.u;
            return b.u + uint32_t(b.f / step < float(i));
        };
        const uint32_t t12 = boundary(12), t14 = boundary(14);
        for (uint32_t r = 0; r < 32; r += 16) {
            for (uint32_t batch = 0; batch < 16; batch += 4) {
                cb_reserve_back(in, 1);
                const uint32_t ptr = get_write_ptr(in);
                auto params = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ptr);
                FloatWord shared;
                shared.f = a;
                params[0] = shared.u;
                params[1] = t12;
                params[2] = t14;
                for (uint32_t j = 0; j < 4; ++j)
                    noc_async_read(get_noc_addr(order[r+batch+j], rows), ptr+256+256*j, 256);
                noc_async_read_barrier();
                cb_push_back(in, 1);
            }
            cb_wait_front(out, 1);
            const uint32_t result = get_read_ptr(out);
            auto norms = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(result + 2048);
            for (uint32_t j = 0; j < 16; ++j) {
                rn[r+j] = norms[64*(j/4) + 16*(j%4)] >> 16;
                noc_async_write(result + 64*j, get_noc_addr((32*g+r+j)/group_rows, lower) + j%group_rows*plane, plane);
            }
            for (uint32_t k = 0; k < dim/64; ++k)
                noc_async_write(result + 1024 + k*256, get_noc_addr(g/2, upper)
                    + (g%2)*8*dim + 512*k + 16*r, 256);
            noc_async_write_barrier();
            cb_pop_front(out, 1);
        }
        scale[0] = a * 0.25f;
        table[g%16] = half_float(half_word(a * 0.0625f));
    } else if (g < upper_groups) {
        // At most one padded half-page per head.
        static_assert(MEM_ZEROS_SIZE >= 512);
        for (uint32_t d = 0; d < 8*dim; d += 512)
            noc_async_write(MEM_ZEROS_BASE, get_noc_addr(g/2, upper) + 8*dim + d, 512);
        scale[0] = 0;
    }
    if (g < upper_groups) {
        noc_async_write(g*32 < nc ? base + rn_off : MEM_ZEROS_BASE, get_noc_addr(g, residual), 64);
        noc_async_write(base + scale_off, get_noc_addr(g, scales), 64);
    }
    // Four-byte writes have matching low address bits and one writer/scale.
    noc_async_write(base + table_off + 4*(g%16), get_noc_addr(g/16, tables) + 4*(g%16), 4);
    noc_async_write_barrier();
}
"""
)

GROUP_COMPUTE = (
    INCLUDES
    + r"""
// Round an FP32 mid-rise level to IEEE binary16 and widen it again.
// At magnitude 1/2 an FP32 ulp is the binary16 subnormal step.
[[gnu::always_inline]] inline vFloat half_level(vFloat x) {
    vUInt raw = sfpi::as<vUInt>(x);
    vUInt mag = raw & 0x7fffffffu;
    vUInt half = (mag + 4095u + (sfpi::shft(mag,-13) & 1u)) & 0xffffe000u;
    v_if (mag < 0x38800000u) {
        vFloat small = sfpi::as<vFloat>(mag) + 0.5f;
        half = sfpi::as<vUInt>(small - 0.5f);
    } v_endif;
    return sfpi::as<vFloat>(half | (raw & 0x80000000u));
}

// Work on one four-coordinate lane group at a time. Do not use BF16
// for the intermediate row levels or the group's recovered range.
[[gnu::noinline, gnu::noclone]] void levels() {
    for (uint32_t i = 0; i < 8; ++i) {
        store(88+i, vUInt(0u));
        #pragma GCC unroll 4
        for (uint32_t col = 0; col < 4; ++col) {
            vUInt packed = word(2+i);
            vFloat peak = sfpi::as<vFloat>(packed & 0xffff0000u);
            vUInt code = sfpi::shft(packed, -int32_t(4*col)) & 15u;
            vFloat j = sfpi::as<vFloat>(code | 0x4b000000u) - 8388608.f;
            sfpi::dst_reg[32+4*i+col] = half_level((j - 7.5f) * (peak * 0.125f));
        }
    }
}

[[gnu::noinline, gnu::noclone]] void rebin(uint32_t s, uint32_t t12, uint32_t t14) {
    for (uint32_t i = 0; i < 32; ++i) {
        vFloat a = sfpi::as<vFloat>(vUInt(s));
        vFloat src = sfpi::dst_reg[32+i];
        vFloat shifted = src + a;
        vFloat q = 0.f;
        v_if (shifted >= a * 0.5f) { q = 4.f; } v_endif;
        v_if (shifted >= a) { q = 8.f; } v_endif;
        const vFloat threshold12 = sfpi::as<vFloat>(vUInt(t12));
        v_if (shifted >= threshold12) { q = 12.f; } v_endif;
        sfpi::dst_reg[96+i] = q;
        vFloat trial = q + 2.f;
        vFloat edge = trial * (a * 0.125f);
        vFloat corrected = sfpi::as<vFloat>(vUInt(t14));
        v_if (trial == 14.f) { edge = corrected; } v_endif;
        v_if (shifted >= edge) { q = trial; } v_endif;
        vFloat last = q + 1.f;
        v_if (shifted >= last * (a * 0.125f)) { q = last; } v_endif;
        vUInt bits = sfpi::as<vUInt>(q + 8388608.f) & 15u;
        store(88+i/4, word(88+i/4) | sfpi::shft(bits, int32_t(8*(i%4))));
    }
}

[[gnu::noinline, gnu::noclone]] void squared_errors(uint32_t s) {
    for (uint32_t i = 0; i < 32; ++i) {
        vFloat a = sfpi::as<vFloat>(vUInt(s));
        vFloat q = sfpi::dst_reg[96+i];
        vFloat src = sfpi::dst_reg[32+i];
        vFloat coarse = q * 0.125f - 0.75f;
        vFloat delta = src - coarse * a;
        sfpi::dst_reg[96+i] = delta * delta;
    }
}

[[gnu::noinline, gnu::noclone]] void residual_sums(uint32_t q) {
    // Each vector covers four adjacent 32-coordinate stripes. Transpose
    // the stripes so each eight-lane subvector owns a separate centroid.
    for (uint32_t i = 0; i < 8; ++i) {
        vFloat a = sfpi::dst_reg[96+i], b = sfpi::dst_reg[104+i];
        vFloat c = sfpi::dst_reg[112+i], d = sfpi::dst_reg[120+i];
        sfpi::subvec_transp(a, b, c, d);
        const uint32_t base = 32 + 16*(i/4) + i%4;
        sfpi::dst_reg[base] = a;
        sfpi::dst_reg[base+4] = b;
        sfpi::dst_reg[base+8] = c;
        sfpi::dst_reg[base+12] = d;
    }
    vFloat sum = 0.f;
    for (uint32_t i = 32; i < 64; i += 4) {
        vFloat a = sfpi::dst_reg[i], b = sfpi::dst_reg[i+1];
        vFloat c = sfpi::dst_reg[i+2], d = sfpi::dst_reg[i+3];
        #pragma GCC unroll 8
        for (uint32_t j = 0; j < 8; ++j) {
            // A mid-rise zero is nonzero. Only live quartets contribute.
            if (j % 4 < SKV4_DIM / 64) {
                sum = sum + a;
                sum = sum + b;
                sum = sum + c;
                sum = sum + d;
            }
            sum = sfpi::subvec_shflror1(sum);
        }
    }
    // Only lane zero in each sub-vector has the canonical reduction order.
    // Match invnorm, then round to IEEE half before rounding to BF16.
    vUInt seed = vUInt(0x5f3759dfu) - sfpi::shft(sfpi::as<vUInt>(sum), -1);
    vFloat y = sfpi::as<vFloat>(seed);
    for (uint32_t j = 0; j < 4; ++j) y = y * (1.5f - 0.5f*sum*y*y);
    vUInt raw = sfpi::as<vUInt>(half_level(sum * y));
    store(80+2*q, raw + 0x7fffu + (sfpi::shft(raw, -16) & 1u));
}

// The four sub-vectors initially belong to coordinate stripes 0..3.
// Transpose them across the four rows. Now each sub-vector owns a row
// and lanes k and k+4 supply fields 0..3, 4..7, ... of the same word.
[[gnu::noinline, gnu::noclone]] void transpose_codes(uint32_t h) {
    vUInt a = word(88+h), b = word(90+h), c = word(92+h), d = word(94+h);
    sfpi::subvec_transp(a, b, c, d);
    store(0, a);
    store(1, b);
    store(2, c);
    store(3, d);
}

template <uint32_t shift>
[[gnu::always_inline]] inline vUInt fields(vUInt octets) {
    // Order within one stripe: even coordinates 0,2 then odd 1,3.
    vUInt x = sfpi::shft(octets, -int32_t(shift));
    return (x & 3u) | (sfpi::shft(x, -14) & 12u) |
           (sfpi::shft(x, -4) & 48u) | (sfpi::shft(x, -18) & 192u);
}

template <uint32_t shift>
[[gnu::noinline, gnu::noclone]] void plane(uint32_t dst) {
    vUInt x = fields<shift>(word(0));
    x |= sfpi::shft(fields<shift>(word(1)), 8);
    x |= sfpi::shft(fields<shift>(word(2)), 16);
    x |= sfpi::shft(fields<shift>(word(3)), 24);
    vUInt paired = x;
    #pragma GCC unroll 4
    for (uint32_t i = 0; i < 4; ++i) paired = sfpi::subvec_shflror1(paired);
    vUInt z = (x & 0x0f0f0f0fu) | (sfpi::shft(paired, 4) & 0xf0f0f0f0u);
    v_if ((sfpi::vConstTileId & 8) != 0) {
        z = (sfpi::shft(paired, -4) & 0x0f0f0f0fu) | (x & 0xf0f0f0f0u);
    } v_endif;
    store(dst, z);
}

// A lower row's lane index must change from (parity, stripe) to
// (stripe, parity). Source lanes are 0,4,1,5,2,6,3,7 in destination order.
[[gnu::noinline, gnu::noclone]] void lower_order(uint32_t dst) {
    vUInt x = word(dst), y = x;
    auto lane = sfpi::vConstTileId & 15;
    x = sfpi::subvec_shflror1(x);
    v_if (lane == 4) { y = x; } v_endif;
    x = sfpi::subvec_shflror1(x);
    v_if (lane == 8) { y = x; } v_endif;
    x = sfpi::subvec_shflror1(x);
    v_if (lane == 12) { y = x; } v_endif;
    x = sfpi::subvec_shflror1(sfpi::subvec_shflror1(x));
    v_if (lane == 2) { y = x; } v_endif;
    x = sfpi::subvec_shflror1(x);
    v_if (lane == 6) { y = x; } v_endif;
    x = sfpi::subvec_shflror1(x);
    v_if (lane == 10) { y = x; } v_endif;
    store(dst, y);
}

// A register pair and the two halves of an eight-lane sub-vector can
// exchange one index bit without going through the data-movement RISCs.
template <uint32_t distance>
[[gnu::always_inline]] inline void exchange(vUInt& a, vUInt& b) {
    vUInt lo = a, hi = b;
    #pragma GCC unroll 8
    for (uint32_t r = 0; r < 8-distance; ++r) lo = sfpi::subvec_shflror1(lo);
    #pragma GCC unroll 8
    for (uint32_t r = 0; r < distance; ++r) hi = sfpi::subvec_shflror1(hi);
    v_if ((sfpi::vConstTileId & int32_t(2*distance)) != 0) { a = hi; }
    v_else { b = lo; } v_endif;
}

[[gnu::noinline, gnu::noclone]] void upper_order(uint32_t base) {
    // Register | sub-vector | lane indexing, high bit first.
    // q is a quartet of rows, r the row within it, k a stripe and p parity.
    vUInt a = word(base), b = word(base+2), c = word(base+4), d = word(base+6);
    sfpi::subvec_transp(a, b, c, d);  // q|r|pk -> r|q|pk
    exchange<1>(a,b);
    exchange<1>(c,d);
    exchange<2>(a,c);
    exchange<2>(b,d);                // k|q|pr
    sfpi::subvec_transp(a, b, c, d);  // q|k|pr
    exchange<4>(a,b);
    exchange<4>(c,d);
    sfpi::subvec_transp(a, c, b, d);  // k|p,q1|q0,r
    store(base, a);
    store(base+2, c);
    store(base+4, b);
    store(base+6, d);
}

// Four Dst tiles: input/scratch, FP16-rounded levels, persistent output,
// and squared errors. Tile 2 lives across all four input copies.
inline void group_rows(uint32_t s, uint32_t t12, uint32_t t14, uint32_t q) {
    levels();
    rebin(s, t12, t14);
    squared_errors(s);
    residual_sums(q);
    for (uint32_t h = 0; h < 2; ++h) {
        transpose_codes(h);
        plane<0>(64+2*q+h);
        lower_order(64+2*q+h);
        plane<2>(72+2*q+h);
        if (q == 3) upper_order(72+h);
    }
}
}
#endif

void kernel_main() {
    constexpr auto in = SKV4_CB_INPUT, out = SKV4_CB_OUTPUT;
    const uint32_t first = get_arg_val<uint32_t>(BUILD_RT_FIRST);
    const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LIVE);
    compute_kernel_hw_startup(in, in, out);
    copy_tile_to_dst_init_short(in);
    MATH(SFPU_UNARY_INIT(unused));
    for (uint32_t g = first; g < last; ++g) {
        cb_wait_front(in, 1);
        [[maybe_unused]] const uint32_t a = read_tile_value(in, 0, 0);
        [[maybe_unused]] const uint32_t t12 = read_tile_value(in, 0, 1);
        [[maybe_unused]] const uint32_t t14 = read_tile_value(in, 0, 2);
        for (uint32_t j = 0; j < 2; ++j) {
            tile_regs_acquire();
            for (uint32_t q = 0; q < 4; ++q) {
                cb_wait_front(in, 1);
                copy_tile(in, 0, 0);
                MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
                    group_rows, 0, VectorMode::None, a, t12, t14, q));
                cb_pop_front(in, 1);
            }
            tile_regs_commit();
            cb_reserve_back(out, 1);
            tile_regs_wait();
            pack_tile(2, out);
            tile_regs_release();
            cb_push_back(out, 1);
        }
    }
}
"""
)
