"""Explicit QueryPrepare sources; no edits of rendered kernels."""

from seoulkv4._kernels.codegen.stage1_loop import ENTRY
from seoulkv4._spec import TilePlan
from seoulkv4._kernels.common.cb_layout import cpp_defines
from seoulkv4._kernels.query_prepare import abi
from seoulkv4._kernels.common.query_metadata import (
    cpp_defines as query_metadata_defines,
)


# Keep the reader's storage contract visible to historical codegen comparisons.
SCALE_PAGE_BYTES = abi.SCALE_PAGE_BYTES

PHASES = {
    "reader": ("R_SETUP", "R_FETCH", "R_ZERO", "R_LAYOUT", "R_PUBLISH", "R_SCALE"),
    "compute": ("C_SETUP", "C_WAIT", "C_NORM", "C_PRODUCT", "C_RELEASE"),
    "writer": (
        "W_SETUP",
        "W_WAIT_RAW",
        "W_EARLY_LAYOUT",
        "W_WAIT_NORM",
        "W_EARLY_PUBLISH",
        "W_EARLY_JOIN",
        "W_WAIT_PRODUCT",
        "W_ZERO",
        "W_LAYOUT",
        "W_ISSUE",
        "W_BARRIER",
        "W_RELEASE",
    ),
}

PROFILE_MACROS = r"""
#if SKV4_QP_PROFILE
#include "tools/profiler/kernel_profiler.hpp"
// Read the device clock at the actual phase boundary. Profiler packets are
// emitted only after the work, so their emission timestamps are NOT boundaries.
#define QP_SAMPLE(VAR) do { \
    asm volatile("" ::: "memory"); \
    VAR = *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); \
    asm volatile("" ::: "memory"); \
} while (0);
#define QP_BEGIN(NAME) uint32_t qp_begin_##NAME, qp_end_##NAME; QP_SAMPLE(qp_begin_##NAME)
#define QP_END(NAME) QP_SAMPLE(qp_end_##NAME)
#define QP_DUMP(NAME) \
    DeviceTimestampedData("QPB_" #NAME, qp_begin_##NAME); \
    DeviceTimestampedData("QPE_" #NAME, qp_end_##NAME);
#define QP_DECLARE_POINT(NAME) uint32_t qp_point_##NAME;
#define QP_FIRST_POINT(NAME, INDEX) do { \
    if ((INDEX) == 0) { QP_SAMPLE(qp_point_##NAME) } \
} while (0);
#define QP_DUMP_POINT(NAME) DeviceTimestampedData("QPT_" #NAME, qp_point_##NAME);
#else
#define QP_BEGIN(NAME)
#define QP_END(NAME)
#define QP_DUMP(NAME)
#define QP_DECLARE_POINT(NAME)
#define QP_FIRST_POINT(NAME, INDEX)
#define QP_DUMP_POINT(NAME)
#endif
"""


_LOCAL_ZEROS = r"""
#include "api/dataflow/dataflow_api.h"

// Use the local read-only zero region on each NoC. The caller drains all
// reads before filling the live rows of the selected packet or tile.
template<uint32_t Bytes>
inline void qp_clear(uint32_t dst) {
    constexpr uint32_t packets = Bytes / MEM_ZEROS_SIZE;
    constexpr uint32_t tail = Bytes % MEM_ZEROS_SIZE;
    if constexpr (packets) {
        noc_async_read_one_packet_set_state(get_noc_addr(MEM_ZEROS_BASE), MEM_ZEROS_SIZE);
        #pragma GCC unroll 4
        for (uint32_t p = 0; p < packets; ++p)
            noc_async_read_one_packet_with_state<false>(MEM_ZEROS_BASE, dst + p * MEM_ZEROS_SIZE);
        noc_async_read_inc_num_issued(packets);
    }
    if constexpr (tail)
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst + packets * MEM_ZEROS_SIZE, tail);
}
"""


READER = (
    _LOCAL_ZEROS
    + r"""
"""
    + ENTRY
    + r"""
    QP_BEGIN(R_SETUP)
    constexpr auto qa = TensorAccessorArgs<SKV4_ARG_QP_CT_ACCESSORS>();
    constexpr auto sa = TensorAccessorArgs<qa.next_compile_time_args_offset()>();
    const auto q = TensorAccessor(qa, get_arg_val<uint32_t>(SKV4_ARG_QP_RT_RAW_QUERY), 2 * SKV4_QP_ROWS * SKV4_QP_DIM);
    const auto scales = TensorAccessor(sa, get_arg_val<uint32_t>(SKV4_ARG_QP_RT_SCALES), SKV4_QP_SCALE_PAGE_BYTES);
    const uint32_t group = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_GROUP);
    const uint32_t input_page = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_PAGE);
    const uint32_t kv = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_KV);
    cb_reserve_back(SKV4_CB_RAW_QUERY, 1);
    QP_END(R_SETUP)
    QP_BEGIN(R_FETCH)
    constexpr uint32_t live_bytes = 512 * SKV4_QP_ROWS;
    qp_clear<2048 - live_bytes>(get_write_ptr(SKV4_CB_RAW_QUERY) + live_bytes);
    if constexpr (SKV4_QP_DIM == 256) {
        noc_async_read(q.get_noc_addr(input_page), get_write_ptr(SKV4_CB_RAW_QUERY), live_bytes);
    } else {
        for (uint32_t h = 0; h < SKV4_QP_ROWS; ++h) {
            const uint32_t dst = get_write_ptr(SKV4_CB_RAW_QUERY) + 512*h;
            noc_async_read(q.get_noc_addr(input_page) + h*2*SKV4_QP_DIM, dst, 2*SKV4_QP_DIM);
            qp_clear<512 - 2*SKV4_QP_DIM>(dst + 2*SKV4_QP_DIM);
        }
    }
    noc_async_read_barrier();
    QP_END(R_FETCH)
    QP_BEGIN(R_ZERO)
    auto raw = reinterpret_cast<const uint16_t*>(get_write_ptr(SKV4_CB_RAW_QUERY));
    cb_reserve_back(SKV4_CB_QUERY_TILES, SKV4_TILES);
    auto qt = reinterpret_cast<uint32_t*>(get_write_ptr(SKV4_CB_QUERY_TILES));
    qp_clear<SKV4_TILES * 2048>(get_write_ptr(SKV4_CB_QUERY_TILES));
    noc_async_read_barrier();
    QP_END(R_ZERO)
    QP_BEGIN(R_LAYOUT)
    const auto words = reinterpret_cast<const uint32_t*>(raw);
    uint32_t exceptional = 0;
    for (uint32_t h = 0; h < 4; ++h) {
        for (uint32_t tile = 0; tile < SKV4_TILES; ++tile) {
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t src = h * 128 + tile * 16 + face * 8;
                const uint32_t dst = tile * 512 + face * 128 + h * 8;
                // One aligned32-byte face row, two BF16 values per word.
                #pragma GCC unroll 8
                for (uint32_t word = 0; word < 8; ++word) {
                    const uint32_t pair = words[src + word];
                    qt[dst + word] = pair;
                    // Adding one to each masked BF16 exponent sets the sign
                    // bit iff the exponent was 255. No carry crosses lanes.
                    exceptional |= (pair & 0x7f807f80u) + 0x00800080u;
                }
            }
        }
    }
    if (exceptional & 0x80008000u) {
        // This group owns its status page until the next program. Preserve
        // pending errors and keep NaNs out of every downstream selector.
        constexpr auto ea = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
        const auto status = TensorAccessor(ea, get_arg_val<uint32_t>(SKV4_ARG_QP_RT_STATUS), 64);
        const uint32_t tmp = get_write_ptr(SKV4_CB_QUERY_TILES);
        const uint64_t addr = status.get_noc_addr(group);
        noc_async_read(addr, tmp, 64);
        noc_async_read_barrier();
        auto packet = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp);
        packet[1] = packet[1] | SKV4_NONFINITE_QUERY;
        __sync_synchronize();
        noc_async_write(tmp, addr, 64);
        noc_async_write_barrier();
        qp_clear<2048>(get_write_ptr(SKV4_CB_RAW_QUERY));
        qp_clear<SKV4_TILES * 2048>(tmp);
        noc_async_read_barrier();
    }
    QP_END(R_LAYOUT)
    QP_BEGIN(R_PUBLISH)
    __sync_synchronize();
    cb_push_back(SKV4_CB_QUERY_TILES, SKV4_TILES);
    cb_push_back(SKV4_CB_RAW_QUERY, 1);
    QP_END(R_PUBLISH)
    QP_BEGIN(R_SCALE)
    // Only the product needs scales. Fill its tiles while MATH computes Q norms.
    cb_reserve_back(SKV4_CB_SCALE_TILES, SKV4_TILES);
    const uint32_t scale_base = get_write_ptr(SKV4_CB_SCALE_TILES);
    qp_clear<SKV4_TILES * 4096>(scale_base);
    noc_async_read_barrier();
    for (uint32_t tile = 0; tile < SKV4_TILES; ++tile) {
        for (uint32_t face = 0; face < 2; ++face) {
            const uint32_t page = kv * SKV4_QP_SCALE_FACES + tile * 2 + face;
            const uint32_t dst = scale_base + tile * 4096 + face * 1024;
            noc_async_read(scales.get_noc_addr(page), dst, SKV4_QP_SCALE_PAGE_BYTES);
        }
    }
    noc_async_read_barrier();
    cb_push_back(SKV4_CB_SCALE_TILES, SKV4_TILES);
    QP_END(R_SCALE)
    QP_DUMP(R_SETUP)
    QP_DUMP(R_FETCH)
    QP_DUMP(R_ZERO)
    QP_DUMP(R_LAYOUT)
    QP_DUMP(R_PUBLISH)
    QP_DUMP(R_SCALE)
}
"""
)

COMPUTE = (
    r"""
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#ifdef TRISC_MATH
#include "llk_sfpu/ckernel_sfpu_reduce.h"
#endif
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void qp_clear() {
    #pragma GCC unroll 1
    for (uint32_t i = 0; i < 32; ++i)
        sfpi::dst_reg[32 + i].mode<sfpi::DataLayout::F32>() = sfpi::vFloat(0.0f);
}
inline void qp_square_accumulate() {
    #pragma GCC unroll 1
    for (uint32_t i = 0; i < 32; ++i) {
        sfpi::vFloat q = sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
        sfpi::vFloat square = q * q;
        sfpi::dst_reg[32 + i].mode<sfpi::DataLayout::F32>() =
            sfpi::dst_reg[32 + i].mode<sfpi::DataLayout::F32>() + square;
        sfpi::dst_reg[64 + i].mode<sfpi::DataLayout::F32>() =
            sfpi::dst_reg[64 + i].mode<sfpi::DataLayout::F32>() + q;
    }
}
inline void qp_norm_reduce() {
    init_reduce<PoolType::SUM, DataFormat::Float32, true>();
    calculate_reduce<PoolType::SUM, ReduceDim::REDUCE_ROW, DataFormat::Float32, true>();
}
inline void qp_round_product() {
    // Normal-range powers of two commute with BF16 rounding. Keep tiny
    // products and BF16 rounding boundaries intact for the scalar writer.
    // FP32 PACK transports these bits unchanged.
    #pragma GCC unroll 1
    for (uint32_t i = 0; i < 32; ++i) {
        sfpi::vFloat q = sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
        sfpi::vFloat a = sfpi::dst_reg[32 + i].mode<sfpi::DataLayout::F32>();
        sfpi::vFloat product = q * a;
        sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(product);
        sfpi::vUInt magnitude = bits & 0x7fffffffu;
        v_if (magnitude >= 0x04800000u) {
            v_if (magnitude < 0x7f800000u) {
                sfpi::vUInt rounded = bits + 0x7fffu
                    + (sfpi::shft(bits, -16) & 1u);
                v_if ((rounded & 0x7f800000u) != 0x7f800000u) {
                    bits = rounded & 0xffff0000u;
                } v_endif;
            } v_elseif (magnitude == 0x7f800000u) {
                // Q and scale are finite. Only rescale an overflowing product:
                // doing so unconditionally flushes some tiny operands to zero.
                sfpi::vFloat reduced = q * (a * (1.0f / 256.0f));
                sfpi::vUInt raw = sfpi::as<sfpi::vUInt>(reduced);
                sfpi::vUInt rounded = raw + 0x7fffu + (sfpi::shft(raw, -16) & 1u);
                // 0x7f00xxxx is always rounded to xxxx=0 above. A nonzero
                // payload carries the signed BF16 lower operand (Q * a / 256).
                bits = 0x7f000000u | sfpi::shft(rounded, -16);
            } v_endif;
        } v_endif;
        sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>() = bits;
    }
}
inline void qp_clear_sum() {
    #pragma GCC unroll 1
    for (uint32_t i = 0; i < 32; ++i)
        sfpi::dst_reg[64 + i].mode<sfpi::DataLayout::F32>() = sfpi::vFloat(0.0f);
}
}
#endif
"""
    + ENTRY
    + r"""
    QP_DECLARE_POINT(C_FIRST_COPY_ISSUED)
    QP_DECLARE_POINT(C_FIRST_SQUARE_RETURNED)
    QP_BEGIN(C_SETUP)
#if SKV4_CODEGEN_WAVES >= 2
    if(skv4_job.wave) {
        reconfig_full_operand(SKV4_CB_QUERY_TILES,SKV4_CB_QUERY_TILES);
        pack_reconfig_data_format(SKV4_CB_NORM_TILE);
        pack_init(SKV4_CB_NORM_TILE);
    } else
#endif
    compute_kernel_hw_startup(SKV4_CB_QUERY_TILES, SKV4_CB_QUERY_TILES, SKV4_CB_NORM_TILE);
    QP_END(C_SETUP)
    QP_BEGIN(C_WAIT)
    cb_wait_front(SKV4_CB_QUERY_TILES, SKV4_TILES);
    QP_END(C_WAIT)
    QP_BEGIN(C_NORM)
    cb_reserve_back(SKV4_CB_NORM_TILE, 2);
    tile_regs_acquire();
    MATH(SFPU_UNARY_INIT(unused));
    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
        qp_clear, 0, VectorMode::None));
    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
        qp_clear_sum, 0, VectorMode::None));
    for (uint32_t tile = 0; tile < SKV4_TILES; ++tile) {
        copy_tile_to_dst_init_short(SKV4_CB_QUERY_TILES);
        copy_tile(SKV4_CB_QUERY_TILES, tile, 0);
        QP_FIRST_POINT(C_FIRST_COPY_ISSUED, tile)
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
            qp_square_accumulate, 0, VectorMode::None));
        QP_FIRST_POINT(C_FIRST_SQUARE_RETURNED, tile)
    }
    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
        qp_norm_reduce, 1, VectorMode::None));
    sqrt_tile_init();
    sqrt_tile(1);
    binop_with_scalar_tile_init();
    mul_unary_tile(1, get_compile_time_arg_val(SKV4_ARG_QP_CT_LAMBDA_BITS));
    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
        qp_norm_reduce, 2, VectorMode::None));
    tile_regs_commit(); tile_regs_wait();
    pack_tile(1, SKV4_CB_NORM_TILE);
    pack_tile(2, SKV4_CB_NORM_TILE);
    tile_regs_release();
    cb_push_back(SKV4_CB_NORM_TILE, 2);
    QP_END(C_NORM)
    QP_BEGIN(C_PRODUCT)
    cb_wait_front(SKV4_CB_SCALE_TILES, SKV4_TILES);

    pack_reconfig_data_format(SKV4_CB_PRODUCT_TILES);
    for (uint32_t tile = 0; tile < SKV4_TILES; ++tile) {
        cb_reserve_back(SKV4_CB_PRODUCT_TILES, 1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short_with_dt(SKV4_CB_QUERY_TILES, SKV4_CB_QUERY_TILES);
        copy_tile(SKV4_CB_QUERY_TILES, tile, 0);
        copy_tile_to_dst_init_short_with_dt(SKV4_CB_QUERY_TILES, SKV4_CB_SCALE_TILES);
        copy_tile(SKV4_CB_SCALE_TILES, tile, 1);
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
            qp_round_product, 0, VectorMode::None));
        tile_regs_commit(); tile_regs_wait();
        pack_tile(0, SKV4_CB_PRODUCT_TILES);
        tile_regs_release();
        cb_push_back(SKV4_CB_PRODUCT_TILES, 1);
        copy_tile_to_dst_init_short_with_dt(SKV4_CB_SCALE_TILES, SKV4_CB_QUERY_TILES);
    }
    QP_END(C_PRODUCT)
    QP_BEGIN(C_RELEASE)
    cb_pop_front(SKV4_CB_QUERY_TILES, SKV4_TILES);
    cb_pop_front(SKV4_CB_SCALE_TILES, SKV4_TILES);
    QP_END(C_RELEASE)
    QP_DUMP(C_SETUP)
    QP_DUMP(C_WAIT)
    QP_DUMP(C_NORM)
    QP_DUMP(C_PRODUCT)
    QP_DUMP(C_RELEASE)
    QP_DUMP_POINT(C_FIRST_COPY_ISSUED)
    QP_DUMP_POINT(C_FIRST_SQUARE_RETURNED)
}
"""
)

WRITER = (
    _LOCAL_ZEROS
    + r"""
// Divide finite FP32 by an exact power of two, including gradual underflow.
inline uint32_t downscale(uint32_t bits, uint32_t shift) {
    const uint32_t exp = (bits >> 23) & 255, sign = bits & 0x80000000u;
    if (exp == 255 || (bits & 0x7fffffffu) == 0) return bits;
    if (exp > shift) return bits - (shift << 23);
    const uint32_t m = (bits & 0x7fffffu) | (exp ? 0x800000u : 0);
    const uint32_t n = exp ? shift + 1 - exp : shift;
    const uint32_t floor = m >> n, lost = m & ((1u << n) - 1);
    const uint32_t half = 1u << (n - 1);
    return sign | (floor + (lost > half || (lost == half && (floor & 1))));
}
inline uint16_t bf16(uint32_t bits) {
    if ((bits & 0x7fffffffu) > 0x7f800000u) return uint16_t((bits >> 16) | 64u);
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}
template<uint32_t shift>
inline uint16_t times_pow2(uint16_t bits) {
    const uint32_t sign = bits & 0x8000u, exp = (bits >> 7) & 255;
    if (exp == 255) return bits;
    if (exp) return uint16_t(sign | (exp + shift >= 255 ? 0x7f80u : bits + (shift << 7)));
    uint32_t m = (bits & 127u) << shift, e = 1;
    if (m < 128) return uint16_t(sign | m);
    while (m >= 256) { m >>= 1; ++e; }
    return uint16_t(sign | (e << 7) | (m & 127u));
}
// The SFPU can overflow or flush the sum of squares before sqrt even
// when the requested scaled norm is finite. Only rescan those heads.
__attribute__((noinline,noclone))
uint32_t rescaled_norm(const uint16_t* row, uint32_t lambda_bits) {
    uint32_t peak = 0;
    for (uint32_t c = 0; c < SKV4_DIM; ++c) {
        const uint32_t mag = row[c] & 0x7fffu;
        if (mag > peak) peak = mag;
    }
    if (!peak) return 0;
    // Keep both the power of two and its reciprocal normal. The largest
    // scaled component lies in [1/128, 4) including BF16 subnormals.
    uint32_t e = peak >> 7;
    if (!e) e = 1;
    if (e == 254) e = 253;
    union Word { uint32_t u; float f; };
    const Word unit{e << 23}, scale{(254 - e) << 23}, lam{lambda_bits};
    float sum = 0.f;
    for (uint32_t c = 0; c < SKV4_DIM; ++c) {
        const Word v{uint32_t(row[c]) << 16};
        const float x = v.f * scale.f;
        sum += x * x;
    }
    Word out;
    out.f = sum;
    out.u = 0x5f3759dfu - (out.u >> 1);
    float y = out.f;
    for (uint32_t i = 0; i < 4; ++i)
        y = y * (1.5f - 0.5f * sum * y * y);
    const float norm = sum * y;
    // For large rows fold the exponent into lambda before restoring
    // the norm, which by itself can exceed FP32_MAX.
    out.f = e >= 127 ? norm * (unit.f * lam.f) : (norm * unit.f) * lam.f;
    return out.u;
}
// Opposite finite BF16 terms can overflow separate partial sums. Accumulate
// in units of 2^-133 with 16-bit exponent buckets before converting to FP32.
// A bucket including its carry fits int32: D <= 256 and 256*(255<<15)
// leaves more than 2^16 of headroom.
__attribute__((noinline,noclone))
uint32_t recovered_sum(const uint16_t* row) {
    static_assert(SKV4_DIM <= 256);
    int32_t part[17] = {};
    for (uint32_t c = 0; c < SKV4_DIM; ++c) {
        const uint32_t x = row[c], e = (x >> 7) & 255;
        const uint32_t shift = e ? e - 1 : 0;
        const int32_t v = int32_t(((x & 127) | (e ? 128 : 0)) << (shift & 15));
        part[shift >> 4] += (x & 0x8000u) ? -v : v;
    }
    // Balance the digits first so cancellation takes place in integers.
    for (uint32_t i = 0; i < 16; ++i) {
        const int32_t carry = (part[i] + 32768) >> 16;
        part[i] -= carry * 65536;
        part[i + 1] += carry;
    }
    float sum = 0.f;
    for (int i = 16; i >= 0; --i)
        sum = sum * 65536.f + float(part[i]) * 0x1p-133f;
    union { float f; uint32_t u; } result{sum};
    return result.u;
}
inline bool overflow_product(uint32_t product) {
    return (product >> 16) == 0x7f00u && uint16_t(product) != 0;
}
inline uint32_t tile_offset(uint32_t row, uint32_t col) {
    return (row / 16 * 2 + col / 16) * 256 + (row % 16) * 16 + col % 16;
}
__attribute__((noinline,noclone))
void exceptional_scaled_query(uint32_t product, uint16_t& q15, uint16_t& upper,
                              uint16_t& lower) {
    if (overflow_product(product)) {
        // The lower operand is normal or infinite, so power-of-two scaling
        // after BF16 rounding is exact up to the final overflow boundary.
        lower = uint16_t(product);
        upper = times_pow2<4>(lower);
        q15 = times_pow2<6>(lower);
        return;
    }
    q15 = times_pow2<4>(bf16(downscale(product, 6)));
    lower = bf16(downscale(product, 8));
    upper = times_pow2<4>(lower);
}
inline void scaled_query(uint32_t product, uint16_t& q15, uint16_t& upper,
                         uint16_t& lower) {
    const uint32_t magnitude = product & 0x7fffffffu;
    if (magnitude >= 0x04800000u && magnitude < 0x7f800000u
            && (product & 0xffffu) == 0) {
        const uint16_t base = product >> 16;
        q15 = base - (2u << 7);
        upper = base - (4u << 7);
        lower = base - (8u << 7);
    } else {
        // Includes subnormals, BF16 overflow boundaries, signed zero and NaN.
        // This branch is required numerical coverage, not a legacy-path gate.
        exceptional_scaled_query(product, q15, upper, lower);
    }
}
inline uint16_t lower_query(uint32_t product) {
    const uint32_t magnitude = product & 0x7fffffffu;
    if (magnitude >= 0x04800000u && magnitude < 0x7f800000u
            && (product & 0xffffu) == 0)
        return uint16_t((product >> 16) - (8u << 7));
    if (overflow_product(product)) return uint16_t(product);
    return bf16(downscale(product, 8));
}
"""
    + ENTRY
    + r"""
    QP_BEGIN(W_SETUP)
    const uint32_t worker = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_WORKER);
    constexpr auto ca = TensorAccessorArgs<SKV4_ARG_QP_CT_ACCESSORS>();
    constexpr auto fa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr auto na = TensorAccessorArgs<fa.next_compile_time_args_offset()>();
    constexpr auto pa = TensorAccessorArgs<na.next_compile_time_args_offset()>();
    constexpr auto ma = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto ra = TensorAccessorArgs<ma.next_compile_time_args_offset()>();
    const uint32_t consumers = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_CONSUMER_COUNT);
    const uint32_t page_bytes = consumers ? 256 : 2048;
    const auto coarse = TensorAccessor(ca, get_arg_val<uint32_t>(SKV4_ARG_QP_RT_COARSE), page_bytes);
    const auto fine = TensorAccessor(fa, get_arg_val<uint32_t>(SKV4_ARG_QP_RT_FINE), 2048);
    const auto norm = TensorAccessor(na, get_arg_val<uint32_t>(SKV4_ARG_QP_RT_NORM), 64);
    const auto stage15 = TensorAccessor(pa, get_arg_val<uint32_t>(SKV4_ARG_QP_RT_STAGE15), 2048);
    const auto matrix = TensorAccessor(ma, get_arg_val<uint32_t>(SKV4_ARG_QP_RT_MATRIX), 2048);
    const auto compact = TensorAccessor(ra, get_arg_val<uint32_t>(SKV4_ARG_QP_RT_COMPACT), 2 * SKV4_QP_DIM);
    const uint32_t group = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_GROUP);
    // Initialize all five packets and the 64-byte norm while waiting for Q.
    cb_reserve_back(SKV4_CB_OUTPUT_SCRATCH, 1);
    const uint32_t scratch = get_write_ptr(SKV4_CB_OUTPUT_SCRATCH);
    qp_clear<SKV4_QP_SCRATCH_BYTES>(scratch);
    QP_END(W_SETUP)
    QP_BEGIN(W_WAIT_RAW)
    if (worker == 0) {
        cb_wait_front(SKV4_CB_RAW_QUERY, 1);
        // Raw-only outputs must not depend on later-stage product tiles.
        for (uint32_t peer = 0; peer+1 < SKV4_QP_WRITERS; ++peer) {
            const uint32_t x = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_PEERS + peer * 2);
            const uint32_t y = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_PEERS + peer * 2 + 1);
            noc_async_write(get_read_ptr(SKV4_CB_RAW_QUERY),
                            get_noc_addr(x, y, get_read_ptr(SKV4_CB_RAW_QUERY)), 2048);
        }
        noc_async_write_barrier();
        for (uint32_t peer = 0; peer+1 < SKV4_QP_WRITERS; ++peer) {
            const uint32_t x = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_PEERS + peer * 2);
            const uint32_t y = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_PEERS + peer * 2 + 1);
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(SKV4_QP_SEM_RAW_READY)), 1);
        }
    } else {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            get_semaphore(SKV4_QP_SEM_RAW_READY)), 1);
        __sync_synchronize();
    }
    QP_END(W_WAIT_RAW)
    QP_BEGIN(W_EARLY_LAYOUT)
    // Drain scratch zero-fill before touching either early or late packets.
    noc_async_read_barrier();
    auto cq = reinterpret_cast<uint16_t*>(scratch);
    auto nq = reinterpret_cast<uint32_t*>(scratch + 5 * SKV4_QP_PACKET_BYTES);
    auto raw = reinterpret_cast<const uint16_t*>(get_read_ptr(SKV4_CB_RAW_QUERY));
    for (uint32_t c = 0; c < SKV4_DIM / SKV4_QP_WRITERS; ++c) {
        const uint32_t src = worker * (SKV4_DIM / SKV4_QP_WRITERS) + c;
        const uint32_t column = SKV4_QP_COARSE_SOURCE[src];
        const uint32_t off = consumers ? ((c / 16) * 64 + c % 16) : SKV4_QP_PRODUCT_OFFSET[c];
        #pragma GCC unroll 4
        for (uint32_t h = 0; h < 4; ++h)
            cq[off + h * 16] = raw[h * 256 + column];
    }
    QP_END(W_EARLY_LAYOUT)
    QP_BEGIN(W_WAIT_NORM)
    if (worker == 0) {
        cb_wait_front(SKV4_CB_NORM_TILE, 2);
        auto norms = reinterpret_cast<const uint32_t*>(get_read_ptr(SKV4_CB_NORM_TILE));
        const uint32_t lam = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_LAMBDA_BITS) & 0x7fffffffu;
        for (uint32_t h = 0; h < 4; ++h) {
            const uint32_t n = norms[tile_offset(h, 0)];
            // Up to 256 squared terms below 2^-126 may have flushed to
            // zero. Above ||Q|| = 2^-51 their relative effect is < 2^-16.
            nq[h] = !lam ? 0 : (n >= 0x7f800000u || !n || n + (51u << 23) < lam)
                ? rescaled_norm(raw + h * 256, lam) : n;
            const uint32_t sum = norms[1024 + tile_offset(h, 0)];
            nq[SKV4_QUERY_SUM_WORD_OFFSET + h] = (sum & 0x7fffffffu) >= 0x7f800000u
                ? recovered_sum(raw + h * 256) : sum;
        }
    }
    QP_END(W_WAIT_NORM)
    QP_BEGIN(W_EARLY_PUBLISH)
    __sync_synchronize();
    for (uint32_t tile = 0; tile < SKV4_TILES / SKV4_QP_WRITERS; ++tile) {
        const uint32_t dest = worker * (SKV4_TILES / SKV4_QP_WRITERS) + tile;
        noc_async_write(scratch + tile * page_bytes, coarse.get_noc_addr(dest), page_bytes);
    }
    if (worker == 0) noc_async_write(scratch + 5 * SKV4_QP_PACKET_BYTES, norm.get_noc_addr(0), 64);
    noc_async_write_barrier();
    QP_END(W_EARLY_PUBLISH)
    QP_BEGIN(W_EARLY_JOIN)
    if (consumers != 0) {
        if (worker == 0) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                get_semaphore(SKV4_QP_SEM_EARLY_WRITER_DONE)), SKV4_QP_WRITERS - 1);
            for (uint32_t i = 0; i < consumers; ++i) {
                const uint32_t x = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_CONSUMERS + 2 * i);
                const uint32_t y = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_CONSUMERS + 2 * i + 1);
                noc_semaphore_inc(get_noc_addr(x, y,
                    get_semaphore(get_compile_time_arg_val(SKV4_ARG_QP_CT_CONSUMER_READY_SEMAPHORE))), 1);
            }
        } else {
            noc_semaphore_inc(get_noc_addr(
                get_arg_val<uint32_t>(SKV4_ARG_QP_RT_OWNER_X),
                get_arg_val<uint32_t>(SKV4_ARG_QP_RT_OWNER_Y),
                get_semaphore(SKV4_QP_SEM_EARLY_WRITER_DONE)), 1);
        }
    }
    QP_END(W_EARLY_JOIN)
    QP_BEGIN(W_WAIT_PRODUCT)
    if (worker == 0) {
        cb_wait_front(SKV4_CB_PRODUCT_TILES, SKV4_TILES);
        // All peers own uniformly allocated common CBs. Copy bulk inputs once;
        // readiness is sent only AFTER the write barrier. No helper reads live
        // owner CBs, so owner release needs no delayed acknowledgement.
        for (uint32_t peer = 0; peer+1 < SKV4_QP_WRITERS; ++peer) {
            const uint32_t x = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_PEERS + peer * 2);
            const uint32_t y = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_PEERS + peer * 2 + 1);
            noc_async_write(get_read_ptr(SKV4_CB_PRODUCT_TILES),
                            get_noc_addr(x, y, get_read_ptr(SKV4_CB_PRODUCT_TILES)), SKV4_TILES * 4096);
        }
        noc_async_write_barrier();
        for (uint32_t peer = 0; peer+1 < SKV4_QP_WRITERS; ++peer) {
            const uint32_t x = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_PEERS + peer * 2);
            const uint32_t y = get_arg_val<uint32_t>(SKV4_ARG_QP_RT_PEERS + peer * 2 + 1);
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(SKV4_QP_SEM_OPERANDS_READY)), 1);
        }
    } else {
        auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            get_semaphore(SKV4_QP_SEM_OPERANDS_READY));
        noc_semaphore_wait(ready, 1);
        // The semaphore is initialized by each program launch, not reset here
        // after the owner could have notified us (that would lose readiness).
        __sync_synchronize();
    }
    QP_END(W_WAIT_PRODUCT)
    QP_BEGIN(W_ZERO)
    noc_async_read_barrier();
    QP_END(W_ZERO)
    QP_BEGIN(W_LAYOUT)
    auto fq = reinterpret_cast<uint16_t*>(scratch + SKV4_QP_PACKET_BYTES);
    auto pq = reinterpret_cast<uint16_t*>(scratch + 2 * SKV4_QP_PACKET_BYTES);
    auto mu = reinterpret_cast<uint16_t*>(scratch + 3 * SKV4_QP_PACKET_BYTES);
    auto ml = reinterpret_cast<uint16_t*>(scratch + 4 * SKV4_QP_PACKET_BYTES);
    auto products = reinterpret_cast<const uint32_t*>(get_read_ptr(SKV4_CB_PRODUCT_TILES));
    for (uint32_t h = 0; h < 4; ++h) {
        for (uint32_t c = 0; c < SKV4_QP_COLUMNS; ++c)
            fq[SKV4_QP_PRODUCT_OFFSET[c] + h * 16] =
                raw[h * 256 + SKV4_QP_FINE_SOURCE[worker * SKV4_QP_COLUMNS + c]];
        for (uint32_t i = 0; i < SKV4_QP_BOTH_COUNT[worker]; ++i) {
            const auto entry = SKV4_QP_BOTH_WORK[worker][i];
            const uint32_t row = h * 16;
            const uint32_t product = products[entry[0] + row];
            uint16_t q15, q16, q16upper;
            scaled_query(product, q15, q16upper, q16);
            const uint32_t off = entry[2] + row;
            pq[off] = q15;
            mu[off] = q16upper;
            ml[entry[3] + row] = q16;
        }
        for (uint32_t i = 0; i < SKV4_QP_COARSE_COUNT[worker]; ++i) {
            const auto entry = SKV4_QP_COARSE_WORK[worker][i];
            const uint32_t row = h * 16;
            uint16_t q15, q16, q16upper;
            scaled_query(products[entry[0] + row], q15, q16upper, q16);
            const uint32_t off = entry[2] + row;
            pq[off] = q15;
            mu[off] = q16upper;
        }
        for (uint32_t i = 0; i < SKV4_QP_MATRIX_COUNT[worker]; ++i) {
            const auto entry = SKV4_QP_MATRIX_WORK[worker][i];
            ml[entry[1] + h * 16] = lower_query(products[entry[0] + h * 16]);
        }
    }
    for (uint32_t h = worker; h < 4; h += SKV4_QP_WRITERS)
        noc_async_write(get_read_ptr(SKV4_CB_RAW_QUERY) + h * 512,
                        compact.get_noc_addr(group * 4 + h), 2 * SKV4_QP_DIM);
    QP_END(W_LAYOUT)
    QP_BEGIN(W_ISSUE)
    for (uint32_t tile = 0; tile < SKV4_QP_PACKET_BYTES / 2048; ++tile) {
        const uint32_t dest = worker * (SKV4_QP_PACKET_BYTES / 2048) + tile;
        noc_async_write(scratch + SKV4_QP_PACKET_BYTES + tile * 2048, fine.get_noc_addr(dest), 2048);
        constexpr uint32_t fold=SKV4_QP_FOLD;
        const uint32_t page=group/fold;
        auto publish=[&](uint32_t plane,uint64_t addr) {
            const uint32_t src=scratch+plane*SKV4_QP_PACKET_BYTES+tile*2048;
            if constexpr(fold==1) {
                noc_async_write(src,addr,2048);
            } else {
                addr+=(group%fold)*128;
                noc_async_write(src,addr,128);
                noc_async_write(src+512,addr+512,128);
            }
        };
        publish(2,stage15.get_noc_addr(page*8+dest));
        publish(3,matrix.get_noc_addr(page*16+dest));
        publish(4,matrix.get_noc_addr(page*16+8+dest));
    }
    QP_END(W_ISSUE)
    QP_BEGIN(W_BARRIER)
    noc_async_write_barrier();
    QP_END(W_BARRIER)
    QP_BEGIN(W_RELEASE)
    if (worker == 0) {
        cb_pop_front(SKV4_CB_RAW_QUERY, 1);
        cb_pop_front(SKV4_CB_NORM_TILE, 2);
        cb_pop_front(SKV4_CB_PRODUCT_TILES, SKV4_TILES);
    }
    QP_END(W_RELEASE)
    QP_DUMP(W_SETUP)
    QP_DUMP(W_WAIT_RAW)
    QP_DUMP(W_EARLY_LAYOUT)
    QP_DUMP(W_WAIT_NORM)
    QP_DUMP(W_EARLY_PUBLISH)
    QP_DUMP(W_EARLY_JOIN)
    QP_DUMP(W_WAIT_PRODUCT)
    QP_DUMP(W_ZERO)
    QP_DUMP(W_LAYOUT)
    QP_DUMP(W_ISSUE)
    QP_DUMP(W_BARRIER)
    QP_DUMP(W_RELEASE)
}
"""
)


def writer_offsets(coarse_order, fine_order, matrix_order):
    """FP32/BF16 element offsets for one canonical coordinate, head zero."""

    def physical(c):
        return (c // 32) * 1024 + ((c % 32) // 16) * 256 + c % 16

    tables = {"PRODUCT_OFFSET": tuple(physical(c) for c in range(256))}
    for name, order in (
        ("COARSE", coarse_order),
        ("FINE", fine_order),
        ("MATRIX", matrix_order),
    ):
        values = tuple(map(int, order))
        if sorted(values) != list(range(256)):
            raise ValueError(f"invalid {name} coordinate permutation")
        inverse = [0] * 256
        for dest, source in enumerate(values):
            inverse[source] = physical(dest)
        tables[name + "_DEST"] = tuple(inverse)
    return tables


def writer_worklists(tables, writers=abi.WRITERS_PER_GROUP):
    """Canonical coordinates touching each disjoint output-tile packet."""
    elements = abi.packet_bytes(writers) // 2
    return [
        tuple(
            c
            for c in range(256)
            if any(
                tables[name + "_DEST"][c] // elements == worker
                for name in ("COARSE", "MATRIX")
            )
        )
        for worker in range(writers)
    ]


def writer_schedules(tables, head_dim=256, writers=abi.WRITERS_PER_GROUP):
    """Pre-resolve ownership, product offsets and packet-local destinations."""
    elements = abi.packet_bytes(writers) // 2
    schedules = {
        name: [[] for _ in range(writers)] for name in ("BOTH", "COARSE", "MATRIX")
    }
    for worker, coordinates in enumerate(writer_worklists(tables, writers)):
        for c in coordinates:
            if c >= head_dim:
                continue
            product = tables["PRODUCT_OFFSET"][c]
            cd, md = tables["COARSE_DEST"][c], tables["MATRIX_DEST"][c]
            coarse = cd // elements == worker
            matrix = md // elements == worker
            if coarse and matrix:
                schedules["BOTH"][worker].append(
                    (product, c, cd % elements, md % elements)
                )
            elif coarse:
                schedules["COARSE"][worker].append((product, c, cd % elements))
            else:
                schedules["MATRIX"][worker].append((product, md % elements))
    return schedules


def emit(
    *,
    role,
    coarse_order=(),
    fine_order=(),
    matrix_order=(),
    profile=False,
    head_dim=256,
    upper_order=None,
    page_rows=4,
    writers=abi.WRITERS_PER_GROUP,
    fold=1,
):
    """Emit a complete kernel from explicit ABI and static layout tables."""
    packet = abi.packet_bytes(writers)
    elements = packet // 2
    rt, ct = {
        "reader": (abi.READER_RT, abi.READER_CT),
        "compute": (None, abi.COMPUTE_CT),
        "writer": (abi.WRITER_RT, abi.WRITER_CT),
    }[role]
    prefix = (
        "#include <cstdint>\n"
        + TilePlan(head_dim).defines()
        + "#define SKV4_QP_DIM SKV4_DIM\n"
        + f"#define SKV4_QP_ROWS {page_rows}\n"
        + f"#define SKV4_QP_PROFILE {int(bool(profile))}\n"
        + f"#define SKV4_QP_SCRATCH_BYTES {5 * packet + 64}\n"
        + f"#define SKV4_QP_SCALE_FACES {abi.SCALE_FACES_PER_GROUP}\n"
        + f"#define SKV4_QP_SCALE_PAGE_BYTES {SCALE_PAGE_BYTES}\n"
        + f"#define SKV4_QP_PACKET_BYTES {packet}\n"
        + f"#define SKV4_QP_PACKET_ELEMENTS {elements}\n"
        + f"#define SKV4_QP_COLUMNS {256 // writers}\n"
        + f"#define SKV4_QP_WRITERS {writers}\n"
        + f"#define SKV4_QP_FOLD {fold}\n"
        + query_metadata_defines()
        + PROFILE_MACROS
        + cpp_defines(abi.QueryPrepareCB)
        + ct.cpp_defines("SKV4_ARG_QP_CT")
    )
    if rt is not None:
        prefix += rt.cpp_defines("SKV4_ARG_QP_RT")
    if role == "writer":
        tables = writer_offsets(coarse_order, fine_order, matrix_order)
        for name, values in tables.items():
            if name != "PRODUCT_OFFSET":
                continue
            prefix += (
                f"constexpr uint16_t SKV4_QP_{name}[256] = {{"
                + ",".join(map(str, values))
                + "};\n"
            )
        prefix += (
            "constexpr uint16_t SKV4_QP_COARSE_SOURCE[256] = {"
            + ",".join(
                map(str, map(int, coarse_order if upper_order is None else upper_order))
            )
            + "};\n"
        )
        prefix += (
            "constexpr uint16_t SKV4_QP_FINE_SOURCE[256] = {"
            + ",".join(map(str, map(int, fine_order)))
            + "};\n"
        )
        for sem in abi.QueryPrepareSemaphore:
            prefix += f"#define SKV4_QP_SEM_{sem.name} {int(sem)}\n"
        schedules = writer_schedules(tables, head_dim, writers)
        for name, fields in (("BOTH", 4), ("COARSE", 3), ("MATRIX", 2)):
            lists = schedules[name]
            prefix += f"constexpr uint16_t SKV4_QP_{name}_COUNT[SKV4_QP_WRITERS] = {{"
            prefix += ",".join(str(len(row)) for row in lists) + "};\n"
            width = max(1, max(map(len, lists)))
            prefix += f"constexpr uint16_t SKV4_QP_{name}_WORK[SKV4_QP_WRITERS][{width}][{fields}] = {{"
            prefix += ",".join(
                "{"
                + ",".join("{" + ",".join(map(str, entry)) + "}" for entry in row)
                + "}"
                for row in lists
            )
            prefix += "};\n"
    return prefix + {"reader": READER, "compute": COMPUTE, "writer": WRITER}[role]
