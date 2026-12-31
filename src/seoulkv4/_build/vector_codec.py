"""Blackhole SFPU codec for the native index. One UInt32 tile holds four K/V pairs."""

from enum import IntEnum

from seoulkv4._build.dm import BuildCB
from seoulkv4._kernels.common.cb_layout import cpp_defines


class CodecCB(IntEnum):
    PARAMETERS = 2
    INPUT = 3
    OUTPUT = 4
    READY = 5
    DONE = 6


def buffers(tt):
    return [
        (CodecCB.PARAMETERS, tt.uint32, 4096, 1),
        # With two input pages, staged TILE tensors intermittently lost a
        # 128-byte stripe of V in the third quartet on Blackhole v0.77.
        (CodecCB.INPUT, tt.uint32, 4096, 1),
        # Publish one quartet at a time. A second pending pair of pages
        # dropped the last 128 V bytes intermittently on Blackhole v0.77.
        (CodecCB.OUTPUT, tt.uint32, 4096, 2),
        (CodecCB.READY, tt.uint32, 64, 1),
        (CodecCB.DONE, tt.uint32, 64, 1),
    ]


# The prefix slot includes one extra line to mirror the remote byte offset.
STAGING_BYTES = 832
HEADER = cpp_defines(CodecCB)

ENCODE = (
    HEADER
    + f"#define CODEC_READER {int(BuildCB.SCRATCH)}\n"
    + f"#define CODEC_STAGING_BYTES {STAGING_BYTES}\n"
    + r"""
constexpr uint32_t dim = get_compile_time_arg_val(BUILD_CT_DIM);
constexpr uint32_t plane = dim/4;
constexpr uint32_t rows2 = get_compile_time_arg_val(BUILD_CT_P2)/plane;
constexpr uint32_t rows4 = get_compile_time_arg_val(BUILD_CT_P4)/(2*plane);
const uint32_t context = get_compile_time_arg_val(BUILD_CT_CONTEXT);
const uint32_t r0 = get_compile_time_arg_val(BUILD_CT_R0);
const uint32_t r1 = get_compile_time_arg_val(BUILD_CT_R1);
const uint32_t head = get_arg_val<uint32_t>(BUILD_RT_HEAD);
[[maybe_unused]] const uint32_t shard = get_arg_val<uint32_t>(BUILD_RT_SHARD);
const uint32_t first = get_arg_val<uint32_t>(BUILD_RT_FIRST);
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
// Address arrays are dense, with one interleaved destination per KV head.
constexpr uint32_t heads = get_compile_time_arg_val(BUILD_CT_N_KV);
static_assert(BUILD_RT_STATUS == BUILD_RT_NORMALIZED0 + heads);
const auto normalized = TensorAccessor(normalized0_args,
    get_arg_val<uint32_t>(BUILD_RT_NORMALIZED0 + head), 2*dim);
static_assert(BUILD_RT_RESIDUAL2 == BUILD_RT_PREFIX0 + heads);
constexpr uint32_t block = get_compile_time_arg_val(BUILD_CT_BLOCK_ROWS);
const auto prefix = TensorAccessor(prefix0_args,
    get_arg_val<uint32_t>(BUILD_RT_PREFIX0 + head), block*plane);
// Each RISC owns two disjoint slots and waits for its own writes.
uint32_t invalid = 0;
auto publish = [&](uint32_t start, uint32_t output, uint32_t begin, uint32_t count) {
    for (uint32_t j = begin; j < count; ++j) {
        const uint32_t i = start + j;
        const uint32_t offset = (i%block)*plane;
        const uint32_t row_base = base + j*CODEC_STAGING_BYTES + 64;
        const uint32_t top_addr = row_base - 64 + offset%64;
        auto top = reinterpret_cast<tt_l1_ptr uint8_t*>(top_addr);
        auto mid = reinterpret_cast<tt_l1_ptr uint8_t*>(row_base + 64);
        auto low = reinterpret_cast<tt_l1_ptr uint16_t*>(row_base + 128);
        auto record = reinterpret_cast<tt_l1_ptr uint32_t*>(row_base + 256);
        auto out = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(output + j*1024);
        uint32_t bad_key = 0;
        #pragma GCC unroll 4
        for (uint32_t g = 0; g < plane; ++g) {
            const uint32_t k = out[2*g], v = out[128 + 2*g], code = out[2*g+1];
            record[g] = v;
            top[g] = code >> 24;
            mid[g] = code >> 16;
            low[g] = code;
            // Magnitude 127 is reserved for invalid (non-finite) input.
            bad_key |= (k & 0x7f7f7f7fu) + 0x01010101u;
            invalid |= (v & 0x7f7f7f7fu) + 0x01010101u;
        }
        invalid |= bad_key;
        const uint32_t row = head * context + start + j;
        noc_async_write(row_base + 64, residual2.get_noc_addr(row/rows2) + (row%rows2)*plane, plane);
        noc_async_write(row_base + 128, residual4.get_noc_addr(row/rows4) + (row%rows4)*2*plane, 2*plane);
        // Adjacent workers may own consecutive rows. Write only this half
        // of the page, never a read/modify/write spanning both owners.
        noc_async_write(row_base + 256, kv8.get_noc_addr(row/2) + (row%2)*dim, dim);
        const uint32_t dense = context - r1 + r0;
        const uint32_t pairs = dense ? (dense + 1)/2 : 1;
        if (i < r0 || i >= r1) {
            #pragma GCC unroll 4
            for (uint32_t g = 0; g < plane; ++g) record[plane+g] = out[2*g];
            const uint32_t pos = i < r0 ? i : r0 + i - r1;
            noc_async_write(row_base + 256 + dim,
                dense_k.get_noc_addr(head*pairs + pos/2) + (pos%2)*dim, dim);
        }
        if (i == context-1 && dense < pairs*2) {
            noc_async_write(MEM_ZEROS_BASE, dense_k.get_noc_addr(head*pairs + dense/2)
                + (dense%2)*dim, (2*pairs-dense)*dim);
        }
        if (i >= r0 && i < r1) {
            noc_async_write(top_addr, prefix.get_noc_addr(i/block - r0/block) + offset, plane);
            // Deferred validation must never feed a NaN to Lloyd selection.
            static_assert(MEM_ZEROS_SIZE >= 512);
            uint32_t src = output + 4096 + j*512;
            if (bad_key & 0x80808080u) {
                src = MEM_ZEROS_BASE;
            } else if (!*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + 2048)) {
                // Only an overflowing squared norm gives a finite key a zero
                // reciprocal. Reuse this RISC's private row until its write
                // barrier. A 70-bit shift keeps the sum finite for D <= 256.
                noc_async_read(keys.get_noc_addr(row), src, 2*dim);
                noc_async_read_barrier();
                auto raw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
                float sum = 0.f;
                for (uint32_t c = 0; c < dim; ++c) {
                    const float x = from_bf16(raw[c]) * 0x1p-70f;
                    sum += x * x;
                }
                const float factor = invnorm(sum);
                for (uint32_t c = 0; c < dim; ++c)
                    raw[c] = to_bf16((from_bf16(raw[c]) * 0x1p-70f) * factor);
                __sync_synchronize();
            }
            noc_async_write(src, normalized.get_noc_addr(i-r0), 2*dim);
        }
    }
    noc_async_write_barrier();
};
#if BUILD_SCRATCH == CODEC_READER
noc_async_read(scales.get_noc_addr(head), base, 1024);
noc_async_read_barrier();
auto scale = reinterpret_cast<volatile tt_l1_ptr float*>(base);
cb_reserve_back(SKV4_CB_PARAMETERS, 1);
auto params = reinterpret_cast<volatile tt_l1_ptr float*>(get_write_ptr(SKV4_CB_PARAMETERS));
for (uint32_t d = 0; d < 256; ++d) {
    // Lane g consumes coordinates 4*g + {0,1,2,3}. SFPU vector addresses
    // alternate even and odd columns of the same four 16-word face rows.
    const uint32_t g = d / 4;
    const uint32_t pos = (g / 32) * 128 + ((g % 32) / 8) * 16 + 2 * (g % 8)
                       + 64 * ((d / 2) % 2) + d % 2;
    const float a = scale[d];
    // Work in half units. The shifted value and all 257 bin boundaries
    // then fit in FP32 for every finite BF16 key, including BF16_MAX.
    const float step = a / 256.f;
    params[pos] = a * 0.5f;
    params[256 + pos] = step;
    params[512 + pos] = 1.f / step;
}
cb_push_back(SKV4_CB_PARAMETERS, 1);

// The reader can stage the following quartet before publishing the
// second half of the current output. Only BRISC owns the output CB.
auto complete = [&](uint32_t start) {
    cb_wait_front(SKV4_CB_READY, 1);
    const uint32_t packed = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_READY));
    const uint32_t count = last - start < 4 ? last - start : 4;
    publish(start, packed, 2, count);
    cb_pop_front(SKV4_CB_READY, 1);
    cb_reserve_back(SKV4_CB_DONE, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_DONE)) = invalid;
    cb_push_back(SKV4_CB_DONE, 1);
};
uint32_t previous = first;
for (uint32_t start = first; start < last; start += 4) {
    const uint32_t count = last - start < 4 ? last - start : 4;
    cb_reserve_back(SKV4_CB_INPUT, 1);
    const uint32_t ptr = get_write_ptr(SKV4_CB_INPUT);
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t row = head * context + start + j;
        noc_async_read(keys.get_noc_addr(row), ptr + j*1024, 2*dim);
        noc_async_read(values.get_noc_addr(row), ptr + j*1024 + 512, 2*dim);
        if constexpr (dim < 256) {
            // The one-page input CB reuses the same four slots. Only
            // live columns are replaced after this initial fill.
            if (start == first) {
                constexpr uint32_t tail = 512 - 2*dim;
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), ptr + j*1024 + 2*dim, tail);
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), ptr + j*1024 + 512 + 2*dim, tail);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(SKV4_CB_INPUT, 1);
    if (start != first) complete(previous);
    previous = start;
}
if (first < last) complete(previous);
#else
// Padding belongs only to the first shard. Each live token is written
// by its owner, even when a page straddles two workers.
if (!first) {
    if (r0 % block)
        noc_async_write(MEM_ZEROS_BASE, prefix.get_noc_addr(0), (r0%block)*plane);
    if (r1 % block) {
        const uint32_t tail = (r1%block)*plane;
        noc_async_write(MEM_ZEROS_BASE + tail%64,
                        prefix.get_noc_addr(r1/block-r0/block) + tail, block*plane-tail);
    }
}
for (uint32_t start = first; start < last; start += 4) {
    const uint32_t count = last - start < 2 ? last - start : 2;
    cb_wait_front(SKV4_CB_OUTPUT, 2);
    const uint32_t output = get_read_ptr(SKV4_CB_OUTPUT);
    cb_reserve_back(SKV4_CB_READY, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_READY)) = output;
    cb_push_back(SKV4_CB_READY, 1);
    publish(start, output, 0, count);
    // No output page may be reused until both NoC writes have drained.
    cb_wait_front(SKV4_CB_DONE, 1);
    invalid |= *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_DONE));
    cb_pop_front(SKV4_CB_DONE, 1);
    cb_pop_front(SKV4_CB_OUTPUT, 2);
}
auto flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
flags[0] = (invalid & 0x80808080u) != 0;
const uint32_t packet = head * get_compile_time_arg_val(BUILD_CT_SHARDS) + shard;
noc_async_write(base, status.get_noc_addr(packet), 64);
noc_async_write_barrier();
#endif
"""
)

COMPUTE = (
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
[[gnu::always_inline]] inline sfpi::vUInt load_word(uint32_t offset) {
    return sfpi::dst_reg[offset].mode<sfpi::DataLayout::U32>();
}

[[gnu::always_inline]] inline sfpi::vUInt byte8(sfpi::vUInt raw) {
    sfpi::vUInt a = raw & 0x7fffu;
    sfpi::vUInt q = sfpi::shft(a, -4) - 960u;
    q += sfpi::shft((a & 15u) + 7u + (q & 1u), -4);
    v_if (a < 0x3c80u) { q = 0; }
    v_elseif (a >= 0x7f80u) { q = 127; }
    v_elseif (a >= 0x43e0u) { q = 126; } v_endif;
    return q | (sfpi::shft(raw, -8) & 128u);
}

[[gnu::always_inline]] inline sfpi::vUInt fp8_pair(sfpi::vUInt x) {
    return byte8(x) | sfpi::shft(byte8(sfpi::shft(x, -16)), 8);
}

[[gnu::always_inline]] inline sfpi::vUInt quantize(sfpi::vUInt bits, uint32_t offset) {
    const auto half_scale = sfpi::as<sfpi::vFloat>(load_word(32 + offset));
    const auto step = sfpi::as<sfpi::vFloat>(load_word(40 + offset));
    const auto inv = sfpi::as<sfpi::vFloat>(load_word(48 + offset));
    const sfpi::vFloat shifted = sfpi::as<sfpi::vFloat>(bits) * 0.5f + half_scale;
    // At 2^23 an FP32 ulp is one. Find the nearest integer and correct
    // against its actual boundary. BF16 scale * 8-bit integer is exact.
    sfpi::vFloat biased = shifted * inv + 8388608.f;
    sfpi::vFloat nearest = biased - 8388608.f;
    sfpi::vUInt code = sfpi::as<sfpi::vUInt>(biased) & 511u;
    v_if (shifted < nearest * step) { code = code - 1u; } v_endif;
    v_if (code >= 256u) { code = 255; } v_endif;
    return code;
}

[[gnu::always_inline]] inline sfpi::vUInt codes(sfpi::vUInt raw, uint32_t offset) {
    return quantize(sfpi::shft(raw, 16), offset) |
           sfpi::shft(quantize(raw & 0xffff0000u, offset + 1), 8);
}

[[gnu::always_inline]] inline sfpi::vUInt pairs(sfpi::vUInt x) {
    return (x & 3u) | (sfpi::shft(x, -6) & 12u) |
           (sfpi::shft(x, -12) & 48u) | (sfpi::shft(x, -18) & 192u);
}

[[gnu::always_inline]] inline sfpi::vFloat inverse_norm(sfpi::vFloat sum) {
    const sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(sum);
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vUInt(0x5f3759dfu) - sfpi::shft(bits, -1));
    for (uint32_t i = 0; i < 4; ++i) {
        y = y * (1.5f - 0.5f * sum * y * y);
    }
    v_if (sum < 1e-9f * 1e-9f) { y = 1.f / 1e-9f; }
    v_elseif (bits >= 0x7f800000u) { y = 0.f; } v_endif;
    return y;
}

[[gnu::always_inline]] inline sfpi::vUInt rounded(sfpi::vFloat x) {
    const sfpi::vUInt u = sfpi::as<sfpi::vUInt>(x);
    return (u + 0x7fffu + (sfpi::shft(u, -16) & 1u)) & 0xffff0000u;
}

[[gnu::noinline, gnu::noclone]] void ordered_squares() {
    // After quantization Dst tile 1 is scratch. Each eight-lane subvector
    // owns one key. Rotate the accumulator after each four coordinates so
    // lane zero visits all 256 in the same order as the scalar reference.
    #pragma GCC unroll 4
    for (uint32_t j = 0; j < 2*((SKV4_TILES+3)/4); ++j) {
        sfpi::vUInt a = load_word(j), b = load_word(8+j);
        sfpi::vUInt c = load_word(16+j), d = load_word(24+j);
        sfpi::subvec_transp(a, b, c, d);
        const uint32_t base = 32 + 8*(j/2) + j%2;
        sfpi::dst_reg[base].mode<sfpi::DataLayout::U32>() = a;
        sfpi::dst_reg[base+2].mode<sfpi::DataLayout::U32>() = b;
        sfpi::dst_reg[base+4].mode<sfpi::DataLayout::U32>() = c;
        sfpi::dst_reg[base+6].mode<sfpi::DataLayout::U32>() = d;
    }
    #pragma GCC unroll 4
    for (uint32_t i = 0; i < 2*SKV4_TILES; ++i) {
        auto raw = load_word(32+i);
        sfpi::vFloat x = sfpi::as<sfpi::vFloat>(sfpi::shft(raw, 16));
        sfpi::vFloat y = sfpi::as<sfpi::vFloat>(raw & 0xffff0000u);
        sfpi::dst_reg[96+2*i] = x*x;
        sfpi::dst_reg[97+2*i] = y*y;
    }
    sfpi::vFloat sum = 0.f;
    for (uint32_t row = 0; row < SKV4_TILES; ++row) {
        sfpi::vFloat x0 = sfpi::dst_reg[96+4*row];
        sfpi::vFloat x1 = sfpi::dst_reg[97+4*row];
        sfpi::vFloat x2 = sfpi::dst_reg[98+4*row];
        sfpi::vFloat x3 = sfpi::dst_reg[99+4*row];
        #pragma GCC unroll 8
        for (uint32_t g = 0; g < 8; ++g) {
            sum = sum + x0;
            sum = sum + x1;
            sum = sum + x2;
            sum = sum + x3;
            sum = sfpi::subvec_shflror1(sum);
        }
    }
    sfpi::dst_reg[32] = sum;
}

[[gnu::noinline, gnu::noclone]] void normalize_keys() {
    sfpi::vFloat scale = inverse_norm(sfpi::dst_reg[32]);
    v_if ((sfpi::vConstTileId & 15) != 0) { scale = 0.f; } v_endif;
    sfpi::vFloat next = scale;
    #pragma GCC unroll 7
    for (uint32_t i = 0; i < 7; ++i) {
        next = sfpi::subvec_shflror1(next);
        scale = scale + next;
    }
    sfpi::dst_reg[32] = scale;
    sfpi::dst_reg[33] = scale;
    sfpi::dst_reg[34] = scale;
    sfpi::dst_reg[35] = scale;
    sfpi::vFloat a = sfpi::dst_reg[32], b = sfpi::dst_reg[33];
    sfpi::vFloat c = sfpi::dst_reg[34], d = sfpi::dst_reg[35];
    sfpi::subvec_transp(a, b, c, d);
    sfpi::dst_reg[32] = a;
    sfpi::dst_reg[33] = b;
    sfpi::dst_reg[34] = c;
    sfpi::dst_reg[35] = d;
    for (uint32_t row = 0; row < 4; ++row) {
        sfpi::vFloat factor = sfpi::dst_reg[32 + row];
        // The four normalized rows occupy the first half of the output
        // tile. Keep the reciprocal at the matching offset in its spare half.
        sfpi::dst_reg[112 + 4*row].mode<sfpi::DataLayout::F32>() = factor;
        #pragma GCC unroll 4
        for (uint32_t j = 0; j < 2*((SKV4_TILES+3)/4); ++j) {
            auto raw = load_word(8*row + j);
            sfpi::vFloat x = sfpi::as<sfpi::vFloat>(sfpi::shft(raw, 16));
            sfpi::vFloat y = sfpi::as<sfpi::vFloat>(raw & 0xffff0000u);
            // The reciprocal is nonnegative. SFPMUL canonicalizes negative
            // zero, so restore both signs from the original packed BF16s.
            sfpi::dst_reg[96 + 4*row + j].mode<sfpi::DataLayout::U32>() =
                sfpi::shft(rounded(x * factor), -16) | rounded(y * factor) | (raw & 0x80008000u);
        }
    }
}

// A retrieval-only quartet needs the finite-input check, but no FP8 K.
// Adding 0x80 sets the sign bit of a masked BF16 iff the exponent is
// all ones. Each 16-bit sum fits independently. Preserve the writer's
// existing invalid marker for either sign and every NaN payload.
inline sfpi::vUInt check_key(sfpi::vUInt a, sfpi::vUInt b) {
    sfpi::vUInt x = (a & 0x7fff7fffu) + 0x00800080u;
    sfpi::vUInt y = (b & 0x7fff7fffu) + 0x00800080u;
    sfpi::vUInt marker = 0u;
    v_if (((x | y) & 0x80008000u) != 0u) { marker = 127u; } v_endif;
    return marker;
}

inline void encode_rows(uint32_t dense) {
    for (uint32_t row = 0; row < 4; ++row) {
        for (uint32_t half = 0; half < (SKV4_TILES+3)/4; ++half) {
            const uint32_t i = 8*row + 2*half;
            sfpi::vUInt x = codes(load_word(i), 4*half) |
                            sfpi::shft(codes(load_word(i+1), 4*half+2), 16);
            sfpi::vUInt low = (x & 15u) | (sfpi::shft(x, -4) & 0xf0u) |
                (sfpi::shft(x, -8) & 0xf00u) | (sfpi::shft(x, -12) & 0xf000u);
            sfpi::dst_reg[64+i+1].mode<sfpi::DataLayout::U32>() = low |
                sfpi::shft(pairs(sfpi::shft(x, -4)), 16) |
                sfpi::shft(pairs(sfpi::shft(x, -6)), 24);
        }
    }
    for (uint32_t i = 0; i < 32; i += 2) {
        if ((i%4)*2 >= SKV4_TILES) continue;
        if (!dense && (i & 4u) == 0) {
            sfpi::dst_reg[64+i].mode<sfpi::DataLayout::U32>() =
                check_key(load_word(i), load_word(i+1));
        } else {
            sfpi::dst_reg[64+i].mode<sfpi::DataLayout::U32>() =
                fp8_pair(load_word(i)) | sfpi::shft(fp8_pair(load_word(i+1)), 16);
        }
    }
    ordered_squares();
    normalize_keys();
}
}
#endif

void kernel_main() {
    constexpr auto input = SKV4_CB_INPUT, output = SKV4_CB_OUTPUT;
    const uint32_t first = get_arg_val<uint32_t>(BUILD_RT_FIRST);
    const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
    compute_kernel_hw_startup(input, input, output);
    copy_tile_to_dst_init_short(input);
    MATH(SFPU_UNARY_INIT(unused));
    cb_wait_front(SKV4_CB_PARAMETERS, 1);
    for (uint32_t pos = first; pos < last; pos += 4) {
        cb_wait_front(input, 1);
        tile_regs_acquire();
        copy_tile(input, 0, 0);
        copy_tile(SKV4_CB_PARAMETERS, 0, 1);
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
            encode_rows, 0, VectorMode::None, pos < CODEC_R0 || pos+4 > CODEC_R1));
        tile_regs_commit();
        cb_pop_front(input, 1);
        cb_reserve_back(output, 2);
        tile_regs_wait();
        pack_tile(2, output);
        pack_tile(3, output);
        tile_regs_release();
        cb_push_back(output, 2);
    }
    cb_pop_front(SKV4_CB_PARAMETERS, 1);
}
"""
)
