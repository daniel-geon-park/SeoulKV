"""Ordered FP32 scatter-add and rescaling for shard-tagged leaf key rows."""

from enum import IntEnum

from seoulkv4._kernels.common.cb_layout import cpp_defines
from .dm import BuildCB


# Keep two bursts available while the current one is in Dst.
BURST = 4


class StreamCB(IntEnum):
    READER_KEYS = 2
    READER_TAGS = 3
    READER_OUTPUT = 4
    WRITER_KEYS = 5
    WRITER_TAGS = 6
    WRITER_OUTPUT = 7
    READER_ROWS = 8
    READER_TILES = 9
    WRITER_ROWS = 10
    WRITER_TILES = 11


def buffers(tt, paired, dim=256):
    # A RISC submits all eight quartets before waiting for results.
    # Provision all output pages to avoid a circular wait.
    cb = StreamCB
    for keys, tags, out, rows, tiles in (
        (cb.READER_KEYS, cb.READER_TAGS, cb.READER_OUTPUT, cb.READER_ROWS, cb.READER_TILES),
        (cb.WRITER_KEYS, cb.WRITER_TAGS, cb.WRITER_OUTPUT, cb.WRITER_ROWS, cb.WRITER_TILES),
    ):
        yield keys, tt.bfloat16, 2048, 2 * BURST
        yield tags, tt.uint32, 4096, 4
        yield out, tt.bfloat16, 2048, 8
        yield rows, tt.bfloat16, 2048, dim // 32
        yield tiles, tt.bfloat16, 2048, dim // 32
        if not paired:
            break


HEADER = (
    cpp_defines(StreamCB)
    + f"constexpr uint32_t burst = {BURST};\n"
    + r"""
constexpr uint32_t rebuild_tiles = 1u << 16;
constexpr uint32_t valid_row = 8, shard_end = 4, quartet_end = 1u << 31;
"""
)

DATAFLOW = (
    HEADER
    + f"""
constexpr bool writer = BUILD_SCRATCH == {int(BuildCB.WRITER_SCRATCH)};
"""
    + r"""
constexpr uint32_t input_cb = writer ? SKV4_CB_WRITER_KEYS : SKV4_CB_READER_KEYS;
constexpr uint32_t tag_cb = writer ? SKV4_CB_WRITER_TAGS : SKV4_CB_READER_TAGS;
constexpr uint32_t out_cb = writer ? SKV4_CB_WRITER_OUTPUT : SKV4_CB_READER_OUTPUT;
constexpr uint32_t rows_cb = writer ? SKV4_CB_WRITER_ROWS : SKV4_CB_READER_ROWS;
constexpr uint32_t tiles_cb = writer ? SKV4_CB_WRITER_TILES : SKV4_CB_READER_TILES;
"""
)


def compute(paired):
    return f"#define LEAF_PAIRED {int(paired)}\n" + HEADER + COMPUTE


COMPUTE = r"""
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/tilize.h"
#include "api/compute/reg_api.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void ordered_norms() {
    // The 4 faces contain squares of 4 separate 256-coordinate rows.
    // Transpose 8-lane subvectors so each register carries all four
    // centers. Dst tile 0 is free after the last scatter in a quartet.
    #pragma GCC unroll 8
    for (uint32_t j = 0; j < SKV4_TILES; ++j) {
        sfpi::vFloat a = sfpi::dst_reg[32+j], b = sfpi::dst_reg[40+j];
        sfpi::vFloat c = sfpi::dst_reg[48+j], d = sfpi::dst_reg[56+j];
        sfpi::subvec_transp(a, b, c, d);
        const uint32_t base = (j/2)*8 + (j&1);
        sfpi::dst_reg[base] = a;
        sfpi::dst_reg[base+2] = b;
        sfpi::dst_reg[base+4] = c;
        sfpi::dst_reg[base+6] = d;
    }
    // Rotate the partial sums, not the input. Lane 0 follows coordinates
    // 0,1,...,255 in order and returns to its starting lane every 16 terms.
    sfpi::vFloat sum = 0.f;
    for (uint32_t row = 0; row < 2*SKV4_TILES; ++row) {
        sfpi::vFloat even = sfpi::dst_reg[2*row], odd = sfpi::dst_reg[2*row+1];
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) {
            sum = sum + even;
            sum = sum + odd;
            sum = sfpi::subvec_shflror1(sum);
        }
    }
    sfpi::dst_reg[32] = sum;
}

inline void scatter(uint32_t codes, uint32_t reset,
                    uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    // Dst tile 0 holds up to four packed keys. Tile 1 holds shard sums,
    // tile 2 the totals. One 256-coordinate row occupies a whole face.
    const uint32_t tag = codes;
    if (reset) {
        for (uint32_t tile = 1; tile <= 2; ++tile) {
            #pragma GCC unroll 8
            for (uint32_t j = 0; j < 32; ++j) sfpi::dst_reg[tile*32+j] = 0.f;
        }
    }
    for (uint32_t src = 0; src < 4; ++src, codes >>= 4) {
        if (!(codes & valid_row)) break;
        const uint32_t dest = (codes & 3) * 8;
        #pragma GCC unroll 8
        for (uint32_t j = 0; j < SKV4_TILES; ++j) {
            sfpi::vFloat x = sfpi::dst_reg[src*8+j], p = sfpi::dst_reg[32+dest+j];
            sfpi::dst_reg[32+dest+j] = p + x;
        }
        if (codes & shard_end) {
            #pragma GCC unroll 8
            for (uint32_t j = 0; j < SKV4_TILES; ++j) {
                sfpi::vFloat p = sfpi::dst_reg[32+dest+j], s = sfpi::dst_reg[64+dest+j];
                sfpi::dst_reg[64+dest+j] = s + p;
                sfpi::dst_reg[32+dest+j] = 0.f;
            }
        }
    }
    if (tag & quartet_end) {
        const uint32_t reciprocal[] = {a, b, c, d};
        for (uint32_t f = 0; f < 4; ++f) {
            const sfpi::vFloat scale = sfpi::as<sfpi::vFloat>(sfpi::vUInt(reciprocal[f]));
            #pragma GCC unroll 8
            for (uint32_t j = 0; j < SKV4_TILES; ++j) {
                sfpi::vFloat sum = sfpi::dst_reg[64+8*f+j];
                sfpi::vFloat mean = sum * scale;
                sfpi::dst_reg[64+8*f+j] = mean;
                sfpi::dst_reg[32+8*f+j] = mean * mean;
            }
        }
        ordered_norms();
    }
}

// Only lane zero of each subvector has the ordered norm of its center.
// Broadcast within each subvector, then transpose four copies to obtain
// one scale per vector. Nothing in L4..L7 lives across the transpose.
[[gnu::noinline, gnu::noclone]] void normalize_rows() {
    const sfpi::vFloat norm = sfpi::dst_reg[32];
    const sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(norm);
    sfpi::vFloat scale = sfpi::as<sfpi::vFloat>(sfpi::vUInt(0x5f3759dfu) - sfpi::shft(bits, -1));
    for (uint32_t i = 0; i < 4; ++i) scale = scale * (1.5f - 0.5f * norm * scale * scale);
    v_if (norm < 1e-12f * 1e-12f) { scale = 1.f / 1e-12f; }
    v_elseif (bits >= 0x7f800000u) { scale = 0.f; } v_endif;
    v_if ((sfpi::vConstTileId & 15) != 0) { scale = 0.f; } v_endif;
    sfpi::vFloat next = scale;
    #pragma GCC unroll 7
    for (uint32_t i = 0; i < 7; ++i) {
        next = sfpi::subvec_shflror1(next);
        scale = scale + next;
    }
    #pragma GCC unroll 4
    for (uint32_t f = 0; f < 4; ++f) sfpi::dst_reg[32+f] = scale;
    sfpi::vFloat a = sfpi::dst_reg[32], b = sfpi::dst_reg[33];
    sfpi::vFloat c = sfpi::dst_reg[34], d = sfpi::dst_reg[35];
    sfpi::subvec_transp(a, b, c, d);
    sfpi::dst_reg[32] = a;
    sfpi::dst_reg[33] = b;
    sfpi::dst_reg[34] = c;
    sfpi::dst_reg[35] = d;
    for (uint32_t f = 0; f < 4; ++f) {
        sfpi::vFloat factor = sfpi::dst_reg[32+f];
        #pragma GCC unroll 8
        for (uint32_t j = 0; j < SKV4_TILES; ++j) {
            sfpi::vFloat x = sfpi::dst_reg[64+8*f+j];
            // Round once using the same nearest-even rule as to_bf16.
            // Give PACK an exactly BF16-representable FP32 input.
            sfpi::vUInt u = sfpi::as<sfpi::vUInt>(x * factor);
            u = u + 0x7fffu + (sfpi::shft(u, -16) & 1u);
            sfpi::dst_reg[64+8*f+j].mode<sfpi::DataLayout::U32>() = u & 0xffff0000u;
        }
    }
}
}
#endif

template<uint32_t input, uint32_t tags, uint32_t output>
inline bool consume() {
    copy_tile_to_dst_init_short(input);
    for (;;) {
        cb_wait_front(tags, 1);
        uint32_t word = read_tile_value(tags, 0, 0);
        if (!word || word == rebuild_tiles) {
            cb_pop_front(tags, 1);
            return word == rebuild_tiles;
        }
        tile_regs_acquire();
        [[maybe_unused]] uint32_t reset = 1;
        for (;;) {
            cb_wait_front(input, burst);
            for (uint32_t t = 0; t < burst; ++t) {
                if (t) word = read_tile_value(tags, 0, t);
                [[maybe_unused]] uint32_t a = 0, b = 0, c = 0, d = 0;
                if (word & quartet_end) {
                    a = read_tile_value(tags, 0, burst);
                    b = read_tile_value(tags, 0, burst+1);
                    c = read_tile_value(tags, 0, burst+2);
                    d = read_tile_value(tags, 0, burst+3);
                }
                copy_tile(input, t, 0);
                MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
                    scatter, 0, VectorMode::None, word, reset, a, b, c, d));
                reset = 0;
                if (word & quartet_end) break;
            }
            cb_pop_front(input, burst);
            cb_pop_front(tags, 1);
            if (word & quartet_end) break;
            cb_wait_front(tags, 1);
            word = read_tile_value(tags, 0, 0);
        }
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
            normalize_rows, 0, VectorMode::None));
        tile_regs_commit();
        cb_reserve_back(output, 1);
        tile_regs_wait();
        pack_tile(2, output);
        tile_regs_release();
        cb_push_back(output, 1);
    }
}

template <uint32_t rows, uint32_t tiles>
inline void tile_centers() {
    constexpr uint32_t width = SKV4_TILES;
    tilize_init_short_with_dt(SKV4_CB_READER_KEYS, rows, width, tiles);
    cb_wait_front(rows, width);
    cb_reserve_back(tiles, width);
    tilize_block(rows, width, tiles);
    cb_pop_front(rows, width);
    cb_push_back(tiles, width);
    tilize_uninit(rows, tiles);
}

void kernel_main() {
    compute_kernel_hw_startup(SKV4_CB_READER_KEYS, SKV4_CB_READER_KEYS, SKV4_CB_READER_OUTPUT);
    MATH(SFPU_UNARY_INIT(unused));
    const bool reader_tiles = consume<SKV4_CB_READER_KEYS, SKV4_CB_READER_TAGS, SKV4_CB_READER_OUTPUT>();
#if LEAF_PAIRED
    const bool writer_tiles = consume<SKV4_CB_WRITER_KEYS, SKV4_CB_WRITER_TAGS, SKV4_CB_WRITER_OUTPUT>();
#endif
    if (reader_tiles) tile_centers<SKV4_CB_READER_ROWS, SKV4_CB_READER_TILES>();
#if LEAF_PAIRED
    if (writer_tiles) tile_centers<SKV4_CB_WRITER_ROWS, SKV4_CB_WRITER_TILES>();
#endif
}
"""
