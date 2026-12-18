"""Ordered FP32 scatter-add for compact, shard-tagged leaf key rows."""

from enum import IntEnum

from seoulkv4._kernels.common.cb_layout import cpp_defines
from .dm import BuildCB


class StreamCB(IntEnum):
    READER_KEYS = 2
    READER_TAGS = 3
    READER_SUMS = 4
    WRITER_KEYS = 5
    WRITER_TAGS = 6
    WRITER_SUMS = 7


def buffers(tt, paired):
    # One RISC may finish submitting all eight quartets before it consumes
    # any results. Keep every sum page available to avoid a circular wait.
    for keys, tags, sums in (
        (StreamCB.READER_KEYS, StreamCB.READER_TAGS, StreamCB.READER_SUMS),
        (StreamCB.WRITER_KEYS, StreamCB.WRITER_TAGS, StreamCB.WRITER_SUMS),
    ):
        yield keys, tt.bfloat16, 2048, 4
        yield tags, tt.uint32, 4096, 4
        yield sums, tt.float32, 4096, 8
        if not paired:
            break


HEADER = (
    cpp_defines(StreamCB)
    + r"""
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
constexpr uint32_t sum_cb = writer ? SKV4_CB_WRITER_SUMS : SKV4_CB_READER_SUMS;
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
#include "api/compute/reg_api.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void scatter(uint32_t codes, uint32_t reset) {
    // Dst tile 0 holds up to four packed keys. Tile 1 holds shard sums,
    // tile 2 the totals. One 256-coordinate row occupies a whole face.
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
        for (uint32_t j = 0; j < 8; ++j) {
            sfpi::vFloat x = sfpi::dst_reg[src*8+j], p = sfpi::dst_reg[32+dest+j];
            sfpi::dst_reg[32+dest+j] = p + x;
        }
        if (codes & shard_end) {
            #pragma GCC unroll 8
            for (uint32_t j = 0; j < 8; ++j) {
                sfpi::vFloat p = sfpi::dst_reg[32+dest+j], s = sfpi::dst_reg[64+dest+j];
                sfpi::dst_reg[64+dest+j] = s + p;
                sfpi::dst_reg[32+dest+j] = 0.f;
            }
        }
    }
}
}
#endif

template<uint32_t input, uint32_t tags, uint32_t output>
inline void consume() {
    copy_tile_to_dst_init_short(input);
    for (;;) {
        cb_wait_front(tags, 1);
        uint32_t word = read_tile_value(tags, 0, 0);
        cb_pop_front(tags, 1);
        if (!word) return;
        tile_regs_acquire();
        [[maybe_unused]] uint32_t reset = 1;
        for (;;) {
            cb_wait_front(input, 1);
            copy_tile(input, 0, 0);
            MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
                scatter, 0, VectorMode::None, word, reset));
            cb_pop_front(input, 1);
            if (word & quartet_end) break;
            reset = 0;
            cb_wait_front(tags, 1);
            word = read_tile_value(tags, 0, 0);
            cb_pop_front(tags, 1);
        }
        tile_regs_commit();
        cb_reserve_back(output, 1);
        tile_regs_wait();
        pack_tile(2, output);
        tile_regs_release();
        cb_push_back(output, 1);
    }
}

void kernel_main() {
    compute_kernel_hw_startup(SKV4_CB_READER_KEYS, SKV4_CB_READER_KEYS, SKV4_CB_READER_SUMS);
    MATH(SFPU_UNARY_INIT(unused));
    consume<SKV4_CB_READER_KEYS, SKV4_CB_READER_TAGS, SKV4_CB_READER_SUMS>();
#if LEAF_PAIRED
    consume<SKV4_CB_WRITER_KEYS, SKV4_CB_WRITER_TAGS, SKV4_CB_WRITER_SUMS>();
#endif
}
"""
