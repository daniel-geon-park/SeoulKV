"""Place packed words in fully populated 16-column faces without changing storage."""

from seoulkv4._spec import TilePlan


def plane_order(dim, bits=2):
    """Q source indices matching compact_plane, followed by inactive padding."""
    import torch

    t = TilePlan(dim).tiles
    if bits not in (2, 4):
        raise ValueError("only 2-bit and 4-bit planes are supported")
    lanes = 8 * bits
    live = 4 * t // bits
    words = torch.arange(dim).view(t * bits, 32 // bits)
    # Keep the low 4*t/bits fields per word. Rotate the remaining fields from
    # groups of adjacent words into the unused lanes at the right of the face.
    out = words[:, :live]
    if t < 8:
        gap = lanes - len(words)
        extra = words[:, live:].reshape(-1, gap, 32 // bits - live)
        out = torch.cat((out, extra.transpose(0, 1).reshape(gap, live)))
    return torch.cat((out.T.flatten(), torch.arange(dim, 256)))


LEVEL_CONSTANTS = r"""
#if SKV4_CODEGEN_CONSTANT_LEVELS
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template<uint32_t bits>
inline void init_shared_levels() {
    // All decoded levels equal (32 + 2*code) minus the midpoint bias.
    // Use one set of constants for all chunks on this worker.
    sfpi::vConstIntPrgm0 = bits==2 ? 0x00180000 : 0x00780000;
    sfpi::vConstIntPrgm1 = 0x42000000;
    sfpi::vConstFloatPrgm2 = bits==2 ? 35.0f : 47.0f;
}
inline sfpi::vFloat shared_level(sfpi::vUInt word) {
    const sfpi::vUInt mask(sfpi::vInt(sfpi::vConstIntPrgm0));
    const sfpi::vUInt exponent(sfpi::vInt(sfpi::vConstIntPrgm1));
    const sfpi::vFloat bias = sfpi::vConstFloatPrgm2;
    return sfpi::as<sfpi::vFloat>((word & mask) | exponent) - bias;
}
}
#endif
#endif
"""


COMPACT_PLANE = r"""
// Full Dst holds eight FP32 tiles. Reserve two inputs, then use one
// batch whenever all outputs fit or two equal batches otherwise.
#define SKV4_EXPAND_TILES (SKV4_TILES / ((SKV4_TILES + 5) / 6))
#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {
inline sfpi::vUInt compact_plane(sfpi::vUInt word) {
#if SKV4_TILES < 8
    // The two parity vectors have eight lanes each. Every live lane
    // contributes its high bits to one of the formerly idle lanes.
    constexpr int gap = 8 - SKV4_TILES;
    constexpr int bits = 4 * gap;
    static_assert(SKV4_TILES % gap == 0);
    sfpi::vUInt moved = sfpi::shft(word, bits - 32);
    sfpi::vUInt tail = 0u;
    #pragma GCC unroll 4
    for (int i = 0; i < SKV4_TILES / gap; ++i) {
        #pragma GCC unroll 4
        for (int j = 0; j < gap; ++j)
            moved = sfpi::subvec_shflror1(moved);
        tail = sfpi::shft(tail, bits) | moved;
    }
    v_if ((sfpi::vConstTileId & 15) >= 2 * SKV4_TILES) {
        word = tail;
    } v_endif;
#endif
    return word;
}
}
#endif
"""

COMPACT_PAIR = r"""
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Compact the two 2-bit planes with a single set of lane rotations.
// Only the low 4*SKV4_TILES bits of either result enter the decoder.
inline void compact_planes(sfpi::vUInt& lo, sfpi::vUInt& hi) {
#if SKV4_TILES < 8
#if SKV4_TILES == 4
    sfpi::vUInt moved = sfpi::shft(lo, -16) | (hi & 0xffff0000u);
    #pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) moved = sfpi::subvec_shflror1(moved);
    const sfpi::vUInt low = moved;
    const sfpi::vUInt high = sfpi::shft(moved, -16);
#else
    static_assert(SKV4_TILES == 6);
    // On each parity, lanes 6 and 7 receive the top bytes of lanes
    // 0/2/4 and 1/3/5 respectively, from least to most significant.
    // Keep the two planes in separate 16-bit halves until the last byte.
    const sfpi::vUInt moved = sfpi::shft(lo, -24) | (sfpi::shft(hi, -8) & 0xff0000u);
    const sfpi::vUInt a = sfpi::subvec_shflror1(sfpi::subvec_shflror1(moved));
    const sfpi::vUInt b = sfpi::subvec_shflror1(sfpi::subvec_shflror1(a));
    const sfpi::vUInt c = sfpi::subvec_shflror1(sfpi::subvec_shflror1(b));
    const sfpi::vUInt ab = sfpi::shft(a, 8) | b;
    const sfpi::vUInt low = sfpi::shft(ab, 8) | (c & 255u);
    const sfpi::vUInt high = sfpi::shft(sfpi::shft(ab, -16), 8) | sfpi::shft(c, -16);
#endif
    v_if ((sfpi::vConstTileId & 15) >= 2 * SKV4_TILES) {
        lo = low;
        hi = high;
    } v_endif;
#endif
}
}
#endif
"""
