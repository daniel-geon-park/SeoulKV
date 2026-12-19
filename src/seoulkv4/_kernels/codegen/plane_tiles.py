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
