"""Place packed words in fully populated 16-column faces without changing storage."""

from seoulkv4._spec import TilePlan


def plane_order(dim):
    """Q source indices matching compact_plane, followed by inactive padding."""
    import torch

    t = TilePlan(dim).tiles
    words = torch.arange(dim).view(2 * t, 16)
    # Keep the low 2*t fields per word. Rotate the remaining fields from
    # 2*(8-t)-word groups into the unused lanes at the right of the face.
    out = words[:, :2*t]
    if t < 8:
        tail = 2 * (8 - t)
        extra = words[:, 2*t:].reshape(-1, tail, tail)
        out = torch.cat((out, extra.transpose(0, 1).reshape(tail, 2*t)))
    return torch.cat((out.T.flatten(), torch.arange(dim, 256)))


COMPACT_PLANE = r"""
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
