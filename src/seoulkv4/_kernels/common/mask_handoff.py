"""Device ABI for the Coarse mask directory and the Fine remap workspace."""

import torch


# One entry for each half of each Coarse worker. The halves start on
# 32-centroid boundaries and each record stores [first ID, cumulative count].
MAX_BLOCKS = 2 * 32
HEADER_WORDS = 16 + 2 * MAX_BLOCKS


def tag_offset(capacity):
    """Word offset of Fine's private compact remap, after the dense nibbles."""
    return HEADER_WORDS + ((capacity + 127) // 128) * 16


def decode_directory(flat, live):
    """Check every block prefix against the dense masks for debug readback."""
    words = flat.flatten().long()
    count, blocks, size, start = map(int, words[:4])
    if not (
        0 < blocks <= MAX_BLOCKS
        and size == live
        and start == tag_offset(live)
        and start <= len(words)
    ):
        raise AssertionError(("invalid Coarse directory", count, blocks, size, start))
    directory = words[16 : 16 + blocks * 2].reshape(-1, 2)
    starts = directory[:, 0]
    if (
        starts[0]
        or (starts.diff() < 0).any()
        or (starts % 32).any()
        or starts[-1] > (live + 63) // 64 * 64
    ):
        raise AssertionError("invalid Coarse source partition")
    packed = words[HEADER_WORDS:start]
    masks = ((packed[:, None] >> (4 * torch.arange(8))) & 15).flatten()[:live]
    ids = masks.nonzero().flatten()
    ends = torch.searchsorted(ids, starts[1:].contiguous())
    if (
        len(ids) != count
        or not torch.equal(ends, directory[:-1, 1])
        or directory[-1, 1] != count
    ):
        raise AssertionError("Coarse directory disagrees with survivor masks")
    return ids | (masks[ids] << 28)


DIRECTORY_DEFINES = f"#define SKV4_DIRECTORY_WORDS {HEADER_WORDS}\n"
