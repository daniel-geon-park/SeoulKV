"""Fixed spill-list capacity and the Stage 1.5 descriptor ABI."""

import numpy as np
import torch


POSTING_LIMIT = 64
PAGE_BYTES = 16384
POSTING_LAYOUT = "spill2-cap64-u32-token4-v2"
WIDE_POSTING_LAYOUT = "spill2-metadata-token4-v1"


def bound_labels(labels, nc):
    """Preserve the first 64 tokens per list, moving only overflow edges.

    Same order as the TT planner: token first, then ascending physical CID.
    Reserve all surviving edges before allocating any destination. The standard
    spill-2 index has eight postings per cluster on average, leaving ample
    distinct destinations. Only called on an overfull host-built cell.
    """
    n, spill = labels.shape
    if nc < spill or n * spill > nc * POSTING_LIMIT:
        raise ValueError("insufficient posting capacity")
    ids = labels.detach().cpu().numpy().astype(np.int64)
    counts = np.bincount(ids.ravel(), minlength=nc)
    if len(counts) != nc:
        raise ValueError("invalid posting label")
    order = ids.ravel().argsort(kind="stable")
    starts = np.cumsum(counts) - counts
    excess = order[np.arange(n * spill) - np.repeat(starts, counts) >= POSTING_LIMIT]
    # Both edges of one token may overflow, even in a single bucket.
    rows, slots = np.divmod(excess, spill)
    visit = np.lexsort((ids[rows, slots], rows))
    reserved = np.minimum(counts, POSTING_LIMIT)
    dest = 0
    for i in visit:
        row, slot = rows[i], slots[i]
        for _ in range(nc):
            if reserved[dest] < POSTING_LIMIT and dest not in ids[row]:
                break
            dest = (dest + 1) % nc
        else:
            raise ValueError("no distinct destination for overflow posting")
        ids[row, slot] = dest
        reserved[dest] += 1
        dest = (dest + 1) % nc
    return torch.as_tensor(ids, dtype=labels.dtype, device=labels.device)


def bound_cell(cell):
    """Cap a complete spill-2 CSR after centroid permutation, before packing."""
    offsets, values = cell["offsets"], cell["values"]
    counts = offsets.long().diff()
    if not (counts > POSTING_LIMIT).any():
        return cell
    nc = len(counts)
    owners = torch.arange(nc).repeat_interleave(counts)
    order = values.argsort(stable=True)
    tokens = torch.arange(cell["r0"], cell["r1"]).repeat_interleave(2)
    if not torch.equal(values[order], tokens):
        raise ValueError("incomplete spill-2 membership")
    labels = owners[order].reshape(-1, 2)
    if (labels[:, 0] == labels[:, 1]).any():
        raise ValueError("duplicate spill-2 membership")
    labels = bound_labels(labels, nc).flatten()
    offsets_out = torch.zeros_like(offsets)
    offsets_out[1:] = torch.bincount(labels, minlength=nc).cumsum(0)
    return dict(
        cell,
        offsets=offsets_out,
        values=tokens[labels.argsort(stable=True)].to(values.dtype),
    )


def unpack_descriptors(pack):
    """Decode [24-bit linear 64B line | 8-bit count] for host inspection."""
    words = pack["descriptors"].flatten()[: pack["stats"]["clusters"]].long()
    count = words & 255
    linear = ((words & 0xFFFFFFFF) >> 8) * 64
    page_bytes = pack["pages"].shape[1]
    return torch.stack(
        (linear // page_bytes, linear % page_bytes, count, (count + 7) // 8 * 64),
        dim=1,
    )
