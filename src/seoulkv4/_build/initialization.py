"""Seed-only initialization schedules from the allowed aggregate bucket counts."""

import torch
from seoulkv4._clustering import _MAX_SCORE_ELEMENTS


def local_initial_ids(counts, leaves, seed, batch=16):
    """Match Torch's batched random-key selection without downloading any key."""
    gen = torch.Generator().manual_seed(seed + 0x48494552)
    result = [None] * len(counts)
    for start in range(0, len(counts), batch):
        cb, lb = counts[start : start + batch], leaves[start : start + batch]
        max_n, max_l = int(cb.max()), int(lb.max())
        if not int(cb.sum()):
            continue
        if len(cb) * max_n * max_l > _MAX_SCORE_ELEMENTS or max_l > max_n:
            for j, (size, nleaf) in enumerate(zip(cb.tolist(), lb.tolist())):
                if not size:
                    continue
                if size < nleaf:
                    ids = torch.arange(nleaf) % size
                else:
                    g = torch.Generator().manual_seed(seed + 0x48494552 + start + j)
                    ids = torch.randperm(size, generator=g)[:nleaf]
                result[start + j] = ids.tolist()
            continue
        valid = torch.arange(max_n)[None] < cb[:, None]
        ids = (
            torch.rand(len(cb), max_n, generator=gen)
            .masked_fill(~valid, torch.inf)
            .topk(max_l, dim=1, largest=False)
            .indices
        )
        cols = torch.arange(max_l)[None]
        ids = torch.where((cols < lb[:, None]) & (cols >= cb[:, None]), ids[:, :1], ids)
        for j, nleaf in enumerate(lb.tolist()):
            if nleaf:
                result[start + j] = ids[j, :nleaf].tolist()
    return result
