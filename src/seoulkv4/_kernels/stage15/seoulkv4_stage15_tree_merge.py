"""CPU references for the two Stage 1.5 selection trees.

The generated device code lives in codegen.stage15. Up to 6,144 positions
travel as three fused pairs. The six-shard path supports larger inputs.
"""


def merge_tree_reference(rows, k=2048):
    """Exact score-only reference for the 6->3->2->1 topology."""
    if len(rows) != 6:
        raise ValueError("the production topology has six shards")

    def merge(a, b):
        return sorted([*a, *b], reverse=True)[:k]

    level0 = [merge(rows[i], rows[i + 1]) for i in (0, 2, 4)]
    return merge(merge(level0[0], level0[1]), level0[2])


def compact_pair_source_position(p, unique, n=544, workers=24):
    """Map the fast path's six K1024 rows to the fixed source ABI."""
    if unique > 6 * 1024:
        return p
    if not 0 <= p < 6 * 1024:
        return -1
    shard, local = divmod(p, 1024)
    chunks = (unique + 31) // 32
    compact = 0
    for quarter in range(4):
        worker = shard * 4 + quarter
        lo = (chunks * worker // workers) * 32
        hi = min((chunks * (worker + 1) // workers) * 32, unique)
        live = max(0, hi - lo)
        if local < compact + live:
            return worker * n + local - compact
        compact += live
    return -1


def compact_bitmap_interval(unique, worker, workers=24):
    """Return the fast bitmap's encoded start and source-local live length."""
    if not 0 <= unique <= 6 * 1024 or not 0 <= worker < workers:
        raise ValueError("compact bitmap interval is outside the fast domain")
    group = 4
    shard = worker // group
    chunks = (unique + 31) // 32
    source_lo = (chunks * worker // workers) * 32
    source_hi = min((chunks * (worker + 1) // workers) * 32, unique)
    shard_lo = (chunks * (shard * group) // workers) * 32
    return shard * 1024 + source_lo - shard_lo, max(0, source_hi - source_lo)
