"""Device hierarchical spherical k-means with bounded bucket workspaces."""

from . import leaf_batches

from .planner import plan_buckets

from seoulkv4._build import kmeans
from seoulkv4._build.dm import allocate
from seoulkv4._build.partition import partition, emit_buckets
from seoulkv4._build.initialization import make_ids


def build_cell(
    tt,
    device,
    x,
    nc,
    *,
    seed,
    r0,
    coarse_clusters=128,
    coarse_iters=4,
    local_iters=10,
    coarse_labels=None,
):
    n = int(x.shape[-2])
    k0 = min(max(2, coarse_clusters), nc, n)
    if coarse_labels is None:
        _, coarse_labels = kmeans.spherical(
            tt, device, x, k0, iterations=coarse_iters, seed=seed, partition_only=True
        )
    bucketed, tokens, counts = partition(tt, device, x, coarse_labels, k0=k0, r0=r0)
    plan = plan_buckets(tt, device, counts, buckets=k0, keys=n, centroids=nc)
    previous = ((0, 0),) + plan.ends[:-1]
    sizes = [
        (end - key, stop - leaf)
        for (key, leaf), (end, stop) in zip(previous, plan.ends)
    ]
    initial = make_ids(tt, device, keys=n, leaves=nc, seed=seed, plan=plan)
    centroids = allocate(tt, device, nc, 256, tt.bfloat16)
    memberships = allocate(tt, device, n, 16, tt.uint32)
    offset = leaf = 0
    slices = []
    for size, nleaf in sizes:
        if size:
            slices.append((offset, leaf, size, nleaf))
        offset += size
        leaf += nleaf
    slices.sort(key=lambda item: item[2])
    grid = device.compute_with_storage_grid_size()
    batch_size = min(32, grid.x * grid.y)
    for start in range(0, len(slices), batch_size):
        buckets = leaf_batches.fit(
            tt,
            device,
            bucketed,
            initial,
            slices[start : start + batch_size],
            iterations=local_iters,
            defer_sync=True,
        )
        try:
            emit_buckets(
                tt,
                device,
                buckets,
                tokens,
                centroids,
                memberships,
                r0=r0,
                ranges=leaf_batches.row_ranges(device, [b.size for b in buckets]),
                defer_sync=True,
            )
        finally:
            # Most per-bucket buffers are passed by address only.
            tt.synchronize_device(device)
        del buckets
    if offset != n or leaf != nc:
        raise RuntimeError("device hierarchy did not cover all keys/leaves")
    return dict(
        centroids=centroids,
        memberships=memberships,
        stats=dict(
            algorithm="hierarchical-tt",
            coarse_clusters=k0,
            coarse_score_pairs=n * k0 * (coarse_iters + 1),
            local_score_pairs=plan.pairs * (local_iters + 1),
        ),
        counts=[size for size, _ in sizes],
        leaves=[count for _, count in sizes],
    )
