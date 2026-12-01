"""Device hierarchical spherical k-means with bounded bucket workspaces."""

import logging

from .planner import plan_buckets

from seoulkv4._build import kmeans
from seoulkv4._build.dm import allocate
from seoulkv4._build.partition import partition, emit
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
            tt, device, x, k0, iterations=coarse_iters, seed=seed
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
    for bucket, (size, nleaf) in enumerate(sizes):
        logging.getLogger(__name__).info(
            "bucket %s: %s keys / %s leaves", bucket, size, nleaf
        )
        if not size:
            continue
        local_x = tt.slice(bucketed, (offset, 0), (offset + size, 256))
        local_centroids, labels = kmeans.spherical(
            tt,
            device,
            local_x,
            nleaf,
            iterations=0 if size < nleaf else local_iters,
            seed=seed + 0x48494552 + bucket,
            epsilon=1e-12,
            initial_ids=initial,
            id_offset=leaf,
        )
        emit(
            tt,
            device,
            local_centroids,
            labels,
            tokens,
            centroids,
            memberships,
            offset=offset,
            leaf=leaf,
            nc=nleaf,
            r0=r0,
        )
        offset += size
        leaf += nleaf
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
