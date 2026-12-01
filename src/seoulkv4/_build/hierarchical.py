"""Device hierarchical spherical k-means with bounded bucket workspaces."""

import logging

from seoulkv4._build import kmeans
from seoulkv4._build.dm import allocate
from seoulkv4._build.partition import partition, emit
from seoulkv4._build.initialization import local_initial_ids
from seoulkv4._clustering import _allocate_leaves, _withdraw


def leaf_allocation(counts, nc):
    leaves = _allocate_leaves(counts, nc)
    need = (2 - leaves).clamp_min(0) * (counts > 0)
    spare = (leaves - 2).clamp_min(0)
    deficit = int(need.sum())
    if int(spare.sum()) < deficit:
        raise ValueError("insufficient leaves for distinct spill-2 lists")
    donors = spare.argsort(descending=True, stable=True)
    leaves += need
    leaves[donors] -= _withdraw(spare[donors], deficit)
    return leaves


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
    leaves = leaf_allocation(counts, nc)
    initial = local_initial_ids(counts, leaves, seed)
    centroids = allocate(tt, device, nc, 256, tt.bfloat16)
    memberships = allocate(tt, device, n, 16, tt.uint32)
    offset = leaf = 0
    for bucket, (size, nleaf) in enumerate(zip(counts.tolist(), leaves.tolist())):
        logging.getLogger(__name__).info(
            "bucket %s: %s keys / %s leaves", bucket, size, nleaf
        )
        if not size:
            continue
        local_x = tt.slice(bucketed, (offset, 0), (offset + size, 256))
        c, l = kmeans.spherical(
            tt,
            device,
            local_x,
            nleaf,
            iterations=0 if size < nleaf else local_iters,
            seed=seed + 0x48494552 + bucket,
            epsilon=1e-12,
            initial_ids=initial[bucket],
        )
        emit(
            tt,
            device,
            c,
            l,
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
            local_score_pairs=int((counts * leaves).sum()) * (local_iters + 1),
        ),
        counts=counts.tolist(),
        leaves=leaves.tolist(),
    )
