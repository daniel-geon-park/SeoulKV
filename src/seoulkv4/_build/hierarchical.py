"""Device hierarchical spherical k-means with bounded bucket workspaces."""

from dataclasses import dataclass

from . import leaf_batches, leaf_work, leaf_replay

from .planner import BucketPlan, plan_buckets

from seoulkv4._build import kmeans
from seoulkv4._build.dm import allocate
from seoulkv4._build.partition import partition, emit_buckets
from seoulkv4._build.initialization import make_ids


@dataclass
class Partition:
    keys: object
    tokens: object
    plan: BucketPlan
    coarse_pairs: int
    head_dim: int = 256


def prepare_cell(
    tt,
    device,
    x,
    nc,
    *,
    seed,
    r0,
    coarse_clusters=128,
    coarse_iters=4,
    coarse_ids=None,
    coarse_labels=None,
    compact=False,
    head_dim=256,
    queue=None,
):
    n = int(x.shape[-2])
    k0 = min(max(2, coarse_clusters), nc, n)
    if coarse_labels is None:
        _, coarse_labels = kmeans.spherical(
            tt,
            device,
            x,
            k0,
            iterations=coarse_iters,
            seed=seed,
            initial_ids=coarse_ids,
            partition_only=True,
            compact_output=True,
            head_dim=head_dim,
            queue=queue,
        )
    bucketed, tokens, counts = partition(
        tt, device, x, coarse_labels, k0=k0, r0=r0, queue=queue
    )
    plan = plan_buckets(
        tt,
        device,
        counts,
        buckets=k0,
        keys=n,
        centroids=nc,
        compact=compact,
        queue=queue,
    )
    return Partition(bucketed, tokens, plan, n * k0 * (coarse_iters + 1), head_dim)


def build_cell(tt, device, x, nc, *, seed, r0, local_iters=10, **options):
    part = prepare_cell(tt, device, x, nc, seed=seed, r0=r0, **options)
    initial = make_ids(
        tt, device, keys=int(x.shape[-2]), leaves=nc, seed=seed, plan=part.plan
    )
    return fit_cell(tt, device, part, initial, nc, r0=r0, local_iters=local_iters)


def fit_cell(tt, device, part, initial, nc, *, r0, local_iters=10, pool=None):
    bucketed, tokens, plan = part.keys, part.tokens, part.plan
    n = int(bucketed.shape[-2])
    previous = ((0, 0),) + plan.ends[:-1]
    sizes = [
        (end - key, stop - leaf)
        for (key, leaf), (end, stop) in zip(previous, plan.ends)
    ]
    centroids = allocate(tt, device, nc, part.head_dim, tt.bfloat16)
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
    if plan.placement is not None:
        if pool is None:
            pool = {}
        if "arena" not in pool:
            pool["arena"] = leaf_batches.arena(tt, device, part.head_dim, direct=True)
            pool["local"] = leaf_work.local_packets(tt, device)
        operands = dict(
            source=bucketed,
            seeds=initial,
            tokens=tokens,
            result=centroids,
            memberships=memberships,
            **pool["arena"],
        )
        work = leaf_work.generate(tt, device, plan.placement, operands)
        local = pool["local"]
        programs = leaf_replay.body(
            tt, device, local, operands, r0, local_iters, head_dim=part.head_dim
        )
        leaf_replay.run(tt, device, programs, local, [work], capture=False)
    else:
        eager(
            tt,
            device,
            bucketed,
            initial,
            tokens,
            centroids,
            memberships,
            slices,
            batch_size,
            r0,
            local_iters,
            pool,
            head_dim=part.head_dim,
        )
    if plan.ends and (offset != n or leaf != nc):
        raise RuntimeError("device hierarchy did not cover all keys/leaves")
    return dict(
        centroids=centroids,
        memberships=memberships,
        stats=dict(
            algorithm="hierarchical-tt",
            coarse_clusters=plan.bucket_count or len(plan.ends),
            coarse_score_pairs=part.coarse_pairs,
            local_score_pairs=plan.pairs * (local_iters + 1),
        ),
        counts=[size for size, _ in sizes],
        leaves=[count for _, count in sizes],
    )


def eager(
    tt,
    device,
    bucketed,
    initial,
    tokens,
    centroids,
    memberships,
    slices,
    batch_size,
    r0,
    local_iters,
    pool,
    head_dim=256,
):
    slots = leaf_batches.workspace(tt, device, slices, batch_size, pool=pool, head_dim=head_dim)
    for start in range(0, len(slices), batch_size):
        batch = slices[start : start + batch_size]
        buckets = leaf_batches.fit(
            tt,
            device,
            bucketed,
            initial,
            batch,
            slots=slots,
            head_dim=head_dim,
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
