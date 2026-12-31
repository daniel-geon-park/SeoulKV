"""Complete TT-Metal index construction, without bulk CPU fallback."""

import logging
from time import perf_counter
from seoulkv4._build import encoding, hierarchical, centroids, postings
from . import leaf_replay, leaf_schedule
from .accumulator import clear_build_accumulators
from .initialization import checkpoint_program, layer_ids, make_ids, seed_program, seed_workers
from .dm import allocate
from seoulkv4._spec import CellSpec, IndexSpec


def build(tt, device, k, v, *, sink, local, nc, probes, lam, seed, queue=None):
    heads, context, dim = tuple(k.shape)
    n = context - sink - local
    logger = logging.getLogger(__name__)
    start = perf_counter()
    logger.info("device key encoding: T=%s", context)
    grid = device.compute_with_storage_grid_size()
    workers = grid.x * grid.y
    coarse_count = min(128, nc, n)
    checkpoints = companion = None
    # Reserve the checkpoint worker before partitioning the encoder.
    if leaf_schedule.eligible(workers, coarse_count, n):
        checkpoints, companion = checkpoint_program(tt, device, seed, workers - 1)
    encoded = encoding.prepare(
        tt, device, k, v, r0=sink, r1=context - local, queue=queue, companion=companion
    )
    times = dict(encoding=perf_counter() - start)
    coarse = []
    fine = []
    blocks = []
    bounds = []
    specs = []
    stats = []
    clear_build_accumulators(tt, device, encoded["normalized"][0], queue=queue)
    # All heads use the same seeded token positions, each in its own K tensor.
    coarse_ids = make_ids(
        tt, device, keys=n, leaves=coarse_count, seed=seed, queue=queue
    )

    def prepare_head(head):
        at = perf_counter()
        x = encoded["normalized"][head]
        part = hierarchical.prepare_cell(
            tt,
            device,
            x,
            nc,
            seed=seed,
            r0=sink,
            coarse_clusters=coarse_count,
            coarse_ids=coarse_ids,
            head_dim=dim,
            compact=True,
            queue=queue,
        )
        times[f"head{head}_clustering"] = perf_counter() - at
        return part

    part = prepare_head(0)
    # Prepare every address before dispatch. If any partition misses the
    # profile, feed already prepared parts into the usual per-head pipeline.
    pending = [part]
    bulk = None
    if part.plan.placement is not None:
        for head in range(1, heads):
            pending.append(prepare_head(head))
            if pending[-1].plan.placement is None:
                break
        else:
            at = perf_counter()
            ids = layer_ids(
                tt,
                device,
                [part.plan for part in pending],
                keys=n,
                leaves=nc,
                seed=seed,
                queue=queue,
                checkpoints=checkpoints,
            )
            bulk = leaf_replay.fit_layer(
                tt, device, pending, ids, nc, sink, queue=queue
            )
            times["leaf_layer"] = perf_counter() - at
            del ids, part, pending

    if queue is not None and bulk is None:
        raise ValueError("reusable layer requires a bounded Leaf schedule")
    leaf_pool = {}
    histograms = []
    if bulk is None:
        part = pending.pop(0)
        initial = make_ids(tt, device, keys=n, leaves=nc, seed=seed, plan=part.plan)
    for head in range(heads):
        if bulk is None:
            at = perf_counter()
            logger.info("head %s: leaf clustering", head)
            clustered = hierarchical.fit_cell(
                tt, device, part, initial, nc, r0=sink, pool=leaf_pool
            )
            times[f"head{head}_clustering"] += perf_counter() - at
            del part, initial
        else:
            clustered = bulk.pop(0)

        # The next head's seed schedule only depends on its bucket plan.
        # Disjoint trailing workers generate seed batches while this head
        # quantizes its centroid rows on the remaining cores.
        next_seeds = None
        seed_cores = 0
        if bulk is None and head + 1 < heads:
            part = pending.pop(0) if pending else prepare_head(head + 1)
            seed_cores = seed_workers(device, part.plan)
            initial, next_seeds = seed_program(
                tt,
                device,
                keys=n,
                leaves=nc,
                seed=seed,
                plan=part.plan,
                worker_offset=workers - seed_cores,
            )
        at = perf_counter()
        logger.info("head %s: centroid packing", head)
        # SORT publishes the inverse permutation before GROUP and HISTO start.
        inverse = allocate(tt, device, nc // 16, 16, tt.uint32, l1=True)
        histogram, histogram_program = postings.histogram_program(
            tt, device, clustered["memberships"], inverse, nc,
            packed_rows=clustered.get("packed_rows"),
        )
        co, fi, inverse, _ = centroids.build(
            tt,
            device,
            clustered["centroids"],
            next_seeds=next_seeds,
            seed_cores=seed_cores,
            inverse=inverse,
            group_companion=histogram_program,
            dim=dim,
            queue=queue,
        )
        del next_seeds, histogram_program
        histograms.append(histogram)
        coarse.append(co)
        fine.append(fi)
        times[f"head{head}_packing"] = perf_counter() - at
        # Bounded heads share a single planner launch. Keep the original
        # per-head residency when the input requires an unbounded fit.
        if bulk is None or head + 1 == heads:
            at = perf_counter()
            packed_heads = postings.build_heads(
                tt,
                device,
                histograms,
                encoded["prefix"],
                nc=nc,
                r0=sink,
                context=context,
                first_head=head + 1 - len(histograms),
                dim=dim,
                queue=queue,
            )
            times[f"head{head}_postings" if bulk is None else "layer_postings"] = (
                perf_counter() - at
            )
            for packed, bound, st in packed_heads:
                blocks.append(packed)
                bounds.append(bound)
                stats.append(st)
            histograms.clear()
        specs.append(
            CellSpec(context, sink, context - local, nc, probes[head], float(lam))
        )
        del clustered, inverse, histogram
    buffers = dict(
        coarse=coarse,
        fine=fine,
        postings=blocks,
        posting_bounds=bounds,
        query_scales=encoded["query_scales"],
        residual2=encoded["residual2"],
        residual4=encoded["residual4"],
        kv8=encoded["kv8"],
        dense_k=encoded["dense_k"],
    )
    if queue is not None:
        queue.finalize()
    tt.synchronize_device(device)
    times["total"] = perf_counter() - start
    logger.info("complete device build: %.3fs", times["total"])
    return (
        IndexSpec(
            tuple(specs), tuple(stats), backend="tt-metal", seed=seed, head_dim=dim
        ),
        buffers,
        times,
    )
