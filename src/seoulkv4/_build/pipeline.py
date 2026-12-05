"""Complete TT-Metal index construction, without bulk CPU fallback."""

import logging
from time import perf_counter
from seoulkv4._build import encoding, hierarchical, centroids, postings
from .accumulator import clear_build_accumulators
from seoulkv4._spec import CellSpec, IndexSpec


def build(tt, device, k, v, *, sink, local, nc, probes, lam, seed):
    context = int(k.shape[-2])
    n = context - sink - local
    logger = logging.getLogger(__name__)
    start = perf_counter()
    logger.info("device key encoding: T=%s", context)
    encoded = encoding.prepare(tt, device, k, v, r0=sink, r1=context - local)
    times = dict(encoding=perf_counter() - start)
    coarse = []
    fine = []
    blocks = []
    bounds = []
    specs = []
    stats = []
    routing = []
    clear_build_accumulators(tt, device, encoded["normalized"])
    maps = centroids.build_maps(tt, device)
    for head in range(4):
        at = perf_counter()
        logger.info("head %s: hierarchical clustering", head)
        x = tt.slice(encoded["normalized"], (head * n, 0), ((head + 1) * n, 256))
        clustered = hierarchical.build_cell(tt, device, x, nc, seed=seed, r0=sink)
        times[f"head{head}_clustering"] = perf_counter() - at
        at = perf_counter()
        logger.info("head %s: centroid packing", head)
        co, fi, inverse, _ = centroids.build(tt, device, clustered["centroids"], maps)
        if clustered["coarse_centroids"] is None:
            raise RuntimeError("device build omitted frozen coarse centroids")
        routing.append(
            dict(
                codec="frozen-hierarchical-v1",
                coarse_centroids=clustered["coarse_centroids"],
                fine_centroids=clustered["centroids"],
                coarse_offsets=clustered["coarse_offsets"],
                fine_inverse=inverse,
            )
        )
        logger.info("head %s: spill-2 posting packing", head)
        packed, bound, st = postings.build(
            tt,
            device,
            clustered["memberships"],
            inverse,
            encoded["prefix"],
            nc=nc,
            r0=sink,
            context=context,
            head=head,
        )
        times[f"head{head}_packing"] = perf_counter() - at
        coarse.append(co)
        fine.append(fi)
        blocks.append(packed)
        bounds.append(bound)
        stats.append(st)
        specs.append(
            CellSpec(context, sink, context - local, nc, probes[head], float(lam))
        )
        del x, clustered, inverse
    buffers = dict(
        coarse=coarse,
        fine=fine,
        postings=blocks,
        posting_bounds=bounds,
        query_scales=encoded["query_scales"],
        residual2=encoded["residual2"],
        residual4=encoded["residual4"],
        kv8=encoded["kv8"],
        routing=routing,
    )
    tt.synchronize_device(device)
    times["total"] = perf_counter() - start
    logger.info("complete device build: %.3fs", times["total"])
    return (
        IndexSpec(tuple(specs), tuple(stats), backend="tt-metal", seed=seed),
        buffers,
        times,
    )
