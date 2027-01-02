"""Live Stage-I Coarse -> Fine production handoff for SeoulKV4."""

from __future__ import annotations

import os
from types import SimpleNamespace
import torch

from seoulkv4.config import STAGE16_PER_HEAD
from seoulkv4._heads import HeadLayout, SLOTS
from seoulkv4._kernels.common.query_metadata import check_query_errors
from seoulkv4._kernels.common.seoulkv4_cluster_blocks import encounter_union
from seoulkv4._kernels.stage1_coarse.seoulkv4_coarse_score import (
    build_all as build_coarse,
    selector_groups,
)
from seoulkv4._kernels.stage1_coarse.seoulkv4_coarse_select import (
    readback as read_coarse,
)
from seoulkv4._kernels.stage1_fine.seoulkv4_fine_packed import (
    build_all as build_fine,
)
from seoulkv4._kernels.query_prepare import host as query_prepare
from seoulkv4._kernels.stage1_coarse.abi import CoarseSemaphore
from seoulkv4._kernels.stage1_fine.score_routes import selection_partitions


def _worker_groups(device):
    grid = device.compute_with_storage_grid_size()
    points = [(x, y) for y in range(grid.y) for x in range(grid.x)]
    if len(points) < 108:
        raise ValueError("live Stage I requires 108 Tensix workers")
    return [points[:28], points[28:56], points[56:84], points[84:108]]


def _overlap_groups(device):
    """Reserve eight Q workers; Fine keeps its original 108 workers."""
    grid = device.compute_with_storage_grid_size()
    points = [(x, y) for y in range(grid.y) for x in range(grid.x)]
    query_count = SLOTS * query_prepare.abi.WRITERS_PER_GROUP
    cohorts = min(27, (len(points) - query_count) // 4)
    if cohorts < 16:
        raise ValueError("Coarse/Q overlap requires at least four cohorts per cell")
    if (grid.x, grid.y) == (11, 10) and query_count == 8:
        # Keep 25 four-worker cohorts, but issue all Coarse configuration
        # over one 10x10 rectangle. Q owners and helpers share the first column.
        points = [(x, y) for y in range(10) for x in range(1, 11)]
        points.extend((0, y) for y in range(10))
    groups, at = [], 0
    for cell in range(SLOTS):
        workers = 4 * (cohorts // SLOTS + (cell < cohorts % SLOTS))
        groups.append(points[at : at + workers])
        at += workers
    return groups, points[at : at + query_count]


def _coarse_wave(device, layout, wave):
    """Reserve three four-worker cohorts per cell before packing waves."""
    grid = device.compute_with_storage_grid_size()
    size = min(grid.x * grid.y, 110)
    parallel = min(len(layout.waves), size // (SLOTS * (1 + 12)))
    if parallel <= 1:
        return (*_overlap_groups(device), 1)
    # Each wave has four owners. The longer Coarse computation hides
    # their full-packet writes, so the usual Q helpers can score centroids.
    groups, queries = _overlap_groups(device)
    points = [point for group in groups for point in group]
    n = len(points) // 4
    which = wave % parallel
    queries = queries[which * SLOTS : (which + 1) * SLOTS]
    groups = []
    for slot in range(which * SLOTS, (which + 1) * SLOTS):
        end = 4 * ((slot + 1) * n // (parallel * SLOTS))
        start = 4 * (slot * n // (parallel * SLOTS))
        groups.append(points[start:end])
    return groups, queries, parallel


def _selected_clusters(tt, fine_state):
    packet = tt.to_torch(fine_state["output"]).flatten().long()
    count, status = int(packet[0]), int(packet[1])
    if status:
        raise RuntimeError(f"Fine status={status}")
    if not 0 <= count <= packet.numel() - 16:
        raise RuntimeError(f"invalid Fine cluster count={count}")
    ids = packet[16 : 16 + count].clone()
    if fine_state.get("direct_cids"):
        if torch.any(ids >= fine_state["cell"]["ncentroids"]):
            raise RuntimeError("invalid Fine cluster in direct packet")
        ids = ids.unique(sorted=True)
    return ids


def _read_handoff(tt, cells, coarse_states, fine_states, args):
    """Read the query-dependent Coarse/Fine handoff after synchronization."""
    coarse_tags = []
    selected = []
    pools = []
    for cell, coarse_state, fine_state in zip(cells, coarse_states, fine_states):
        tags = read_coarse(tt, coarse_state["selection"])
        coarse_tags.append(tags.clone())
        cell["coarse_ids"] = (tags & 0x0FFFFFFF).int()
        cell["head_mask"] = ((tags >> 28) & 15).byte()
        fine_state["cell"] = cell
        chosen = _selected_clusters(tt, fine_state)
        selected.append(chosen)
        pools.append(encounter_union(cell, chosen))

    counts = [len(pool) for pool in pools]
    if min(counts) < STAGE16_PER_HEAD or max(counts) > args.skv4_stage15_candidates:
        raise ValueError(
            f"live Stage-I key counts {counts} outside "
            f"[{STAGE16_PER_HEAD},{args.skv4_stage15_candidates}]; "
            "change capacity, never truncate"
        )
    padded = torch.zeros((len(cells), args.skv4_stage15_candidates), dtype=torch.long)
    for index, pool in enumerate(pools):
        padded[index, : len(pool)] = pool
    return coarse_tags, selected, pools, counts, padded


def prepare(
    tt,
    device,
    q,
    args,
    *,
    index,
    static_buffers,
    wave=0,
    raw=None,
    destinations=None,
    initialize=True,
):
    """Build both Stage-I programs before observing any runtime survivor count."""
    if (args.n_conc, args.seq_len) != (1, 1):
        raise ValueError("live Stage I requires batch and sequence length one")
    layout = HeadLayout(args.n_heads, args.n_kv_heads)
    tasks = (layout.waves if destinations is None else layout.resident_waves)[wave]
    slots = len(tasks)
    attention_zones = index._zones
    if getattr(args, "visible_length", None) is not None:
        attention_zones = attention_zones.visible(args.visible_length)
    cells = index._runtime_cells()
    if len(cells) != layout.n_kv_heads:
        raise ValueError("Stage I and index KV counts differ")
    live_cells = [dict(cells[job.kv], live_mask=job.mask) for job in tasks]

    groups = _worker_groups(device)[:slots]
    coarse_groups, query_points, parallel = _coarse_wave(device, layout, wave)
    coarse_groups = coarse_groups[:slots]
    writers = len(query_points) // SLOTS
    query_points = query_points[: slots * writers]
    # Short codebooks have fewer chunks than reserved Coarse workers.
    # Notify exactly the cohorts that participate in this launch.
    coarse_groups = selector_groups(live_cells, coarse_groups)
    prepared_query = query_prepare.build(
        tt,
        device,
        None,
        [cell["lam"] for cell in cells],
        layout=layout,
        wave=wave,
        raw=raw,
        destinations=destinations,
        profile=os.environ.get("SKV4_QUERY_PREPARE_PROFILE", "0") == "1",
        core_points=query_points,
        writers=writers,
        consumer_groups=coarse_groups,
        consumer_ready_semaphore=int(CoarseSemaphore.QUERY_READY),
        static_scale=static_buffers["query_scales"],
        head_dim=index._spec.head_dim,
    )
    if raw is None:
        query_prepare.bind(tt, prepared_query, q)
    coarse = build_coarse(
        tt,
        device,
        live_cells,
        coarse_groups,
        select=True,
        debug_heads=getattr(args, "skv4_debug_indices", False),
        external_queries=prepared_query["coarse"],
        external_norms=prepared_query["norm"],
        wait_query=True,
        static_buffers=[static_buffers["coarse"][job.kv] for job in tasks],
    )
    qp = prepared_query["program"]
    cp = coarse["descriptor"]
    combined = tt.ProgramDescriptor(
        kernels=[*qp.kernels, *cp.kernels],
        # QP common allocations stay before owner-only allocations; Coarse
        # ranges are disjoint, so their CB IDs/addresses cannot disturb them.
        cbs=[*qp.cbs, *cp.cbs],
        semaphores=[*qp.semaphores, *cp.semaphores],
    )
    combined_io = [*prepared_query["io"], *coarse["io"]]

    def run_coarse():
        tt.generic_op(combined_io, combined)

    tag_tensors = [state["selection"]["output"] for state in coarse["states"]]
    upper_tensors = [state["upper"] for state in coarse["states"]]
    partitions = selection_partitions(cells)
    fine = build_fine(
        tt,
        device,
        live_cells,
        groups,
        score=True,
        select=True,
        external_tags=tag_tensors,
        dynamic_external=True,
        shared_upper=upper_tensors,
        external_queries=prepared_query["fine"],
        capture_scores=False,
        partitions=partitions,
        direct_cids=destinations is not None or layout.requires_tile_join,
        static_buffers=[static_buffers["fine"][job.kv] for job in tasks],
        scratch_in_dram=getattr(args, "append_enabled", False),
    )

    # Initialize the programs without reconstructing a host candidate pool.
    # Fine itself was already built without observing these runtime counts.
    if initialize:
        run_coarse()
        fine["run"]()
        tt.synchronize_device(device)

    def run():
        run_coarse()
        fine["run"]()

    return dict(
        cells=live_cells,
        tasks=tasks,
        layout=layout,
        reference_index=index,
        attention_zones=attention_zones,
        meta={"nprobe_source": index._nprobe_source},
        coarse=coarse,
        coarse_tags=None,
        fine=fine["states"],
        selected=None,
        pools=None,
        counts=None,
        candidates=None,
        run=run,
        program_count=2,
        programs=(dict(descriptor=combined, io=combined_io, run=run_coarse), fine),
        query_prepare=prepared_query,
        query_prepare_overlapped=True,
        coarse_parallel=parallel,
        worker_groups=[len(group) for group in groups],
        fine_partitions=[partitions or item["workers"] // 4 for item in fine["states"]],
        coarse_worker_groups=[len(group) for group in coarse_groups],
        cluster_ids=[state["output"] for state in fine["states"]],
    )


def bind_query(tt, state, q):
    """Overwrite the one stable raw GDDR query buffer."""
    query_prepare.bind(tt, state["query_prepare"], q)


def refresh_handoff(tt, state, args, *, q=None):
    """Refresh host references from the most recently completed query."""
    state["cells"] = state["reference_index"]._reference_cells(q)
    values = _read_handoff(
        tt, state["cells"], state["coarse"]["states"], state["fine"], args
    )
    coarse_tags, selected, pools, counts, candidates = values
    state.update(
        coarse_tags=coarse_tags,
        selected=selected,
        pools=pools,
        counts=counts,
        candidates=candidates,
    )
    return candidates, counts


def verify_initial(tt, state, stage15):
    """Verify the initialization query before any per-run Q replacement."""
    packet = (
        tt.to_torch(stage15["cluster_ingest"]["counts"])
        .reshape(len(state["cells"]), 16)
        .long()
    )
    if (packet[:, 1] != 0).any():
        check_query_errors(packet[:, :2].tolist())
        raise RuntimeError(f"Stage1.5 ingestion failed: {packet[:, :2].tolist()}")
    state["counts"] = packet[:, 0].tolist()
    stage15["cluster_ingest_status"] = packet.tolist()
    if stage15["cluster_ingest"].get("diagnostics"):
        refresh_handoff(
            tt,
            state,
            SimpleNamespace(
                skv4_stage15_candidates=stage15["cluster_ingest"]["capacity"],
            ),
        )
        from seoulkv4._kernels.stage15.seoulkv4_stage15_ingest import verify

        verify(tt, stage15["cluster_ingest"], state["cells"], state["selected"])
    state["live_verified"] = True


def metadata(state):
    return dict(
        summary_precomputed=True,
        summary_codec="group-scale-32-v1",
        coarse="live int2-prepacked unsigned-native-BFP4 dot, FP32 recenter/intervals and dense head masks with block counts",
        coarse_upper_layout=(
            f"interleaved page pairs ({state['reference_index']._spec.head_dim // 4}B/centroid, "
            "one shared T1 tensor)"
        ),
        fine="runtime-dynamic merged 2->4-bit Fine, block-cached shared upper words",
        fine_lower_page_bytes=[item["lower_page_bytes"] for item in state["fine"]],
        selection=(
            "Coarse K512 lower-bound thresholds -> upper-bound survivor masks; "
            "Fine odd-BF16/post-scale K512"
        ),
        output_contract="live cluster IDs/counts in T1; no expanded token handoff",
        centroid_codec="fp16-scale-odd-v1",
        centroid_scale_group=32,
        centroid_scale_t1_bytes=sum(
            ((int(cell.get("ncentroids", 0)) // 32 + 15) // 16) * 64
            for cell in state["reference_index"]._runtime_cells()
        ),
        interval_output_t2_bytes=0,
        debug_head_positions_t2_bytes=sum(
            0 if item["heads"] is None else 4 * int(cell["p"]) * 4
            for item, cell in zip(state["coarse"]["states"], state["cells"])
        ),
        coarse_survivors=(
            None
            if state["coarse_tags"] is None
            else [len(tags) for tags in state["coarse_tags"]]
        ),
        reference_live_candidates=state["counts"],
        program_count=state["program_count"],
        workers=sum(state["worker_groups"]),
        worker_groups=state["worker_groups"],
        fine_partitions=state["fine_partitions"],
        coarse_worker_groups=state["coarse_worker_groups"],
        query_prepare_workers=len(state["query_prepare"]["core_points"]),
        query_prepare_overlapped=state["query_prepare_overlapped"],
        nprobe_source=state["meta"].get("nprobe_source"),
        live_verified=state.get("live_verified", False),
    )
