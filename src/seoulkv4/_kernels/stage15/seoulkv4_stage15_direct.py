"""Single-program Stage1.5 with producer-owned L1, no intermediate tensors.

Static decode also fills the first complete tiles of each refinement reader's
middle cache. Optional debug snapshots are outputs only. Uniform CB layout
makes peer CB addresses equal across a KV group.
"""

import os

from seoulkv4._kernels.codegen import stage15 as source_codegen
from seoulkv4._kernels.codegen.compact_rows import MIDDLE_TILES_PER_READER
from seoulkv4._kernels.common.seoulkv4_cluster_blocks import PREFIX_BLOCK_ROWS
from seoulkv4._kernels.stage15.abi import Stage15CB as CB
from seoulkv4._kernels.stage15.abi import Stage15Semaphore as SEM


def native_profile_enabled():
    """Honor the same diagnostic role filter as refinement kernels."""
    selected = os.environ.get("SKV4_NATIVE_PROFILE_ROLE", "")
    return os.environ.get("SKV4_NATIVE_MARKERS") == "1" and selected in ("", "stage15")


def compute_source(n, workers, debug_snapshots=False, *, head_dim=256):
    from seoulkv4._kernels.stage15.abi import STAGE15_COMPUTE_CT

    return source_codegen.compute(
        n=n, profile=native_profile_enabled(), head_dim=head_dim, debug=debug_snapshots
    ), STAGE15_COMPUTE_CT.pack(None, tensors={}, n=n, phase=2, k=2048, workers=workers)


def build_direct(
    tt,
    device,
    query,
    *,
    groups,
    slots,
    context,
    n15,
    workers,
    pad,
    union_m15,
    debug_snapshots=False,
    cluster_ingest,
    scratch_in_dram=False,
    middle_plane=None,
    live_mask=15,
):
    from seoulkv4._kernels.common.core_ranges import core_ranges

    if cluster_ingest.get("kind") != "distributed":
        raise ValueError("Stage1.5 requires distributed cluster ingestion")
    if debug_snapshots != cluster_ingest["diagnostics"]:
        raise ValueError("Stage 1.5 ingest and scorer diagnostics must agree")
    n = n15 // (workers * 4)
    local = n * 4
    chunks = (local + 2047) // 2048
    bitmap_domain = n15
    points = [p for g in groups for p in g]
    cores = core_ranges(tt, points)

    def alloc(rows, cols, dtype):
        return tt.allocate_tensor_on_device(
            tt.Shape((1, 1, rows, cols)),
            dtype,
            tt.ROW_MAJOR_LAYOUT,
            device,
            tt.DRAM_MEMORY_CONFIG if scratch_in_dram else tt.L1_MEMORY_CONFIG,
        )

    widths = {layout["prefix_bytes"] * 4 for layout in cluster_ingest["layouts"]}
    if len(widths) != 1:
        raise ValueError("stage 1.5 requires one width across all posting lists")
    dim = widths.pop()
    row_bytes = dim // 4
    prefix_pages = slots * 4 * ((union_m15 + 1023) // 1024)
    ids = alloc(slots, 4 * union_m15, tt.uint32)
    prefix = alloc(prefix_pages, 1024 * row_bytes, tt.uint8)
    counts = alloc(slots, 4, tt.uint32)
    shapes = [
        (slots * workers * 4, pad, tt.bfloat16),
        (slots * workers * 4, pad, tt.uint32),
        (slots * 4, workers * 2048, tt.bfloat16),
        (slots * 4, workers * 2048, tt.uint32),
        (slots * 4, 2048, tt.bfloat16),
        (slots * 4, 2048, tt.uint32),
    ]
    debug = [alloc(*s) for s in shapes] if debug_snapshots else []
    io = [query, ids, prefix, counts, *debug]
    from seoulkv4._kernels.stage15.abi import (
        ingest_abi,
        LOCAL_MIDDLE_CT,
        LOCAL_MIDDLE_IO,
        STAGE15_COMPUTE_RT,
        stage15_abi,
    )

    runtime_abi, compile_abi = stage15_abi(workers, debug=debug_snapshots)
    io_names = compile_abi.tensors
    named_io = dict(zip(io_names, io))
    ct = compile_abi.pack(
        tt,
        tensors=named_io,
        n=n,
        workers=workers,
        pad=pad,
        m=union_m15,
        debug=int(debug_snapshots),
        chunks=chunks,
        bitmap_domain=bitmap_domain,
    )
    middle = None
    local_args = ""
    if middle_plane is not None:
        if scratch_in_dram or middle_plane.shape[-1] != dim:
            raise ValueError("local middle requires four-token GDDR blocks and retained L1")
        pages = ((union_m15 + 31) // 32) * 2
        middle = alloc(slots * 4 * pages, 16 * row_bytes // 4, tt.uint32)
        local_args = f"#define SKV4_LOCAL_CT {len(ct)}\n" + LOCAL_MIDDLE_IO.cpp_defines(
            "SKV4_LOCAL_RT", base=runtime_abi.words
        )
        runtime_abi = runtime_abi.then(LOCAL_MIDDLE_IO)
        extra = dict(residual2=middle_plane, saved_middle=middle)
        named_io.update(extra)
        ct.extend(LOCAL_MIDDLE_CT.pack(tt, tensors=extra))
        io.extend(extra[name] for name in LOCAL_MIDDLE_CT.tensors)
    rt, cr = {}, tt.RuntimeArgs()
    for slot, group in enumerate(groups):
        physical = [
            device.worker_core_from_logical_core(tt.CoreCoord(*p)) for p in group
        ]
        for first in range(0, len(physical), 4):
            quad = physical[first : first + 4]
            area = (max(p.x for p in quad) - min(p.x for p in quad) + 1) * (
                max(p.y for p in quad) - min(p.y for p in quad) + 1
            )
            if len({(p.x, p.y) for p in quad}) != 4 or area != 4:
                raise ValueError("shared query requires four-core physical rectangles")
        peers = [v for c in physical for v in (c.x, c.y)]
        for worker, (x, y) in enumerate(group):
            addresses = {name: t.buffer_address() for name, t in named_io.items()}
            rt[x, y] = runtime_abi.pack(
                worker=worker, slot=slot, context=context, peers=peers, **addresses
            )
            cr[x][y] = STAGE15_COMPUTE_RT.pack(
                worker=worker,
                chunks=chunks,
                tail=local - (chunks - 1) * 2048,
                shard=worker // 4,
                live=local,
            )
    compute, cct = compute_source(n, workers, debug_snapshots, head_dim=dim)

    def kernel(src, config, cta, rta, targets=cores):
        return tt.KernelDescriptor(
            kernel_source=src,
            source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=targets,
            compile_time_args=cta,
            runtime_args=rta,
            config=config,
        )

    cbs = []
    scratch_bytes = 0

    def cb(i, dtype, size, pages=1, *, tile=None):
        nonlocal scratch_bytes
        scratch_bytes += size * pages
        fmt = dict(buffer_index=i, data_format=dtype, page_size=size)
        if tile is not None:
            fmt["tile"] = tile
        cbs.append(
            tt.CBDescriptor(
                total_size=size * pages,
                core_ranges=cores,
                format_descriptors=[tt.CBFormatDescriptor(**fmt)],
            )
        )

    cb(
        CB.QUERY, tt.bfloat16, 256, dim // 32,
        tile=tt.TileDescriptor(height=4, width=32),
    )
    cb(CB.DECODED_KEYS, tt.bfloat16, 2048, dim // 32)
    from seoulkv4._kernels.stage15.stage15_overlap import gather_batch

    profile = native_profile_enabled()
    writer_source = source_codegen.writer(
        profile=profile, debug=debug_snapshots, head_dim=dim, local_args=local_args
    )
    cb(CB.QUERY_CONTROL, tt.uint8, ((n + 123) // 64) * 64)
    cb(
        CB.PACKED_PREFIX,
        tt.uint32,
        32 * (dim // 4),
        n // 32,
        tile=tt.TileDescriptor(height=32, width=16),
    )
    cb(CB.TOKEN_IDS, tt.uint32, n * 4)
    cb(CB.HEAD_SCORES, tt.uint8, 4 * n * 2)
    cb(CB.LOCAL_SCORE_TILES, tt.bfloat16, 2048, chunks * 2)
    cb(CB.FRONTIER_VALUES, tt.bfloat16, 2048, 2)
    cb(CB.FRONTIER_INDICES, tt.uint32, 4096, 2)
    cb(CB.PEER_VALUES, tt.bfloat16, 2048, workers)
    cb(CB.PEER_INDICES, tt.uint32, 4096, workers)
    cb(CB.MERGED_VALUES, tt.bfloat16, 2048, 2)
    cb(CB.MERGED_INDICES, tt.uint32, 4096, 2)
    cb(CB.SCORE_TILES, tt.bfloat16, 2048, 2)
    bitmap_bytes = ((bitmap_domain + 511) // 512) * 64
    stride = ((n // 32 * 4 + 123) // 64) * 64
    # Each helper receives its ID slice into its own first exchange tile.
    # At the root each tile is one independent bitmap, at a fixed stride.
    slice_bytes = ((union_m15 + 16 * workers - 1) // (16 * workers)) * 64
    if workers != 6 or max(slice_bytes, bitmap_bytes) > 4096:
        raise ValueError(
            "Stage 1.5 requires six bitmap slices of at most one UInt32 tile"
        )
    cb(CB.UNION_BITMAP, tt.uint32, 4096)
    cb(CB.UNION_LAYOUT, tt.uint8, 4 * stride + n * 4)
    cb(CB.UNION_CONTROL, tt.uint32, ((workers * 16 + 63) // 64) * 64)
    cb(CB.UNION_RECORDS, tt.uint8, n * row_bytes + 4 * (n * 4 + 64) + 64)
    cb(CB.BITMAP_EXCHANGE, tt.uint32, 4096, workers)
    if debug_snapshots:
        tail = pad - local
        cb(CB.DEBUG_SCRATCH, tt.uint8, ((4 * (n + tail) + tail * 2 + 63) // 64) * 64)
    readers = []
    ingest_sem = SEM.INGEST_JOIN
    cb(
        CB.INGEST_SCRATCH,
        tt.uint8,
        max(part["scratch"] for part in cluster_ingest["parts"]),
    )
    cb(CB.COMPUTE_CONTROL, tt.uint32, 64)
    cb(CB.WRITER_CONTROL, tt.uint32, 64)
    cb(CB.QUERY_READY, tt.uint32, 64)
    cb(CB.COMPACT_TOPK_INPUT, tt.uint32, 4096)
    block_rows = PREFIX_BLOCK_ROWS
    if any(
        layout["prefix_block_rows"] != block_rows
        for layout in cluster_ingest["layouts"]
    ):
        raise ValueError("unsupported Stage 1.5 prefix block size")
    # Reserve room to align the first block with the DRAM bank page.
    cb(CB.TILE_LAYOUT_SCRATCH, tt.uint8, 32 * block_rows * (dim // 4) + 64)
    if middle is not None:
        # Published IDs, two fragment buffers, two dense tiles and one
        # aligned BRISC page ring. NCRISC reuses the dead prefix ring.
        cb(CB.LOCAL_MIDDLE, tt.uint8, n * 4 + 1024 + 64 * row_bytes + 32 * dim + 64)
    # Keep existing CB addresses symmetric, including the extra scratch.
    ingest_rt, _ = ingest_abi(debug_snapshots)
    fused_runtime = runtime_abi.then(ingest_rt.prefixed("ingest"))
    rt_offset = fused_runtime.offset("ingest_fine")
    # Split whole KV groups across NoCs. Keep each group's multicast peers
    # together and leave read requests on the default VC 1. BRISC uses the
    # opposite NoC on each worker, with one writer descriptor per network.
    split = len(groups) // 2
    for slot, (group, part) in enumerate(zip(groups, cluster_ingest["parts"])):
        ict = list(ct) + part["compile"]
        irt = tt.RuntimeArgs()
        for x, y in group:
            # Both fragments have already been checked by their named packers.
            irt[x][y] = rt[x, y] + part["input_args"]
            assert len(irt[x][y]) == fused_runtime.words
        source = source_codegen.reader(
            profile=profile,
            ct_offset=len(ct),
            live_mask=live_mask,
            rt_offset=rt_offset,
            ingest_sem=ingest_sem,
            local_args=local_args,
            prefix_bytes=cluster_ingest["layouts"][slot]["prefix_bytes"],
            debug=debug_snapshots,
        )
        readers.append(
            kernel(
                source,
                tt.DataMovementConfigDescriptor(
                    processor=tt.DataMovementProcessor.RISCV_1,
                    noc=tt.NOC.NOC_1 if slot < split else tt.NOC.NOC_0,
                ),
                ict,
                irt,
                core_ranges(tt, group),
            )
        )
        io.extend(part["io"])
    writers = []
    for assigned, noc in (
        (groups[:split], tt.NOC.NOC_0),
        (groups[split:], tt.NOC.NOC_1),
    ):
        if not assigned:
            continue
        targets = [p for group in assigned for p in group]
        wrt = tt.RuntimeArgs()
        for x, y in targets:
            wrt[x][y] = rt[x, y]
        writers.append(
            kernel(
                writer_source,
                tt.DataMovementConfigDescriptor(
                    processor=tt.DataMovementProcessor.RISCV_0, noc=noc
                ),
                ct,
                wrt,
                core_ranges(tt, targets),
            )
        )
    descriptor = tt.ProgramDescriptor(
        kernels=[
            *readers,
            kernel(
                compute,
                tt.ComputeConfigDescriptor(
                    math_fidelity=tt.MathFidelity.HiFi2,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=True,
                ),
                cct,
                cr,
            ),
            *writers,
        ],
        cbs=cbs,
        semaphores=[
            tt.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0)
            for i in SEM
        ],
    )

    def run():
        tt.generic_op(io, descriptor)
        return ids, None

    snapshots = debug if debug else [None] * 6
    return dict(
        run=run,
        ids=ids,
        scores=None,
        prefix2=prefix,
        stage15_prefix_bytes=prefix_pages * 1024 * row_bytes,
        union_counts=counts,
        local_middle=middle,
        middle_tiles_per_reader=MIDDLE_TILES_PER_READER if middle is not None else 0,
        descriptor=descriptor,
        io=io,
        program_count=1,
        cluster_ingest_fused=True,
        raw_scores=snapshots[0],
        raw_ids=snapshots[1],
        list_scores=snapshots[2],
        list_ids=snapshots[3],
        head_scores=snapshots[4],
        head_positions=snapshots[5],
        local_topk=None,
        topk=None,
        union=dict(ids=ids, prefix2=prefix, counts=counts),
        stage15_head_frontier_layout="runtime-compact-pair-or-source-position",
        stage15_bitmap_domain=bitmap_domain,
        stage15_candidates=n15,
        stage15_per_head=2048,
        stage15_union_per_head=union_m15,
        stage15_prefix_block_rows=block_rows,
        stage15_prefix_fetch_bytes=block_rows * row_bytes,
        stage15_keys_per_packed_tile=32,
        stage15_compact_query_tiles=dim // 32,
        stage15_aggregate_centering=False,
        stage15_record_layout="dense-key-major-v2",
        stage15_conversion_epoch=None,
        stage15_conversion_batch=1,
        stage15_early_compact=True,
        stage15_head_ready=True,
        stage15_shared_query=True,
        stage15_gather_batch=gather_batch(),
        stage15_frontier_ready=False,
        stage15_early_bitmap=True,
        stage15_scoring="compact narrow-tile SFPU BF16 + four-head matmul",
        stage15_gddr_policy=(
            "prefix and complete middle tiles from GDDR, shared L1 output"
            if middle is not None else "original CB input retained, append output in GDDR"
        ),
        stage15_prefix_delivery="source-owned direct CB to balanced "
        + ("GDDR" if scratch_in_dram else "L1")
        + " output",
        stage15_route_l1_bytes=0,
        stage15_packed_cache_l1_bytes=0,
        stage15_candidate_cache_l1_bytes=0,
        stage15_scorer_shards=workers * 4,
        stage15_shards=workers,
        worker_groups=groups,
        spatial_workers_per_slot=workers * 4,
        stage15_handoff="source-owned union; balanced live output",
        stage15_dynamic_input_count=True,
        stage15_worker_capacity=n,
        stage16_candidates=4 * union_m15,
        debug_snapshots=debug_snapshots,
        persistent_tensor_count=3 + int(middle is not None),
        snapshot_tensor_count=len(debug),
        scratch_bytes_per_core=scratch_bytes,
        # The dense input and token IDs stay live through local selection.
        retained_input_bytes_per_core=n * (dim // 4 + 4),
    )
