"""Stable GDDR Q input and persistent L1 device-prepared operands."""

from __future__ import annotations

import struct

import torch

from seoulkv4._heads import TILE_ROWS, HeadLayout, validate_q_heads
from seoulkv4._spec import TilePlan
from seoulkv4._kernels.codegen.plane_tiles import plane_order
from seoulkv4._kernels.codegen.query_prepare import emit
from seoulkv4._kernels.query_prepare import abi
from seoulkv4._kernels.common.cb_layout import direct_fp32_config
from seoulkv4._kernels.common.query_metadata import (
    SUM_WORD_OFFSET,
    allocate_status,
    query_sum,
    scaled_norm,
)
from seoulkv4._kernels.common.core_ranges import core_ranges
from seoulkv4._kernels.stage1_coarse.coarse_native_codec import (
    fine_coordinate_order,
    stripe_order,
)
from seoulkv4._kernels.stage15.stage15_sfpu_native import coordinate_order


def prepack_scale_tiles(scales):
    """Canonical archive format, eight zero-padded FP32 tiles per GQA group."""
    heads = scales.shape[0]
    tiles = torch.zeros(heads, 8, 4, 16, 16, dtype=torch.float32)
    # TT tile faces: top-left, top-right, bottom-left, bottom-right.
    scales = torch.nn.functional.pad(scales, (0, 256 - scales.shape[-1]), value=1e-9)
    rows = scales.float().reshape(heads, 8, 2, 16)
    tiles[:, :, :2, :4, :] = rows[:, :, :, None, :]
    return tiles.contiguous().view(torch.uint8).reshape(heads, 32768)


def device_scale_pages(tiles):
    """Store one 256-byte page per live face, in group/tile/face order."""
    faces = tiles.reshape(tiles.shape[0], 8, 4, 16, 64)
    return faces[:, :, :2, :4, :].contiguous().view(abi.scale_shape(len(tiles)))


def archive_scale_tiles(pages):
    """Restore the original tile layout on explicit device index export."""
    heads = pages.shape[0] // abi.SCALE_FACES_PER_GROUP
    tiles = torch.zeros((heads, 8, 4, 16, 64), dtype=torch.uint8)
    tiles[:, :, :2, :4, :] = pages.reshape(heads, 8, 2, 4, 64)
    return tiles.view(heads, 32768)


def reference(q, scales, lambdas):
    """Independent host operands used only by offline/readback checks."""
    dim = q.shape[-1]
    scales = torch.nn.functional.pad(scales, (0, 256 - dim))
    qg = (
        torch.nn.functional.pad(q, (0, 256 - dim))
        .reshape(len(lambdas), TILE_ROWS, 256)
        .bfloat16()
    )
    coarse, fine = [], []
    for group in qg:
        qc = torch.zeros(1, 1, 32, 256, dtype=torch.bfloat16)
        qf = torch.zeros_like(qc)
        qc[0, 0, :4] = group[:, stripe_order(dim)[coordinate_order()]]
        qf[0, 0, :4] = group[:, fine_coordinate_order(dim)]
        coarse.append(qc[..., :dim])
        fine.append(qf)
    from seoulkv4._kernels.stage15.seoulkv4_stage15_matrix import prepare_matrix_query
    from seoulkv4._kernels.stage16.seoulkv4_union_matrix import matrix_query

    # The raw product can overflow even when all final operands fit.
    q15 = (qg.float() * (scales[:, None] / 64)).bfloat16()
    qs = (qg.float() * (scales[:, None] / 256)).bfloat16()
    norms = scaled_norm(qg, torch.as_tensor(lambdas)[:, None])
    return dict(
        coarse=coarse,
        fine=fine,
        norm=norms,
        query_sum=query_sum(qg),
        stage15=prepare_matrix_query(q15, dim),
        matrix=matrix_query(qs, dim),
        compact=q.reshape(1, 1, len(lambdas) * TILE_ROWS, dim).bfloat16(),
    )


def build(
    tt,
    device,
    scales,
    lambdas,
    *,
    profile=False,
    writers=abi.WRITERS_PER_GROUP,
    core_points=None,
    consumer_groups=None,
    consumer_ready_semaphore=0,
    static_scale=None,
    head_dim=256,
    layout=None,
    wave=0,
    raw=None,
    destinations=None,
):
    if layout is None:
        layout = HeadLayout(len(lambdas) * TILE_ROWS, len(lambdas))
    logical = layout.waves[wave]
    tasks = logical if destinations is None else layout.resident_waves[wave]
    slots = len(tasks)
    if len(lambdas) != layout.n_kv_heads or (
        scales is not None and tuple(scales.shape) != (layout.n_kv_heads, head_dim)
    ):
        raise ValueError("expected one scale and lambda per KV head")
    if scales is None and static_scale is None:
        raise ValueError("key scale tiles required")
    if static_scale is not None and tuple(static_scale.shape) != abi.scale_shape(
        layout.n_kv_heads
    ):
        raise ValueError("expected compact QueryPrepare scale pages")
    if scales is not None and (not torch.isfinite(scales).all() or (scales <= 0).any()):
        raise ValueError("positive finite key scales required")

    consumers = [[] for _ in tasks] if consumer_groups is None else consumer_groups
    if len(consumers) != slots or any(
        len(g) > abi.MAX_COARSE_CONSUMERS for g in consumers
    ):
        raise ValueError("one bounded Coarse consumer group per Q group required")

    def allocate(shape, *, tiled=False, dram=False, dtype=None):
        return tt.allocate_tensor_on_device(
            tt.Shape(shape),
            tt.bfloat16 if dtype is None else dtype,
            tt.TILE_LAYOUT if tiled else tt.ROW_MAJOR_LAYOUT,
            device,
            tt.DRAM_MEMORY_CONFIG if dram else tt.L1_MEMORY_CONFIG,
        )

    # All waves bind the same packed input once. Only the internal tile has padding.
    raw_shape = (1, 1, len(layout.tiles), layout.page_rows * head_dim)
    if raw is None:
        raw = allocate(raw_shape, dram=True)
    elif tuple(raw.shape) != raw_shape:
        raise ValueError("raw Q page count or stride changed")
    # The resident worker assignment can differ from the packed matrix
    # order. Issue disjoint row writes directly to the final logical pages.
    outputs = {} if destinations is None else destinations
    scale = (
        static_scale
        if static_scale is not None
        else tt.from_torch(
            device_scale_pages(prepack_scale_tiles(scales)),
            dtype=tt.uint8,
            layout=tt.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=tt.L1_MEMORY_CONFIG,
        )
    )
    plan = TilePlan(head_dim)
    # Live consumers use two adjacent 4x16 faces, in the exact order of
    # their 256 B matmul operand. Standalone diagnostics use full tiles.
    coarse = [
        allocate((plan.tiles, 128))
        if group
        else allocate((1, 1, 32, plan.dim), tiled=True)
        for group in consumers
    ]
    fine = [allocate((1, 1, 32, 256), tiled=True) for _ in tasks]
    norm = [allocate((1, 64), dtype=tt.uint8) for _ in tasks]
    # A packed page holds the top two tile faces. Every producer owns
    # four rows and adjacent same-KV producers write disjoint slices.
    fold = min(layout.blocks, 16 // TILE_ROWS)
    if slots % fold or any(
        job.kv != logical[i // fold * fold].kv for i, job in enumerate(logical)
    ):
        raise ValueError("score query faces must be full and KV-local")

    def destination(batch):
        if batch not in outputs:
            outputs[batch] = dict(
                status=allocate_status(tt, device, slots),
                stage15=allocate((1, slots // fold, 32, 256), tiled=True),
                matrix=allocate((1, slots // fold, 64, 256), tiled=True),
                compact=allocate((1, 1, slots * TILE_ROWS, head_dim)),
            )
        return outputs[batch]

    own = destination(wave)
    touched = {wave}
    grid = device.compute_with_storage_grid_size()
    writer_count = slots * writers
    scratch_bytes = 5 * abi.packet_bytes(writers) + 64
    points = (
        [(x, y) for y in range(grid.y) for x in range(grid.x)][:writer_count]
        if core_points is None
        else list(core_points)
    )
    if len(points) != writer_count or len(set(points)) != writer_count:
        raise ValueError(f"QueryPrepare requires {writer_count} writer cores")
    if any(not (0 <= x < grid.x and 0 <= y < grid.y) for x, y in points):
        raise ValueError("QueryPrepare core outside worker grid")
    consumer_points = [point for group in consumers for point in group]
    if len(set(consumer_points)) != len(consumer_points) or set(points) & set(
        consumer_points
    ):
        raise ValueError("QueryPrepare and Coarse consumers must use disjoint cores")
    owners = points[:slots]
    groups = [points[g::slots] for g in range(slots)]
    physical = {
        point: device.worker_core_from_logical_core(tt.CoreCoord(*point))
        for point in points + consumer_points
    }
    launch_groups = {}
    sources = {
        role: emit(
            role=role,
            writers=writers,
            fold=fold,
            profile=profile,
            page_rows=layout.page_rows,
            coarse_order=plane_order(head_dim),
            fine_order=fine_coordinate_order(head_dim),
            head_dim=head_dim,
            upper_order=stripe_order(head_dim)[coordinate_order()],
            matrix_order=plane_order(head_dim, 4),
        )
        for role in ("reader", "compute", "writer")
    }
    cb = abi.QueryPrepareCB
    all_cores = core_ranges(tt, points)
    owner_cores = core_ranges(tt, owners)
    cbs = [
        tt.CBDescriptor(
            total_size=page * count,
            core_ranges=cores,
            format_descriptors=[
                tt.CBFormatDescriptor(
                    buffer_index=int(index), data_format=dtype, page_size=page
                )
            ],
        )
        # Common CBs come first and have identical core sets: peer copies use
        # the same L1 addresses. Owner-only allocations cannot disturb these.
        for index, dtype, page, count, cores in (
            (cb.RAW_QUERY, tt.uint8, 2048, 1, all_cores),
            (cb.PRODUCT_TILES, tt.float32, 4096, plan.tiles, all_cores),
            (cb.OUTPUT_SCRATCH, tt.uint8, scratch_bytes, 1, all_cores),
            (cb.QUERY_TILES, tt.bfloat16, 2048, plan.tiles, owner_cores),
            (cb.SCALE_TILES, tt.float32, 4096, plan.tiles, owner_cores),
            (cb.NORM_TILE, tt.float32, 4096, 2, owner_cores),
        )
    ]
    for group, (x, y) in enumerate(owners):
        batch, row = divmod(tasks[group].first // layout.page_rows, slots)
        target = destination(batch)
        touched.add(batch)
        tensors = dict(
            coarse=coarse[group],
            fine=fine[group],
            norm=norm[group],
            stage15=target["stage15"],
            matrix=target["matrix"],
            compact=target["compact"],
        )
        input_tensors = dict(raw_query=raw, scales=scale, status=target["status"])
        peers = [
            coord
            for point in groups[group][1:]
            for coord in (physical[point].x, physical[point].y)
        ]
        # The launch ABI reserves all peer slots, including when only the owner writes.
        peers.extend([0] * (2 * (abi.WRITERS_PER_GROUP - writers)))
        lambda_bits = struct.unpack(
            "<I", struct.pack("<f", float(lambdas[tasks[group].kv]))
        )[0]
        owner_fields = dict(
            lambda_bits=lambda_bits,
            owner_x=physical[(x, y)].x,
            owner_y=physical[(x, y)].y,
            consumer_count=len(consumers[group]),
            consumers=[
                coord
                for point in consumers[group]
                for coord in (physical[point].x, physical[point].y)
            ]
            + [0] * (2 * (abi.MAX_COARSE_CONSUMERS - len(consumers[group]))),
        )
        configs = (
            (
                "reader",
                abi.READER_RT,
                abi.READER_CT,
                input_tensors,
                dict(
                    group=row,
                    page=tasks[group].first // layout.page_rows,
                    kv=tasks[group].kv,
                ),
                {},
                tt.ReaderConfigDescriptor(),
            ),
            (
                "compute",
                None,
                abi.COMPUTE_CT,
                {},
                {},
                dict(lambda_bits=lambda_bits),
                # The 1e-9 scale floor is not a BF16 value. Preserve its
                # mantissa through multiplication before rounding the product.
                direct_fp32_config(tt, tt.MathFidelity.HiFi4, cb.SCALE_TILES),
            ),
            (
                "writer",
                abi.WRITER_RT,
                abi.WRITER_CT,
                tensors,
                dict(group=row, peers=peers, worker=0, **owner_fields),
                dict(consumer_ready_semaphore=consumer_ready_semaphore),
                tt.WriterConfigDescriptor(),
            ),
        )
        launches = [(x, y, entry) for entry in configs]
        for worker, (wx, wy) in enumerate(groups[group][1:], start=1):
            launches.append(
                (
                    wx,
                    wy,
                    (
                        "writer",
                        abi.WRITER_RT,
                        abi.WRITER_CT,
                        tensors,
                        dict(group=row, peers=peers, worker=worker, **owner_fields),
                        dict(consumer_ready_semaphore=consumer_ready_semaphore),
                        tt.WriterConfigDescriptor(),
                    ),
                )
            )
        for x, y, (role, rt, ct, io, fields, compile_fields, config) in launches:
            compile_args = ct.pack(tt, tensors=io, **compile_fields)
            key = (role, tuple(compile_args))
            entry = launch_groups.setdefault(
                key,
                dict(
                    role=role,
                    ct=compile_args,
                    config=config,
                    points=[],
                    rt=tt.RuntimeArgs(),
                ),
            )
            entry["points"].append((x, y))
            entry["rt"][x][y] = (
                []
                if rt is None
                else rt.pack(
                    **{name: t.buffer_address() for name, t in io.items()}, **fields
                )
            )
    # Match Coarse's descriptor grouping: identical source/compile arguments
    # share one kernel across cores. Lambda differences remain distinct groups.
    kernels = [
        tt.KernelDescriptor(
            kernel_source=sources[entry["role"]],
            source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=core_ranges(tt, entry["points"]),
            compile_time_args=entry["ct"],
            runtime_args=entry["rt"],
            config=entry["config"],
        )
        for entry in launch_groups.values()
    ]
    program = tt.ProgramDescriptor(
        kernels=kernels,
        cbs=cbs,
        semaphores=[
            tt.SemaphoreDescriptor(
                id=int(sem),
                core_ranges=all_cores,
                initial_value=0,
            )
            for sem in abi.QueryPrepareSemaphore
        ],
    )
    io = [raw, scale, *coarse, *fine, *norm]
    for batch in sorted(touched):
        io.extend(
            outputs[batch][key] for key in ("stage15", "matrix", "compact", "status")
        )
    return dict(
        raw=raw,
        page_rows=layout.page_rows,
        fold=fold,
        tasks=tasks,
        **own,
        scales=scale,
        coarse=coarse,
        fine=fine,
        norm=norm,
        program=program,
        kernel_count=len(kernels),
        core_points=points,
        io=io,
        run=lambda: tt.generic_op(io, program),
    )


def validate_device_query(tt, q, *, device=None, head_dim=256, n_heads=None):
    """Metadata checks only; do not synchronize, upload or read back a query."""
    if not isinstance(q, tt.Tensor):
        raise ValueError("expected a CPU Torch or device TTNN BF16 Q [1,1,H,D]")
    if (
        len(q.shape) != 4
        or tuple(q.shape) != (1, 1, q.shape[2], head_dim)
        or q.dtype != tt.bfloat16
    ):
        raise ValueError("expected device BF16 Q [1,1,H,D]")
    validate_q_heads(int(q.shape[2]))
    if n_heads is not None and q.shape[2] != n_heads:
        raise ValueError("Q head count changed after initialization")
    if not tt.is_tensor_storage_on_device(q) or not q.is_allocated():
        raise ValueError("TTNN Q must have allocated device storage")
    source = q.device()
    if len(source.get_device_ids()) != 1:
        raise ValueError("TTNN Q must belong to a single-board MeshDevice")
    if device is not None and source.id() != device.id():
        raise ValueError("TTNN Q must belong to SeoulKV4's borrowed MeshDevice")
    if q.layout not in (tt.ROW_MAJOR_LAYOUT, tt.TILE_LAYOUT):
        raise ValueError("TTNN Q must use row-major or tile layout")


def _host_query_buffer(tt, raw_shape, shape):
    # Own one unpinned host tensor per engine, without tile padding.
    with torch.inference_mode(False):
        host = tt.from_torch(
            torch.zeros(raw_shape, dtype=torch.bfloat16, device="cpu"),
            dtype=tt.bfloat16,
            layout=tt.ROW_MAJOR_LAYOUT,
        )
        shard = host.host_buffer().get_shard(tt.MeshCoordinate([0, 0]))
        words = torch.from_dlpack(shard).view(torch.bfloat16)
        return host, words.view(shape)


def bind(tt, state, q):
    page_rows = state.get("page_rows", TILE_ROWS)
    raw_shape = tuple(state["raw"].shape)
    head_dim = raw_shape[-1] // page_rows
    n_heads = raw_shape[-2] * page_rows
    shape = (1, 1, n_heads, head_dim)
    if isinstance(q, torch.Tensor):
        if (
            tuple(q.shape) != shape
            or q.dtype != torch.bfloat16
            or q.device.type != "cpu"
        ):
            raise ValueError("expected CPU BF16 Q [1,1,H,D]")
        if "host_query" not in state:
            state["host_query"] = _host_query_buffer(tt, raw_shape, shape)
        host, rows = state["host_query"]
        # copy_ reads logical values, including strided and lazy negative Q.
        # TT-Metal 0.77 copies these unpinned writes into the command queue
        # before returning, so the next bind can reuse this storage.
        rows.copy_(q.detach())
        tt.copy_host_to_device_tensor(host, state["raw"])
        state["binding_source"] = "host"
        state.pop("device_query_buffers", None)
        return

    validate_device_query(
        tt, q, device=state["raw"].device(), head_dim=head_dim, n_heads=n_heads
    )
    # Keep the raw page addresses stable across layouts and traces.
    if q.layout == tt.TILE_LAYOUT:
        # Even ordinary 32x32 tiles lose signed zeros and subnormals through
        # v0.77 to_layout. Read the original words before any unsharding.
        from seoulkv4._build.encoding import untilize_into

        untilize_into(tt, q.device(), q, state["raw"], defer_sync=True)
        state["device_query_buffers"] = (q,)
        state["binding_source"] = "device"
        return
    source = q
    buffers = [q]
    if tt.is_sharded(source):
        source = tt.to_memory_config(source, tt.DRAM_MEMORY_CONFIG)
        buffers.append(source)
    source = tt.reshape(source, raw_shape)
    buffers.append(source)
    tt.copy(source, state["raw"])
    # Preserve intermediate allocations for externally captured device copies.
    state["device_query_buffers"] = tuple(buffers)
    state["binding_source"] = "device"


def _coarse_tile(rows):
    if rows.ndim == 4:
        return rows
    # Reverse 4x16 face packing at this diagnostic boundary only.
    top = rows.view(-1, 2, 4, 16).permute(2, 0, 1, 3).reshape(1, 1, 4, -1)
    return torch.nn.functional.pad(top, (0, 0, 0, 28))


def _score_slots(rows, fold):
    """Expand the shared top faces at the diagnostic boundary only."""
    if fold == 1:
        return rows
    slots = rows.shape[1] * fold
    live = rows.reshape(rows.shape[1], -1, 32, 256)[:, :, : fold * TILE_ROWS]
    part = live.reshape(rows.shape[1], -1, fold, TILE_ROWS, 256).permute(0, 2, 1, 3, 4)
    return torch.nn.functional.pad(part, (0, 0, 0, 32 - TILE_ROWS)).reshape(
        1, slots, -1, 256
    )


def readback(tt, state):
    metadata = torch.stack(
        [
            tt.to_torch(n).contiguous().view(torch.float32).flatten()
            for n in state["norm"]
        ]
    )
    return dict(
        coarse=[_coarse_tile(tt.to_torch(x)) for x in state["coarse"]],
        fine=[tt.to_torch(x) for x in state["fine"]],
        norm=metadata[:, :4],
        query_sum=metadata[:, SUM_WORD_OFFSET : SUM_WORD_OFFSET + 4],
        stage15=_score_slots(tt.to_torch(state["stage15"]), state["fold"]),
        matrix=_score_slots(tt.to_torch(state["matrix"]), state["fold"]),
        compact=tt.to_torch(state["compact"]),
    )
