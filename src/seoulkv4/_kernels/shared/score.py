"""Score all pages for each tile using a bounded number of matrix workers."""

from dataclasses import dataclass
from enum import IntEnum, unique
from typing import Any

from seoulkv4._build.dm import allocate, dataflow_program
from seoulkv4._heads import SLOTS, TILE_ROWS
from seoulkv4._kernels.codegen.shared_score import sources
from seoulkv4._kernels.shared import fusion
from seoulkv4._kernels.shared.pools import ROWS, program, score_pages


@unique
class ScoreCB(IntEnum):
    JOB = 0
    ACK = 1
    ROW_SCRATCH = 2
    QUERY = 3
    LIVE_CONTROL = 4
    PACKED_PREFIX = 5
    PACKED_CANDIDATES = 6
    DECODED_KEYS = 7
    PARTIAL_CACHE = 8
    HEAD_SCORE_ROWS = 9


@dataclass(frozen=True)
class Scores:
    bits: int
    pages: int
    rows: Any
    partial: Any = None


def buffers(tt, device, layout, pool, bits, *, fused=False, export=False, partial=None):
    tiles = len(layout.tiles)
    fold = min(layout.blocks, SLOTS)
    # Only diagnostics materialize BF16 runs. Retain their odd page
    # stride for a matching export and distribution across DRAM banks.
    stride, run = score_pages(bits, pool.stride)
    rows = None
    if not fused or export:
        rows = allocate(tt, device, layout.n_heads * stride, run, tt.bfloat16)
    if partial is not None:
        if (
            bits != 4
            or partial.shape[-1] != ROWS * TILE_ROWS * fold
            or partial.shape[0] < tiles // fold * pool.pages
        ):
            raise ValueError("invalid FP32 staging buffer")
    elif bits == 4:
        partial = allocate(
            tt,
            device,
            tiles // fold * pool.pages,
            ROWS * TILE_ROWS * fold,
            tt.uint32,
            l1=fused,
        )
    return Scores(bits, pool.pages, rows, partial)


def groups(stages):
    """Fill a Q tile from consecutive producers of the same KV."""
    tiles = [
        (wave, slot, job)
        for wave, stage in enumerate(stages)
        for slot, job in enumerate(stage["tasks"])
    ]
    # A 32x32 score tile holds two 16-row groups of FP32 cache pages.
    limit = ROWS // TILE_ROWS
    fold = min(limit, sum(job.kv == tiles[0][2].kv for _, _, job in tiles))
    jobs = []
    for first in range(0, len(tiles), fold):
        part = tiles[first : first + fold]
        wave, slot, job = part[0]
        if len(part) != fold or any(
            item.kv != job.kv
            or item.first != job.first + i * TILE_ROWS
            or producer != wave + (slot + i) // SLOTS
            or index != (slot + i) % SLOTS
            for i, (producer, index, item) in enumerate(part)
        ):
            raise ValueError("score tiles must be adjacent within the same KV")
        jobs.append((wave, slot, job))
    return fold * TILE_ROWS, jobs


def build(
    tt,
    device,
    spec,
    static,
    stages,
    pool,
    scores,
    *,
    inherited=None,
    selection=None,
    flow=dataflow_program,
    schedule=None,
    attention=None,
):
    dim = spec.head_dim
    bits = scores.bits
    q_rows, tasks = groups(stages)
    key = "stage15" if bits == 2 else "matrix"
    queries = [stage["query_prepare"][key] for stage in stages]
    grid = device.compute_with_storage_grid_size()
    twin = schedule is not None
    workers = (schedule.score if twin else min(110, grid.x * grid.y)) // len(tasks)
    fold = min(q_rows, 16) // TILE_ROWS
    if workers == 0:
        raise ValueError("a score group needs at least one available worker")
    inputs = dict(counts=pool.counts, ids=pool.ids, query=queries[0])
    pages = dict(counts=64, ids=ROWS * 4, query=2048)
    stride, run = score_pages(bits, pool.stride)
    if scores.rows is not None:
        inputs["scores"] = scores.rows
        pages["scores"] = run * 2
    elif selection is None:
        raise ValueError("scoring without selection requires an output tensor")
    prefixes = [static["postings"][job.kv]["token_rows"] for _, _, job in tasks]
    if bits < 8:
        # Same interleaved format in all slots. The actual prefix base and
        # first absolute token are per job, not per executing core group.
        inputs["upper"] = prefixes[0]
        pages["upper"] = dim
    if bits == 4:
        inputs.update(mid=static["residual2"], cache=scores.partial)
        pages.update(mid=dim, cache=min(q_rows, 16) * 128)
    if bits == 8:
        if inherited is None or inherited.partial is None or pool.positions is None:
            raise ValueError("Stage II requires U15 positions and FP32 dot products")
        inputs.update(
            bottom=static["residual4"],
            positions=pool.positions,
            cache=inherited.partial,
        )
        pages.update(
            bottom=static["residual4"].shape[-1],
            positions=ROWS * 4,
            cache=min(q_rows, 16) * 128,
        )

    jobs = [
        dict(
            kv=job.kv,
            tile=i * (q_rows // TILE_ROWS),
            lane=lane,
            q_start=(
                slot // fold * 8
                if bits == 2
                else slot // fold * 16 + 8 * int(bits == 8)
            ),
            operand=queries[wave].buffer_address(),
            second=queries[wave + int(q_rows > 16)].buffer_address(),
            prefix=prefixes[i].buffer_address(),
            offset=spec.postings[job.kv]["first_token"],
        )
        for i, (wave, slot, job) in enumerate(tasks)
        for lane in range(workers)
    ]
    active = tasks[0][2].rows * (q_rows // TILE_ROWS)
    slots = ScoreCB if selection is None else fusion.FusedCB
    preamble, body, compute = sources(
        dim=dim, bits=bits, cb=slots, q_rows=q_rows, twin=twin
    )
    # A partial face needs a temporary scatter buffer. Full faces
    # arrive one 64-byte token row at a time directly in the input CB.
    scratch = 192
    if bits == 8 or twin:
        scratch = 320 + (ROWS * q_rows * 64 if q_rows < 16 else 0)
    scalars = dict(
        pages=pool.pages,
        score_stride=stride,
        score_chunks=run // ROWS,
        workers=workers,
        context=spec.cells[0].context,
        cache=0 if inherited is None else inherited.pages,
    )
    columns = 2
    extra = []
    if selection is None:
        scalars["active"] = active
    else:
        columns = (pool.pages + workers - 1) // workers
        if twin:
            columns = schedule.columns
        peers = fusion.bind(
            tt,
            device,
            jobs,
            q_rows,
            workers,
            selection,
            active=active,
            signals=fusion.ResumeSignal if twin and bits == 8 else fusion.Signal,
        )
        preamble, body, compute = fusion.sources(
            preamble=preamble,
            body=body,
            compute=compute,
            config=selection,
            columns=columns,
            peers=peers,
            export=scores.rows is not None,
            resume=twin and bits == 4,
            attention=attention.sources()[1] if attention else "",
        )
        inputs.update(selection.tensors)
        pages.update(selection.pages)
        scalars.update(selection.scalars)
        extra = [
            (slots.JOB, tt.uint8, scratch, 1),
            (slots.ACK, tt.uint8, scratch, 1),
        ]
        scratch = selection.scratch
    io, pair = flow(
        tt,
        device,
        body,
        inputs,
        pages=pages,
        scalars=scalars,
        jobs=jobs,
        writer_jobs=jobs,
        scratch=scratch,
        preamble=preamble,
    )
    io.extend(queries[1:])
    if bits < 8:
        io.extend(prefixes[1:])
    reader, writer = pair.kernels
    cores = reader.core_ranges
    math = tt.KernelDescriptor(
        kernel_source=compute,
        source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=cores,
        compile_time_args=attention.compute_ct() if attention else [],
        runtime_args=tt.RuntimeArgs(),
        config=attention.compute_config(tt)
        if attention
        else tt.ComputeConfigDescriptor(
            math_fidelity=tt.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        ),
    )

    def cb(index, dtype, page, depth=1, tile=None):
        options = (
            {}
            if tile is None
            else dict(tile=tt.TileDescriptor(height=tile[0], width=tile[1]))
        )
        return tt.CBDescriptor(
            total_size=page * depth,
            core_ranges=cores,
            format_descriptors=[
                tt.CBFormatDescriptor(
                    buffer_index=int(index),
                    data_format=dtype,
                    page_size=page,
                    **options,
                )
            ],
        )

    ranking = fusion.rank_cbs(tt, cores, selection) if selection is not None else ()
    cbs = [
        *pair.cbs,
        *ranking,
        *(cb(*spec) for spec in extra),
        cb(slots.ROW_SCRATCH, tt.uint32, 8192),
        cb(slots.LIVE_CONTROL, tt.bfloat16, 16),
        cb(slots.QUERY, tt.bfloat16, 64 * q_rows, dim // 32, (q_rows, 32)),
        cb(slots.DECODED_KEYS, tt.bfloat16, 2048, dim // 32),
        cb(slots.HEAD_SCORE_ROWS, tt.bfloat16, 64 * q_rows, columns, (q_rows, 32)),
    ]
    if twin:
        # Both RISCs consume the final K512 page, but only BRISC consumed
        # the variable-length middle list. Give them a fresh common origin.
        cbs.append(cb(slots.FINAL_RUN, tt.uint32, 4096))
        cbs.append(cb(slots.LOCAL_PACKET, tt.uint32, 768))
        cbs.append(cb(slots.PACKED_PREFIX, tt.uint32, dim * 16, 4))
        cbs.append(
            cb(slots.PACKED_CANDIDATES, tt.uint32, max(dim * 16, q_rows * 128), 4)
        )
    elif bits == 2:
        cbs.append(cb(slots.PACKED_PREFIX, tt.uint32, dim * 8, 2, (32, 16)))
    else:
        # The preliminary FP32 scores and the low plane occupy consecutive
        # pages, so the page stride must accommodate either operand.
        size = max(dim * 16, q_rows * 128) if bits == 8 else dim * 16
        cbs.append(cb(slots.PACKED_CANDIDATES, tt.uint32, size, 4))
    if bits == 4:
        cbs.append(cb(slots.PARTIAL_CACHE, tt.uint32, 128 * q_rows, 2, (q_rows, 32)))
    semaphores = []
    if selection is not None:
        semaphores = [
            tt.SemaphoreDescriptor(id=int(signal), core_ranges=cores, initial_value=0)
            for signal in fusion.Signal
        ]
    return program(
        tt,
        io,
        tt.ProgramDescriptor(
            kernels=[reader, math, writer], cbs=cbs, semaphores=semaphores
        ),
    )
