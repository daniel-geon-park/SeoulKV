"""Score all pages for each tile using a bounded number of matrix workers."""

from dataclasses import dataclass
from enum import IntEnum, unique
from typing import Any

from seoulkv4._build.dm import allocate, dataflow_program
from seoulkv4._heads import TILE_ROWS
from seoulkv4._kernels.codegen.shared_score import sources
from seoulkv4._kernels.shared.pools import ROWS, program


@unique
class ScoreCB(IntEnum):
    # Slots 0 and 1 belong to the data movement scratch rings.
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


def buffers(tt, device, layout, pool, bits):
    if bits not in (2, 4, 8):
        raise ValueError("expected a two, four or eight bit key")
    tiles = len(layout.tiles)
    rows = allocate(tt, device, tiles * TILE_ROWS * pool.pages, ROWS, tt.bfloat16)
    partial = (
        allocate(tt, device, tiles * pool.pages, ROWS * TILE_ROWS, tt.uint32)
        if bits == 4
        else None
    )
    return Scores(bits, pool.pages, rows, partial)


def programs(tt, device, spec, static, stages, pool, scores, *, inherited=None):
    # Low-nibble scoring also reloads four FP32 partials per position.
    # The prefix and middle planes can score complete adjacent Q tiles.
    bundles = (stages,) if scores.bits < 8 else ((stage,) for stage in stages)
    return tuple(
        _build(tt, device, spec, static, bundle, pool, scores, inherited)
        for bundle in bundles
    )


def groups(stages, bits):
    """Each matrix group belongs to one KV within a single Q producer."""
    tasks = stages[0]["tasks"]
    fold = sum(item.kv == tasks[0].kv for item in tasks) if bits < 8 else 1
    jobs = []
    for wave, stage in enumerate(stages):
        for slot in range(0, len(stage["tasks"]), fold):
            part = stage["tasks"][slot : slot + fold]
            if len(part) != fold or any(
                job.kv != part[0].kv or job.first != part[0].first + i * TILE_ROWS
                for i, job in enumerate(part)
            ):
                raise ValueError("score tiles must be adjacent within the same KV")
            jobs.append((wave, slot, part[0]))
    return fold * TILE_ROWS, jobs


def _build(tt, device, spec, static, stages, pool, scores, inherited):
    dim = spec.head_dim
    bits = scores.bits
    q_rows, tasks = groups(stages, bits)
    key = "stage15" if bits == 2 else "matrix"
    queries = [stage["query_prepare"][key] for stage in stages]
    workers = 96 // len(tasks) if bits < 8 else 16
    inputs = dict(
        counts=pool.counts, ids=pool.ids, query=queries[0], scores=scores.rows
    )
    pages = dict(counts=64, ids=ROWS * 4, query=2048, scores=ROWS * 2)
    prefixes = [static["postings"][job.kv]["token_rows"] for _, _, job in tasks]
    if bits < 8:
        # Same interleaved format in all slots. The actual prefix base and
        # first absolute token are per job, not per executing core group.
        inputs["upper"] = prefixes[0]
        pages["upper"] = dim
    if bits == 4:
        inputs.update(mid=static["residual2"], cache=scores.partial)
        pages.update(mid=dim, cache=512)
    if bits == 8:
        if inherited is None or inherited.partial is None or pool.positions is None:
            raise ValueError("Stage II requires U15 positions and FP32 dot products")
        inputs.update(
            bottom=static["residual4"],
            positions=pool.positions,
            cache=inherited.partial,
        )
        pages.update(
            bottom=static["residual4"].shape[-1], positions=ROWS * 4, cache=512
        )

    jobs = [
        dict(
            kv=job.kv,
            tile=job.first // TILE_ROWS,
            lane=lane,
            q_start=(slot * 8 if bits == 2 else slot * 16 + 8 * int(bits == 8)),
            operand=queries[wave].buffer_address(),
            prefix=prefixes[i].buffer_address(),
            offset=spec.postings[job.kv]["first_token"],
        )
        for i, (wave, slot, job) in enumerate(tasks)
        for lane in range(workers)
    ]
    preamble, body, compute = sources(dim=dim, bits=bits, cb=ScoreCB, q_rows=q_rows)
    io, pair = dataflow_program(
        tt,
        device,
        body,
        inputs,
        pages=pages,
        scalars=dict(
            pages=pool.pages,
            workers=workers,
            context=spec.cells[0].context,
            cache=0 if inherited is None else inherited.pages,
        ),
        jobs=jobs,
        writer_jobs=jobs,
        scratch=9216,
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
        compile_time_args=[],
        runtime_args=tt.RuntimeArgs(),
        config=tt.ComputeConfigDescriptor(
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

    cbs = [
        *pair.cbs,
        cb(ScoreCB.ROW_SCRATCH, tt.uint32, 8192),
        cb(ScoreCB.LIVE_CONTROL, tt.bfloat16, 16),
        cb(ScoreCB.QUERY, tt.bfloat16, 64 * q_rows, dim // 32, (q_rows, 32)),
        cb(ScoreCB.DECODED_KEYS, tt.bfloat16, 2048, dim // 32),
        cb(ScoreCB.HEAD_SCORE_ROWS, tt.bfloat16, 64 * q_rows, 2, (q_rows, 32)),
    ]
    if bits == 2:
        cbs.append(cb(ScoreCB.PACKED_PREFIX, tt.uint32, dim * 8, 2, (32, 16)))
    else:
        cbs.append(cb(ScoreCB.PACKED_CANDIDATES, tt.uint32, dim * 16, 4))
    if bits == 4:
        cbs.append(cb(ScoreCB.PARTIAL_CACHE, tt.uint32, 128 * q_rows, 2, (q_rows, 32)))
    return program(
        tt,
        io,
        tt.ProgramDescriptor(kernels=[reader, math, writer], cbs=cbs, semaphores=[]),
    )
