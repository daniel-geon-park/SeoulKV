"""Join resident Fine lists in global CID order before the first key read."""

from seoulkv4._build.dm import dataflow_program, allocate
from seoulkv4._heads import SLOTS, TILE_ROWS
from seoulkv4._kernels.codegen.shared_ingest import (
    TILE_MASK,
    DIRECTORY,
    INGEST,
    COMPACT,
)
from seoulkv4._kernels.shared.pools import (
    POSTING_WORKERS,
    ROWS,
    posting_stride,
    program,
)
from seoulkv4.config import STAGE16_PER_HEAD


def build(
    tt,
    device,
    layout,
    stages,
    spec,
    static,
    output,
    *,
    pieces=None,
    flow=dataflow_program,
):
    # Split by ranks of distinct CIDs, never raw CID ranges. A posting has
    # at most 64 entries, so each lane needs at most two ID pages per CID.
    workers = POSTING_WORKERS // layout.n_kv_heads
    pages_per_worker = posting_stride(layout, spec)
    owners = layout.n_kv_heads * workers
    parts = allocate(tt, device, owners, 16, tt.uint32, l1=True)
    if pieces is None:
        pieces = allocate(
            tt, device, owners * pages_per_worker, ROWS, tt.uint32, l1=True
        )
    io, kernels, cbs = [], [], []
    fine = [tensor for stage in stages for tensor in stage["cluster_ids"]]
    checks = [stage["query_prepare"]["status"] for stage in stages]
    width = 16 * (1 + (max(c.ncentroids for c in spec.cells) + 511) // 512)
    masks = allocate(tt, device, len(fine) * TILE_ROWS, width, tt.uint32, l1=True)
    mask_bytes = width * 4
    # Split each packet into independent page ranges. The directory
    # combines their masks before any posting or mate is examined.
    handles, desc = flow(
        tt,
        device,
        TILE_MASK,
        dict(fine=fine[0], errors=checks[0], masks=masks),
        pages=dict(fine=64, errors=64, masks=mask_bytes),
        scalars=dict(mask_bytes=mask_bytes, slices=TILE_ROWS),
        jobs=[
            dict(
                tile=i * TILE_ROWS + lane,
                slot=i % SLOTS,
                nc=spec.cells[job.kv].ncentroids,
                fine_pages=fine[i].shape[0],
                source=fine[i].buffer_address(),
                check=checks[i // SLOTS].buffer_address(),
            )
            for i, job in enumerate(layout.tiles)
            for lane in range(TILE_ROWS)
        ],
        scratch=mask_bytes + max(t.shape[0] for t in fine) * 64,
    )
    bitmap = program(tt, [*handles, *fine[1:], *checks[1:]], desc)
    pages_per_kv = width // 16 - 1
    shards = min(96 // layout.n_kv_heads, pages_per_kv)
    directory = allocate(
        tt, device, layout.n_kv_heads * pages_per_kv, 32, tt.uint32, l1=True
    )
    jobs = [
        dict(kv=kv, nc=cell.ncentroids, lane=lane)
        for kv, cell in enumerate(spec.cells)
        for lane in range(shards)
    ]
    rounds = (pages_per_kv + shards - 1) // shards
    counts = flow(
        tt,
        device,
        DIRECTORY,
        dict(masks=masks, directory=directory),
        pages=dict(masks=mask_bytes, directory=128),
        scalars=dict(
            blocks=layout.blocks * TILE_ROWS,
            directory_pages=pages_per_kv,
            workers=shards,
        ),
        jobs=jobs,
        writer_jobs=jobs,
        scratch=64
        * (layout.blocks * TILE_ROWS + layout.blocks * TILE_ROWS // 2 + 2 * rounds),
    )
    for kv, (cell, posting) in enumerate(
        zip(spec.cells, static["postings"], strict=True)
    ):
        inputs = dict(
            descriptors=posting["descriptors"],
            records=posting["pages"],
            pieces=pieces,
            parts=parts,
            counts=output.counts,
            directory=directory,
        )
        pages = {name: int(tensor.shape[-1]) * 4 for name, tensor in inputs.items()}
        pages["records"] = posting["pages"].shape[-1]
        pages["pieces"] = ROWS * 4
        jobs = [
            dict(
                kv=kv,
                lane=lane,
                nc=cell.ncentroids,
                lo=cell.r0,
                hi=cell.r1,
                record_pages=posting["pages"].shape[0],
            )
            for lane in range(workers)
        ]
        handles, desc = flow(
            tt,
            device,
            INGEST,
            inputs,
            pages=pages,
            scalars=dict(
                directory_pages=pages_per_kv,
                stride=pages_per_worker,
                capacity=pages_per_worker * ROWS,
                rows=ROWS,
                workers=workers,
                page=pages["records"],
            ),
            jobs=jobs,
            writer_jobs=jobs,
            # Private directory, 32 descriptors and records, then a full
            # output interval. Only the writer publishes the paired result.
            scratch=128 + 16384 + 32 * (64 + 512) + pages_per_worker * 128,
            worker_offset=kv * workers,
        )
        io.extend(handles)
        kernels.extend(desc.kernels)
        cbs.extend(desc.cbs)
    gather = program(
        tt, io, tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    )
    return (
        bitmap,
        program(tt, *counts),
        gather,
        compact(
            tt,
            device,
            layout,
            output,
            pieces,
            parts,
            pages_per_worker,
            workers=workers,
            too_few=16,
            too_many=16,
            flow=flow,
        ),
    )


def compact(
    tt,
    device,
    layout,
    output,
    pieces,
    parts,
    pages_per_worker,
    *,
    workers,
    too_few,
    too_many,
    flow=dataflow_program,
):
    """Stitch adjacent intervals in source order. A single writer owns each ID page."""
    owners = layout.n_kv_heads * workers
    pack = flow(
        tt,
        device,
        COMPACT,
        dict(pieces=pieces, parts=parts, ids=output.ids, counts=output.counts),
        pages=dict(pieces=128, parts=64, ids=128, counts=64),
        scalars=dict(
            workers=workers,
            capacity=output.capacity,
            minimum=STAGE16_PER_HEAD,
            stride=output.pages,
            part_pages=pages_per_worker,
            too_few=too_few,
            too_many=too_many,
        ),
        jobs=[dict(kv=i // workers, lane=i % workers) for i in range(owners)],
        scratch=64 + 64 * workers + (2 * 16 + 1) * 128,
    )
    return program(tt, *pack)
