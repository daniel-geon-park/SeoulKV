"""Join resident Fine lists in global CID order before the first key read."""

from seoulkv4._build.dm import dataflow_program, allocate
from seoulkv4._heads import SLOTS
from seoulkv4._kernels.codegen.shared_ingest import INGEST, COMPACT
from seoulkv4._kernels.shared.pools import ROWS, program
from seoulkv4.config import STAGE16_PER_HEAD


WORKERS_PER_KV = 24


def build(tt, device, layout, stages, spec, static, output):
    # Split by ranks of distinct CIDs, never raw CID ranges. A posting has
    # at most 64 entries, so each lane needs at most two ID pages per CID.
    workers = WORKERS_PER_KV
    capacity = max(min(c.p * layout.group, c.ncentroids) for c in spec.cells)
    pages_per_worker = 2 * ((capacity + workers - 1) // workers)
    owners = layout.n_kv_heads * workers
    parts = allocate(tt, device, owners, 16, tt.uint32)
    pieces = allocate(tt, device, owners * pages_per_worker, ROWS, tt.uint32)
    io, kernels, cbs = [], [], []
    fine = [tensor for stage in stages for tensor in stage["cluster_ids"]]
    for kv, (cell, posting) in enumerate(
        zip(spec.cells, static["postings"], strict=True)
    ):
        start = kv * layout.blocks
        slots = range(start, start + layout.blocks)
        inputs = dict(
            descriptors=posting["descriptors"],
            records=posting["pages"],
            pieces=pieces,
            parts=parts,
            counts=output.counts,
        )
        inputs.update({f"fine{i - start}": fine[i] for i in slots})
        inputs.update(
            {
                f"errors{w}": stage["query_prepare"]["status"]
                for w, stage in enumerate(stages)
            }
        )
        pages = {name: int(tensor.shape[-1]) * 4 for name, tensor in inputs.items()}
        pages["records"] = posting["pages"].shape[-1]
        handles, desc = dataflow_program(
            tt,
            device,
            INGEST,
            inputs,
            pages=pages,
            scalars=dict(
                blocks=layout.blocks,
                slots=SLOTS,
                stride=pages_per_worker,
                capacity=pages_per_worker * ROWS,
                rows=ROWS,
                workers=workers,
                page=pages["records"],
            ),
            jobs=[
                dict(
                    kv=kv,
                    lane=lane,
                    nc=cell.ncentroids,
                    lo=cell.r0,
                    hi=cell.r1,
                    fine_pages=fine[start].shape[0],
                    record_pages=posting["pages"].shape[0],
                )
                for lane in range(workers)
            ],
            scratch=65536,
            worker_offset=kv * workers,
        )
        io.extend(handles)
        kernels.extend(desc.kernels)
        cbs.extend(desc.cbs)
    gather = program(
        tt, io, tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    )
    return gather, compact(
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
):
    """Stitch adjacent intervals in source order. A single writer owns each ID page."""
    owners = layout.n_kv_heads * workers
    pack = dataflow_program(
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
        scratch=2048,
    )
    return program(tt, *pack)
