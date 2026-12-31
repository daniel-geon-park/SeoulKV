"""Join resident Fine lists in global CID order before the first key read."""

from seoulkv4._build.dm import dataflow_program
from seoulkv4._heads import SLOTS
from seoulkv4._kernels.codegen.shared_ingest import INGEST
from seoulkv4._kernels.shared.pools import ROWS, program
from seoulkv4.config import STAGE16_PER_HEAD


def build(tt, device, layout, stages, spec, static, output):
    # One owner per KV. Bound the local scratch by one Fine list, one CID
    # bitmap and one batch of metadata, independent of the number of waves.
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
            ids=output.ids,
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
                stride=output.pages,
                capacity=output.capacity,
                rows=ROWS,
                minimum=STAGE16_PER_HEAD,
                page=pages["records"],
            ),
            jobs=[
                dict(
                    kv=kv,
                    nc=cell.ncentroids,
                    lo=cell.r0,
                    hi=cell.r1,
                    fine_pages=fine[start].shape[0],
                    record_pages=posting["pages"].shape[0],
                )
            ],
            scratch=65536,
            worker_offset=kv,
        )
        io.extend(handles)
        kernels.extend(desc.kernels)
        cbs.extend(desc.cbs)
    return program(
        tt, io, tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    )
