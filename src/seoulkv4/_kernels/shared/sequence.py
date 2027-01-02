"""Plan a single physical launch over globally ordered KV-wide lists."""

from dataclasses import dataclass
from enum import IntEnum

from seoulkv4._heads import TILE_ROWS
from seoulkv4._build import dm
from seoulkv4._kernels.codegen import wave
from seoulkv4._kernels.common.argument_abi import CompileABI, Layout, layout
from seoulkv4._kernels.shared import fusion, pools, rank


@dataclass(frozen=True)
class Refinement:
    score: int
    attention: int
    columns: int

    @classmethod
    def plan(cls, device, layout, pool, rows):
        grid = device.compute_with_storage_grid_size()
        capacity = min(110, grid.x * grid.y)
        groups = len(layout.tiles) * TILE_ROWS // rows
        lanes = capacity // groups
        return cls(lanes * groups, layout.n_heads, (pool.pages + lanes - 1) // lanes)


class Fence(IntEnum):
    LOCAL_JOIN = 8
    TREE_JOIN = 9
    LOCAL_GO = 10


@dataclass
class Step:
    body: str
    preamble: str
    pages: tuple
    ct: CompileABI
    words: list
    rt: Layout
    riscs: int
    rows: list


class Flow:
    """Group adjacent shards of the same phase. No kernel text is inspected."""

    def __init__(self):
        self.steps = []
        self.scratch = 0

    def __call__(
        self,
        tt,
        device,
        body,
        tensors,
        *,
        pages,
        scalars,
        jobs,
        scratch,
        preamble="",
        writer_jobs=None,
        worker_offset=0,
    ):
        if writer_jobs is not None and writer_jobs is not jobs:
            raise ValueError("the paired RISCs must share a job")
        names = tuple(tensors)
        ct = CompileABI(layout(*scalars), names)
        step = Step(
            body,
            preamble,
            tuple(pages[n] for n in names),
            ct,
            ct.pack(tt, tensors=tensors, **scalars),
            layout(*names, *jobs[0]),
            1 + int(writer_jobs is not None),
            [],
        )
        if worker_offset:
            previous = self.steps[-1]
            step.rows = previous.rows
            if previous != step or worker_offset != len(step.rows):
                raise ValueError(
                    "noncontiguous shards or incompatible launch signatures"
                )
        else:
            self.steps.append(step)
        self.scratch = max(self.scratch, scratch)
        addresses = {n: t.buffer_address() for n, t in tensors.items()}
        step.rows.extend(step.rt.pack(**addresses, **job) for job in jobs)
        return dm.dataflow_program(
            tt,
            device,
            body,
            tensors,
            pages=pages,
            scalars=scalars,
            jobs=jobs,
            scratch=scratch,
            preamble=preamble,
            writer_jobs=writer_jobs,
            worker_offset=worker_offset,
        )

    def launch(self, tt, device, ops, score, *, tail=None):
        """Keep the matrix/RANK worker set and reuse each RISC's scratch page."""
        grid = device.compute_with_storage_grid_size()
        count = max(len(s.rows) for s in self.steps)
        key = (tt, grid.x, grid.y, 0, count)
        points, cores = dm.worker_layout(*key)
        coords = [device.worker_core_from_logical_core(p) for p in points]
        fence = wave.fence_source(
            signals=Fence,
            coords=[(c.x, c.y) for c in coords],
            group=grid.x,
        )
        roots = tail.roots(self.steps[-1]) if tail else {}
        ct = [v for step in self.steps for v in step.words]
        code = ("", "")
        if tail:
            rt = 1 + sum(step.rt.words for step in self.steps)
            reader, _, writer = tail.plan.sources(ct_base=len(ct), rt_base=rt + 1)
            code = (fusion.END_SCORE + reader, fusion.END_SCORE + writer)
        movers = []
        for cb, config in zip(
            dm.BuildCB,
            (tt.ReaderConfigDescriptor(), tt.WriterConfigDescriptor()),
            strict=True,
        ):
            args = tt.RuntimeArgs()
            for i, point in enumerate(points):
                row = [i]
                for step in self.steps:
                    row.extend(
                        step.rows[i] if i < len(step.rows) else [0] * step.rt.words
                    )
                if tail:
                    row.append(int(i in roots))
                    if i in roots:
                        row.extend(roots[i][cb])
                if len(row) > 341:
                    raise ValueError("wave arguments exceed the runtime slot")
                args.append(point, row)
            movers.append(
                tt.KernelDescriptor(
                    kernel_source=wave.sequence(
                        steps=self.steps, scratch=cb, fence=fence, attention=code[cb]
                    ),
                    source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct + (tail.ct[cb] if tail else []),
                    runtime_args=args,
                    config=config,
                )
            )
        desc = score["descriptor"]
        scoring = list(desc.cbs)[2:]
        if tail:
            buffers = tail.plan.reuse(tt, cores, self.scratch, scoring)
        else:
            scratch = dm.cb_descriptors(
                *key,
                tuple((cb, tt.uint8, self.scratch, 1) for cb in dm.BuildCB),
            )
            buffers = [*scratch, *scoring]
        extra = (*fusion.ResumeSignal, *rank.WaveFilter) if tail else ()
        semaphores = [
            tt.SemaphoreDescriptor(id=int(v), core_ranges=cores, initial_value=0)
            for v in (*fusion.Signal, *Fence, *extra)
        ]
        return pools.program(
            tt,
            [t for op in ops for t in op["io"]] + (tail.io if tail else []),
            tt.ProgramDescriptor(
                kernels=[movers[0], desc.kernels[1], movers[1]],
                cbs=buffers,
                semaphores=semaphores,
            ),
        )
