"""One in-order queue of prepared layer programs and their address owners."""

from functools import partial

from . import dm, postings, tiling


class CapacityMiss(Exception):
    """The fixed workspace cannot represent this input."""


class LayerSequence:
    def __init__(self, tt, device):
        self.tt = tt
        self.device = device
        self.commands = []
        self.packets = []
        self.manifests = []
        self.address_owners = []
        self._coarse_buffers = {}
        self.trace = None

    def postings(self, status, nc, total, dim=256, *, r0):
        self.status("postings", status)
        live = {}
        self.manifests.append((nc, total, live, dim, r0))
        return live

    def status(self, kind, tensor):
        self.packets.append((kind, tensor))

    def finalize(self):
        # Device packets use one aligned page each, with a 128 B header
        # for bucket placement. Gather once after every producer has run.
        readers, pages, reads = {}, {}, []
        offset = 0
        for i, (_, tensor) in enumerate(self.packets):
            name = f"packet{i}"
            readers[name] = tensor
            size = pages[name] = 4 * int(tensor.shape[-1])
            reads.append(
                f"noc_async_read({name}.get_noc_addr(0), base + {offset}, {size});"
            )
            offset += size
        self.words = offset // 4
        self.report = dm.allocate(self.tt, self.device, 1, self.words, self.tt.uint32)
        source = "\n".join(
            [
                "const uint32_t base = get_write_ptr(BUILD_SCRATCH);",
                *reads,
                "noc_async_read_barrier();",
                f"noc_async_write(base, report.get_noc_addr(0), {offset});",
                "noc_async_write_barrier();",
            ]
        )
        dm.launch(
            self.tt,
            self.device,
            source,
            dict(readers, report=self.report),
            pages=dict(pages, report=offset),
            scalars={},
            jobs=[dict(worker=0)],
            scratch=offset,
            queue=self,
        )
        # A warm-up may itself exceed capacity. Keep the complete command
        # list so future layers can still reuse it. Never publish this result.
        self.initial_miss = None
        try:
            self.validate()
        except CapacityMiss as exc:
            self.initial_miss = str(exc)

    def validate(self):
        values = dm.read_control(self.tt, self.report, self.words)
        offset = 0
        manifests = iter(self.manifests)
        for kind, tensor in self.packets:
            if kind == "placement":
                if values[offset] or values[offset + 4] != 128:
                    raise ValueError("invalid Leaf partition")
                if values[offset + 3] != 1:
                    raise CapacityMiss("unbounded Leaf placement")
            elif kind == "postings":
                nc, total, live, dim, r0 = next(manifests)
                stats = postings.manifest(nc, values[offset : offset + 16], dim, r0=r0)
                if stats["memberships"] != total or not stats["pages"]:
                    raise ValueError("invalid posting dimensions")
                if (
                    stats["page_bytes"] != postings.PAGE_BYTES
                    or stats["pages"] > postings.PAGE_LIMIT
                ):
                    raise CapacityMiss("oversized posting blocks")
                live.update(stats)
            elif values[offset]:
                raise ValueError(f"nonfinite {kind}")
            offset += int(tensor.shape[-1])

    def add(self, fn, *args, **kwargs):
        op = partial(fn, *args, **kwargs)
        self.commands.append(op)
        return op()

    def retain(self, *tensors):
        """Hold allocations referenced only by address in runtime packets."""
        self.address_owners.extend(tensors)

    def coarse_buffers(self, rows, dim):
        # A whole Coarse fit finishes before the next head starts. Each
        # partial program overwrites every live row, even for empty lists.
        key = rows, dim
        if key not in self._coarse_buffers:
            tt = self.tt
            self._coarse_buffers[key] = (
                dm.allocate(tt, self.device, rows, dim, tt.float32, l1=True),
                dm.allocate(tt, self.device, rows, 16, tt.uint32, l1=True),
            )
        return self._coarse_buffers[key]

    def submit(self, program):
        self.add(self.tt.generic_op, *program)

    def record(self):
        """Capture every producer and the status gather. Readback stays outside."""
        tt, device = self.tt, self.device
        if self.trace is not None:
            raise RuntimeError("layer trace already recorded")
        tt.synchronize_device(device)
        trace = tt.begin_trace_capture(device, cq_id=0)
        try:
            try:
                for op in self.commands:
                    op()
            finally:
                tt.end_trace_capture(device, trace, cq_id=0)
        except BaseException:
            tt.release_trace(device, trace)
            raise
        self.trace = trace

    def execute(self):
        try:
            if self.trace is None:
                for op in self.commands:
                    op()
            else:
                self.tt.execute_trace(self.device, self.trace, cq_id=0, blocking=False)
        finally:
            self.tt.synchronize_device(self.device)
        self.validate()

    def close(self):
        self.tt.synchronize_device(self.device)
        if self.trace is not None:
            self.tt.release_trace(self.device, self.trace)
            self.trace = None
        self.commands.clear()
        self.packets.clear()
        self.manifests.clear()
        self.address_owners.clear()
        self._coarse_buffers.clear()
        self.report = None

    def tiles(self, rows, *, l1=False):
        from .kmeans import jobs

        tt, device = self.tt, self.device
        n, dim = tuple(rows.shape)[-2:]
        blocks = (n + 31) // 32
        output = tt.allocate_tensor_on_device(
            tt.Shape((blocks * 32, dim)),
            tt.bfloat16,
            tt.TILE_LAYOUT,
            device,
            tt.L1_MEMORY_CONFIG if l1 else tt.DRAM_MEMORY_CONFIG,
        )
        args = dict(
            src=rows.buffer_address(), dst=output.buffer_address(), rows_count=n
        )
        work = jobs(device, blocks, workers=110, extra=lambda _: args)
        self.submit(
            dm.dataflow_program(
                tt,
                device,
                tiling.TILE_OPERANDS,
                dict(rows=rows, tiles=output),
                head_dim=dim,
                pages=dict(rows=2 * dim, tiles=2048),
                scalars={},
                jobs=work,
                writer_jobs=work,
                scratch=64,
                compute=tiling.COMPUTE,
                compute_cbs=tiling.buffers(tt, dim),
                compute_uses_jobs=True,
            )
        )
        return output
