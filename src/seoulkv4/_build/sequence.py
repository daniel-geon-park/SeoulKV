"""One in-order queue of prepared layer programs and their address owners."""

from functools import partial

from . import dm, tiling


class LayerSequence:
    def __init__(self, tt, device):
        self.tt = tt
        self.device = device
        self.commands = []

    def add(self, fn, *args, **kwargs):
        op = partial(fn, *args, **kwargs)
        self.commands.append(op)
        return op()

    def submit(self, program):
        self.add(self.tt.generic_op, *program)

    def fence(self):
        self.add(self.tt.synchronize_device, self.device)

    def control(self, tensor, words):
        # Until a data-dependent decision has a static device implementation,
        # do not dispatch its consumers with a different input profile.
        read = partial(dm.read_control, self.tt, tensor, words)
        initial = tuple(read())

        def validate():
            if tuple(read()) != initial:
                raise ValueError("changed layer schedule or status")

        self.commands.append(validate)
        return initial

    def execute(self):
        try:
            for op in self.commands:
                op()
        finally:
            self.tt.synchronize_device(self.device)

    def head_rows(self, source, head, n):
        out = dm.allocate(self.tt, self.device, n, 256, self.tt.bfloat16)
        result = self.add(
            self.tt.slice,
            source,
            (head * n, 0),
            ((head + 1) * n, 256),
            output_tensor=out,
        )
        if result.buffer_address() != out.buffer_address():
            raise RuntimeError("slice did not write the fixed layer buffer")
        return out

    def tiles(self, rows):
        from .kmeans import jobs

        tt, device = self.tt, self.device
        n = int(rows.shape[-2])
        blocks = (n + 31) // 32
        output = tt.allocate_tensor_on_device(
            tt.Shape((blocks * 32, 256)),
            tt.bfloat16,
            tt.TILE_LAYOUT,
            device,
            tt.DRAM_MEMORY_CONFIG,
        )
        args = dict(
            src=rows.buffer_address(), dst=output.buffer_address(), rows_count=n
        )
        self.submit(
            dm.dataflow_program(
                tt,
                device,
                tiling.TILE_OPERANDS,
                dict(rows=rows, tiles=output),
                pages=dict(rows=512, tiles=2048),
                scalars={},
                jobs=jobs(device, blocks, workers=110, extra=lambda _: args),
                scratch=64,
                compute=tiling.COMPUTE,
                compute_cbs=tiling.buffers(tt),
                compute_uses_jobs=True,
            )
        )
        return output
