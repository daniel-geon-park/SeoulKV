"""Named-ABI TT-Metal dataflow launch helpers for index construction."""

from enum import IntEnum
from math import prod

from seoulkv4._kernels.common.argument_abi import CompileABI, layout
from seoulkv4._kernels.common.core_ranges import core_ranges


class BuildCB(IntEnum):
    SCRATCH = 0
    WRITER_SCRATCH = 1


def allocate(tt, device, rows, cols, dtype, *, l1=False):
    return tt.allocate_tensor_on_device(
        tt.Shape((rows, cols)),
        dtype,
        tt.ROW_MAJOR_LAYOUT,
        device,
        tt.L1_MEMORY_CONFIG if l1 else tt.DRAM_MEMORY_CONFIG,
    )


def read_control(tt, tensor, words):
    """Blocking transfer of a known-size device-produced UInt32 packet."""
    if tensor.dtype != tt.uint32 or prod(tensor.shape) != words:
        raise ValueError("unexpected build control packet")
    return memoryview(tensor.cpu().to_numpy()).cast("B").cast("I")


def dataflow_program(
    tt,
    device,
    body,
    tensors,
    *,
    pages,
    scalars,
    jobs,
    scratch=65536,
    preamble="",
    writer_jobs=None,
    worker_offset=0,
    writer_only=False,
    compute=None,
    compute_cbs=(),
    compute_uses_jobs=False,
):
    """Bind independent row ranges on one or both data-movement RISCs per core."""
    names = tuple(tensors)
    rt = layout(*names, *jobs[0])
    ct = CompileABI(layout(*scalars), names)
    accessors = []
    previous = None
    for name in names:
        start = (
            "BUILD_CT_ACCESSORS"
            if previous is None
            else previous + ".next_compile_time_args_offset()"
        )
        accessors.append(f"constexpr auto {name}_args = TensorAccessorArgs<{start}>();")
        previous = name + "_args"
    handles = "\n".join(
        f"const auto {n} = TensorAccessor({n}_args, get_arg_val<uint32_t>(BUILD_RT_{n.upper()}), {pages[n]});"
        for n in names
    )
    source = (
        r"""
#include "api/dataflow/dataflow_api.h"
union FloatWord { uint32_t u; float f; };
inline float from_bf16(uint16_t x) { FloatWord v; v.u=uint32_t(x)<<16; return v.f; }
inline uint16_t to_bf16(float x) {
    FloatWord v; v.f=x;
    if ((v.u & 0x7f800000u)==0x7f800000u) return uint16_t(v.u>>16);
    return uint16_t((v.u+0x7fffu+((v.u>>16)&1u))>>16);
}
inline uint8_t fp8(uint16_t x) {
    const uint32_t a=x&0x7fffu, sign=(x>>8)&0x80;
    if(a < (121u<<7)) return sign;
    if(a >= 0x43e0u) return sign|0x7e;
    uint32_t mant=a&127u, q=(((a>>7)-120)<<3)+(mant>>4);
    const uint32_t low=mant&15u;
    if(low>8 || (low==8 && (q&1u))) ++q;
    return sign | (q>126?126:q);
}
inline float invnorm(float sum, float epsilon=1e-9f) {
    if(sum<epsilon*epsilon) return 1.f/epsilon;
    FloatWord v; v.f=sum;
    if(v.u>=0x7f800000u) return 0.f;
    v.u=0x5f3759dfu-(v.u>>1);
    float y=v.f;
    for(uint32_t i=0;i<4;++i) y=y*(1.5f-0.5f*sum*y*y);
    return y;
}
"""
        + preamble
        + "\n".join(accessors)
        + "\nvoid kernel_main() {\n"
        + handles
        + "\n"
        + body
        + "\n}\n"
    )
    grid = device.compute_with_storage_grid_size()
    points = [(x, y) for y in range(grid.y) for x in range(grid.x)]
    if worker_offset < 0 or worker_offset + len(jobs) > len(points):
        raise ValueError("build jobs exceed usable worker grid")
    points = points[worker_offset : worker_offset + len(jobs)]
    cores = core_ranges(tt, points)
    processors = [(jobs, BuildCB.SCRATCH, tt.ReaderConfigDescriptor())]
    if writer_only:
        if writer_jobs is not None:
            raise ValueError(
                "writer_only and paired writer_jobs are mutually exclusive"
            )
        processors = [(jobs, BuildCB.WRITER_SCRATCH, tt.WriterConfigDescriptor())]
    elif writer_jobs is not None:
        if len(writer_jobs) != len(jobs):
            raise ValueError("paired jobs must cover the same workers")
        processors.append(
            (writer_jobs, BuildCB.WRITER_SCRATCH, tt.WriterConfigDescriptor())
        )
    addresses = {name: tensor.buffer_address() for name, tensor in tensors.items()}
    compile_args = ct.pack(tt, tensors=tensors, **scalars)
    kernels, cbs = [], []
    for work, cb, config in processors:
        args = tt.RuntimeArgs()
        for (x, y), job in zip(points, work):
            args[x][y] = rt.pack(**addresses, **job)
        kernels.append(
            tt.KernelDescriptor(
                kernel_source=(
                    ct.cpp_defines("BUILD_CT")
                    + rt.cpp_defines("BUILD_RT")
                    + f"#define BUILD_SCRATCH {int(cb)}\n"
                    + source
                ),
                source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores,
                compile_time_args=compile_args,
                runtime_args=args,
                config=config,
            )
        )
        cbs.append(
            tt.CBDescriptor(
                total_size=scratch,
                core_ranges=cores,
                format_descriptors=[
                    tt.CBFormatDescriptor(
                        buffer_index=int(cb), data_format=tt.uint8, page_size=scratch
                    )
                ],
            )
        )
    if compute is not None:
        # Streaming reducers use CB tags only. Fixed-range transforms share
        # the reader's exact runtime ABI, including the live block count.
        extra = {}
        if compute_uses_jobs:
            # A pipelined reader/writer can share the same job list. Independent
            # RISC ranges cannot drive a single compute loop this way.
            if writer_jobs is not None and writer_jobs is not jobs:
                raise ValueError("compute requires a single set of row ranges")
            compute = rt.cpp_defines("BUILD_RT") + compute
            extra["runtime_args"] = args
        kernels.append(
            tt.KernelDescriptor(
                kernel_source=compute,
                **extra,
                source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores,
                config=tt.ComputeConfigDescriptor(
                    math_fidelity=tt.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                ),
            )
        )
        for slot, dtype, page, depth in compute_cbs:
            cbs.append(
                tt.CBDescriptor(
                    total_size=page * depth,
                    core_ranges=cores,
                    format_descriptors=[
                        tt.CBFormatDescriptor(
                            buffer_index=int(slot), data_format=dtype, page_size=page
                        )
                    ],
                )
            )
    program = tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    io = list(tensors.values())
    # generic_op requires two handles even for a write-only fill. Alias its
    # output as the input witness instead of allocating an unused tensor.
    if len(io) == 1:
        io.append(io[0])
    return io, program


def launch(tt, device, body, tensors, *, defer_sync=False, companion=None, **options):
    io, program = dataflow_program(tt, device, body, tensors, **options)
    if companion is not None:
        # The caller assigns disjoint workers or separate RISCs. Both kernels use
        # independent scratch buffers and require no inter-core handshake.
        other_io, other = companion
        io.extend(other_io)
        program = tt.ProgramDescriptor(
            kernels=[*program.kernels, *other.kernels],
            cbs=[*program.cbs, *other.cbs],
            semaphores=[],
        )
    tt.generic_op(io, program)
    # A deferred caller owns every operand until its enclosing queue fence.
    if not defer_sync:
        tt.synchronize_device(device)
    return program


def repeat_rounds(tt, device, programs, count, *, last_program=None, defer_sync=False):
    if count <= 0 and last_program is None:
        return
    # One in-order command queue enforces Lloyd's score -> update dependency.
    # The caller retains the workspace and any bucket buffers referenced by address.
    try:
        for _ in range(count):
            for inputs, program in programs:
                tt.generic_op(inputs, program)
        if last_program is not None:
            tt.generic_op(*last_program)
    finally:
        if not defer_sync:
            tt.synchronize_device(device)
