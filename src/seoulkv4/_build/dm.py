"""Named-ABI TT-Metal dataflow launch helpers for index construction."""

from enum import IntEnum
from functools import lru_cache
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


def job_access(indirect):
    # All five processors can read worker-local L1 through tt_l1_ptr. The
    # activation program publishes a complete packet before this program.
    if indirect:
        return (
            layout("job").cpp_defines("LEAF_PACKET")
            + "#define LEAF_ARG(i) (reinterpret_cast<const volatile tt_l1_ptr uint32_t*>("
            "get_arg_val<uint32_t>(LEAF_PACKET_JOB))[i])\n"
        )
    return "#define LEAF_ARG(i) get_arg_val<uint32_t>(i)\n"


def packet_args(tt, points, address):
    args = tt.RuntimeArgs()
    for point in points:
        args.append(point, [address])
    return args


@lru_cache(maxsize=128)
def _source(body, preamble, names, page_sizes, scalars, fields):
    """Cache only the static ABI and source. Addresses and scalar values stay live."""
    rt = layout(*names, *fields)
    ct = CompileABI(layout(*scalars), names)
    declarations, handles = tensor_fragments(names, page_sizes)
    source = (
        DATAFLOW_HEADER
        + preamble
        + declarations
        + "\nvoid kernel_main() {\n"
        + handles
        + "\n"
        + body
        + "\n}\n"
    )
    defines = ct.cpp_defines("BUILD_CT") + rt.cpp_defines("BUILD_RT")
    sources = tuple(
        defines + f"#define BUILD_SCRATCH {int(cb)}\n" + source for cb in BuildCB
    )
    return rt, ct, sources


def tensor_fragments(names, page_sizes):
    """Declare accessors in the caller's scope, then bind the job's addresses."""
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
    # Reader and writer share the ordered tensor ABI. Each role uses a subset,
    # and indirect jobs can reuse only the argument descriptor with a new base.
    handles = "\n".join(
        f"[[maybe_unused]] const auto {n} = TensorAccessor({n}_args, LEAF_ARG(BUILD_RT_{n.upper()}), {size});"
        for n, size in zip(names, page_sizes, strict=True)
    )
    return "\n".join(accessors), handles


DATAFLOW_HEADER = r"""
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


@lru_cache(maxsize=256)
def worker_layout(tt, width, height, offset, count):
    """Host coordinates only. RuntimeArgs.append requires unique workers."""
    if offset < 0 or offset + count > width * height:
        raise ValueError("build jobs exceed usable worker grid")
    points = [(i % width, i // width) for i in range(offset, offset + count)]
    return tuple(tt.CoreCoord(*p) for p in points), core_ranges(tt, points)


@lru_cache(maxsize=256)
def cb_descriptors(tt, width, height, offset, count, buffers):
    # No device handles or tensor addresses. ProgramDescriptor copies these.
    _, cores = worker_layout(tt, width, height, offset, count)
    return [
        tt.CBDescriptor(
            total_size=page * depth,
            core_ranges=cores,
            format_descriptors=[
                tt.CBFormatDescriptor(
                    buffer_index=int(slot), data_format=dtype, page_size=page
                )
            ],
        )
        for slot, dtype, page, depth in buffers
    ]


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
    dst_full_sync=False,
    packet=None,
    head_dim=None,
):
    """Bind independent row ranges on one or both data-movement RISCs per core."""
    if head_dim is not None:
        from seoulkv4._spec import TilePlan

        defines = TilePlan(head_dim).defines()
        preamble = defines + preamble
        if compute is not None:
            compute = defines + compute
    if packet is None:
        fields = tuple(jobs[0])
    else:
        if list(tensors) != packet.names[: len(tensors)] or jobs is not None:
            raise ValueError("inconsistent indirect Leaf ABI")
        fields = tuple(packet.names[len(tensors) :])
        jobs = range(packet.workers)
        if packet.paired:
            writer_jobs = jobs
    access = job_access(packet is not None)
    rt, ct, sources = _source(
        body,
        preamble,
        tuple(tensors),
        tuple(pages[n] for n in tensors),
        tuple(scalars),
        fields,
    )
    grid = device.compute_with_storage_grid_size()
    layout_key = (tt, grid.x, grid.y, worker_offset, len(jobs))
    points, cores = worker_layout(*layout_key)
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
    prefix = list(addresses.values())
    compile_args = ct.pack(tt, tensors=tensors, **scalars)
    kernels, buffers = [], []
    args = None
    for work, cb, config in processors:
        if packet is not None:
            args = packet_args(tt, points, packet.address(int(cb)))
        elif work is not jobs or args is None:
            args = tt.RuntimeArgs()
            for coord, job in zip(points, work, strict=True):
                # Native append converts every word to uint32. Preserve the
                # named ABI for callers that construct fields out of order.
                words = (
                    prefix + list(job.values())
                    if tuple(job) == fields
                    else rt.pack(**addresses, **job)
                )
                args.append(coord, words)
        kernels.append(
            tt.KernelDescriptor(
                kernel_source=access + sources[cb],
                source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores,
                compile_time_args=compile_args,
                runtime_args=args,
                config=config,
            )
        )
        buffers.append((cb, tt.uint8, scratch, 1))
    if compute is not None:
        # Streaming reducers use CB tags only. Fixed-range transforms share
        # the reader's exact runtime ABI, including the live block count.
        extra = {}
        if compute_uses_jobs:
            # A pipelined reader/writer can share the same job list. Independent
            # RISC ranges cannot drive a single compute loop this way.
            if writer_jobs is not None and writer_jobs is not jobs:
                raise ValueError("compute requires a single set of row ranges")
            compute = access + rt.cpp_defines("BUILD_RT") + compute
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
                    dst_full_sync_en=dst_full_sync,
                ),
            )
        )
        buffers.extend(compute_cbs)
    cbs = cb_descriptors(*layout_key, tuple(buffers))
    program = tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    io = list(tensors.values())
    # generic_op requires two handles even for a write-only fill. Alias its
    # output as the input witness instead of allocating an unused tensor.
    if len(io) == 1:
        io.append(io[0])
    return io, program


def submit(tt, device, program, *, queue=None, defer_sync=False):
    if queue is not None:
        queue.submit(program)
        return
    tt.generic_op(*program)
    if not defer_sync:
        tt.synchronize_device(device)


def launch(
    tt,
    device,
    body,
    tensors,
    *,
    defer_sync=False,
    companion=None,
    queue=None,
    **options,
):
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
    submit(tt, device, (io, program), queue=queue, defer_sync=defer_sync)
    return program


def repeat_rounds(
    tt, device, programs, count, *, last_program=None, defer_sync=False, queue=None
):
    if count <= 0 and last_program is None:
        return
    if queue is not None:
        for _ in range(count):
            for program in programs:
                queue.submit(program)
        if last_program is not None:
            queue.submit(last_program)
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
