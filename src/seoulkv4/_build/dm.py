"""Named-ABI TT-Metal dataflow launch helpers for index construction."""

from enum import IntEnum
from math import prod
from seoulkv4._kernels.common.argument_abi import CompileABI, layout
from seoulkv4._kernels.common.core_ranges import core_ranges


class BuildCB(IntEnum):
    SCRATCH = 0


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


def launch(tt, device, body, tensors, *, pages, scalars, jobs, scratch=65536, preamble=""):
    """One independent job/core; a job is a dict of named uint32 values."""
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
        ct.cpp_defines("BUILD_CT")
        + rt.cpp_defines("BUILD_RT")
        + f"#define BUILD_SCRATCH {int(BuildCB.SCRATCH)}\n"
        + r"""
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
    if len(jobs) > len(points):
        raise ValueError("build jobs exceed usable worker grid")
    points = points[: len(jobs)]
    args = tt.RuntimeArgs()
    for (x, y), job in zip(points, jobs):
        args[x][y] = rt.pack(
            **{n: t.buffer_address() for n, t in tensors.items()}, **job
        )
    cores = core_ranges(tt, points)
    program = tt.ProgramDescriptor(
        kernels=[
            tt.KernelDescriptor(
                kernel_source=source,
                source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores,
                compile_time_args=ct.pack(tt, tensors=tensors, **scalars),
                runtime_args=args,
                config=tt.ReaderConfigDescriptor(),
            )
        ],
        cbs=[
            tt.CBDescriptor(
                total_size=scratch,
                core_ranges=cores,
                format_descriptors=[
                    tt.CBFormatDescriptor(
                        buffer_index=int(BuildCB.SCRATCH),
                        data_format=tt.uint8,
                        page_size=scratch,
                    )
                ],
            )
        ],
        semaphores=[],
    )
    io = list(tensors.values())
    # generic_op requires two handles even for a write-only fill. Alias its
    # output as the input witness instead of allocating an unused tensor.
    if len(io) == 1:
        io.append(io[0])
    tt.generic_op(io, program)
    # Initial build primitives are synchronous. Keep scratch inputs alive until
    # consumption completes before the allocator can recycle temporary buffers.
    tt.synchronize_device(device)
    return program
