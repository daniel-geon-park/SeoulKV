"""Spherical k-means assignment on Blackhole. The matrix engine feeds a local FP32 selector."""

from dataclasses import dataclass
from enum import IntEnum

from seoulkv4._kernels.common.argument_abi import layout
from seoulkv4._kernels.common.cb_layout import cpp_defines
from seoulkv4._kernels.common.core_ranges import core_ranges


class CB(IntEnum):
    KEYS = 0
    CENTERS = 1
    SCORE = 2
    LABELS = 3


ARGS = layout(
    "keys", "centers", "output", "first", "last", "rows", "leaves", "track_changes"
)
HEADER = cpp_defines(CB) + ARGS.cpp_defines("LEAF")
READER = r"""
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto ka = TensorAccessorArgs<0>();
    constexpr auto ca = TensorAccessorArgs<ka.next_compile_time_args_offset()>();
    constexpr uint32_t page = 2048, depth = 8;
    const auto keys = TensorAccessor(ka, get_arg_val<uint32_t>(LEAF_KEYS), page);
    const auto centers = TensorAccessor(ca, get_arg_val<uint32_t>(LEAF_CENTERS), page);
    const uint32_t columns = (get_arg_val<uint32_t>(LEAF_LEAVES) + 31) / 32;
    for (uint32_t b = get_arg_val<uint32_t>(LEAF_FIRST); b < get_arg_val<uint32_t>(LEAF_LAST); ++b) {
        cb_reserve_back(SKV4_CB_KEYS, depth);
        for (uint32_t k = 0; k < depth; ++k)
            noc_async_read(get_noc_addr(b*depth+k, keys), get_write_ptr(SKV4_CB_KEYS)+k*page, page);
        noc_async_read_barrier();
        cb_push_back(SKV4_CB_KEYS, depth);
        for (uint32_t c = 0; c < columns; ++c) {
            cb_reserve_back(SKV4_CB_CENTERS, depth);
            for (uint32_t k = 0; k < depth; ++k)
                noc_async_read(get_noc_addr(c*depth+k, centers), get_write_ptr(SKV4_CB_CENTERS)+k*page, page);
            noc_async_read_barrier();
            cb_push_back(SKV4_CB_CENTERS, depth);
        }
    }
}
"""

COMPUTE = r"""
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    constexpr uint32_t keys = SKV4_CB_KEYS, centers = SKV4_CB_CENTERS, score = SKV4_CB_SCORE;
    compute_kernel_hw_startup<SrcOrder::Reverse>(keys, centers, score);
    matmul_init(keys, centers, 1);
    const uint32_t columns = (get_arg_val<uint32_t>(LEAF_LEAVES) + 31) / 32;
    for (uint32_t b = get_arg_val<uint32_t>(LEAF_FIRST); b < get_arg_val<uint32_t>(LEAF_LAST); ++b) {
        cb_wait_front(keys, 8);
        for (uint32_t c = 0; c < columns; ++c) {
            cb_wait_front(centers, 8);
            cb_reserve_back(score, 1);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 8; ++k) matmul_tiles(keys, centers, k, k, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, score);
            tile_regs_release();
            cb_push_back(score, 1);
            cb_pop_front(centers, 8);
        }
        cb_pop_front(keys, 8);
    }
}
"""

WRITER = r"""
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t rows = 32, page = 64;
    constexpr auto oa = TensorAccessorArgs<0>();
    const auto output = TensorAccessor(oa, get_arg_val<uint32_t>(LEAF_OUTPUT), page);
    const uint32_t n = get_arg_val<uint32_t>(LEAF_ROWS);
    const uint32_t live = get_arg_val<uint32_t>(LEAF_LEAVES);
    const uint32_t base = get_write_ptr(SKV4_CB_LABELS);
    auto labels = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    const bool track = get_arg_val<uint32_t>(LEAF_TRACK_CHANGES);
    for (uint32_t b = get_arg_val<uint32_t>(LEAF_FIRST); b < get_arg_val<uint32_t>(LEAF_LAST); ++b) {
        uint32_t best[rows] = {}, second[rows] = {};
        const uint32_t count = n - b*rows < rows ? n - b*rows : rows;
        if (track) {
            for (uint32_t r = 0; r < count; ++r)
                noc_async_read(get_noc_addr(b*rows+r, output), base+r*page, page);
            noc_async_read_barrier();
        }
        for (uint32_t r = 0; r < count; ++r) {
            const uint32_t old = track ? labels[r*16] : 0;
            for (uint32_t w = 0; w < 16; ++w) labels[r*16+w] = 0;
            labels[r*16+2] = old;
        }
        for (uint32_t first = 0; first < live; first += 32) {
            cb_wait_front(SKV4_CB_SCORE, 1);
            auto tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_SCORE));
            const uint32_t cols = live-first < 32 ? live-first : 32;
            for (uint32_t r = 0; r < count; ++r) {
                uint32_t a = best[r], s = second[r], ai = labels[r*16], si = labels[r*16+1];
                const uint32_t row = (r/16)*512 + (r%16)*16;
                for (uint32_t c = 0; c < cols; ++c) {
                    const uint32_t bits = tile[row + (c/16)*256 + c%16];
                    const uint32_t value = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
                    if (value > a) { s=a; si=ai; a=value; ai=first+c; }
                    else if (value > s) { s=value; si=first+c; }
                }
                best[r]=a; second[r]=s; labels[r*16]=ai; labels[r*16+1]=si;
            }
            cb_pop_front(SKV4_CB_SCORE, 1);
        }
        for (uint32_t r = 0; r < count; ++r)
            noc_async_write(base+r*page, get_noc_addr(b*rows+r, output), page);
        noc_async_write_barrier();
    }
}
"""


@dataclass(frozen=True)
class ScoreGroup:
    key_tiles: object
    center_tiles: object
    labels: object
    size: int
    leaves: int
    track_changes: bool = False


def score(tt, device, groups, ranges):
    grid = device.compute_with_storage_grid_size()
    args = tt.RuntimeArgs()
    points = []
    for worker, (i, first, last) in enumerate(ranges):
        x, y = worker % grid.x, worker // grid.x
        points.append((x, y))
        b = groups[i]
        args[x][y] = ARGS.pack(
            keys=b.key_tiles.buffer_address(),
            centers=b.center_tiles.buffer_address(),
            output=b.labels.buffer_address(),
            first=first,
            last=last,
            rows=b.size,
            leaves=b.leaves,
            track_changes=int(b.track_changes),
        )
    cores = core_ranges(tt, points)

    def kernel(source, config, tensors):
        compile_args = []
        for tensor in tensors:
            compile_args.extend(tt.TensorAccessorArgs(tensor).get_compile_time_args())
        return tt.KernelDescriptor(
            kernel_source=HEADER + source,
            source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores,
            compile_time_args=compile_args,
            runtime_args=args,
            config=config,
        )

    first = groups[0]
    kernels = [
        kernel(
            READER, tt.ReaderConfigDescriptor(), (first.key_tiles, first.center_tiles)
        ),
        kernel(
            COMPUTE,
            tt.ComputeConfigDescriptor(
                math_fidelity=tt.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
            ),
            (),
        ),
        kernel(WRITER, tt.WriterConfigDescriptor(), (first.labels,)),
    ]
    cbs = [
        tt.CBDescriptor(
            total_size=size * pages,
            core_ranges=cores,
            format_descriptors=[
                tt.CBFormatDescriptor(
                    buffer_index=int(cb), data_format=dtype, page_size=size
                )
            ],
        )
        for cb, dtype, size, pages in (
            (CB.KEYS, tt.bfloat16, 2048, 8),
            (CB.CENTERS, tt.bfloat16, 2048, 16),
            (CB.SCORE, tt.float32, 4096, 2),
            (CB.LABELS, tt.uint32, 2048, 1),
        )
    ]
    inputs = [first.key_tiles, first.center_tiles, first.labels]
    program = tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    tt.generic_op(inputs, program)
    tt.synchronize_device(device)
    return inputs, program
