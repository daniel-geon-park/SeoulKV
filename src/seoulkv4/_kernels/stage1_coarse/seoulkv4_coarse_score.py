"""Build Stage-I Coarse kernels for Blackhole.

The selector keeps intervals and the dense mask directory in L1. Only
score-only runs export intervals to DRAM for independent verification.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from seoulkv4._kernels.common.core_ranges import core_ranges as _ranges
from seoulkv4._kernels.common.query_metadata import (
    SUM_WORD_OFFSET,
    query_sum,
    scaled_norm,
)
from seoulkv4._kernels.stage1_coarse.abi import OPERAND_BATCH
from seoulkv4._kernels.stage1_coarse.abi import CoarseCB as CB
from seoulkv4._kernels.stage1_coarse.configuration import (
    consolidate,
    format_descriptors,
)
from seoulkv4._kernels.stage15.stage15_sfpu_native import coordinate_order


def _upload(tt, device, value, dtype, *, dram=False, tiled=False):
    return tt.from_torch(
        value,
        dtype=dtype,
        device=device,
        layout=tt.TILE_LAYOUT if tiled else tt.ROW_MAJOR_LAYOUT,
        memory_config=tt.DRAM_MEMORY_CONFIG if dram else tt.L1_MEMORY_CONFIG,
    )


def _launch_key(source, ct, config_type, config_options):
    """All compile/config behavior, excluding core-specific runtime addresses."""
    return (source, tuple(ct), config_type, tuple(sorted(config_options.items())))


def _merge_launch_groups(tt, cell_groups):
    """Share one kernel handle across cells with identical compilation inputs."""
    merged = {}
    for groups in cell_groups:
        for group in groups:
            target = merged.setdefault(
                group["key"],
                dict(
                    source=group["source"],
                    ct=group["ct"],
                    config=group["config"],
                    points=[],
                    rt=tt.RuntimeArgs(),
                ),
            )
            for x, y in group["points"]:
                if (x, y) in target["points"]:
                    raise ValueError("duplicate core in a Coarse kernel launch")
                target["points"].append((x, y))
                target["rt"][x][y] = group["rt"][x][y]
    return list(merged.values())


def _descriptors(tt, groups):
    return [
        tt.KernelDescriptor(
            kernel_source=group["source"],
            source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=_ranges(tt, group["points"]),
            compile_time_args=group["ct"],
            runtime_args=group["rt"],
            config=group["config"],
        )
        for group in groups
    ]


def _shape(cell):
    live = int(cell["ncentroids"] if "ncentroids" in cell else cell["upper"].shape[0])
    return live, (live + 63) // 64 * 2


def selector_groups(cells, groups):
    """Keep whole four-worker cohorts with at least one chunk per worker."""
    return [
        group[: _shape(cell)[1] // 4 * 4]
        for cell, group in zip(cells, groups, strict=True)
    ]


class _SelectorCapacity(NamedTuple):
    chunks: int
    workers: int


def _selector_capacity(cells, groups):
    """Use one CB layout for the overlapping selector, with per-cell work."""
    if not groups or not all(groups):
        return None  # build_cell rejects empty worker groups
    # Contiguous even sharding gives the largest worker the rounded-up share.
    chunks = max(
        (_shape(cell)[1] + len(group) - 1) // len(group)
        for cell, group in zip(cells, groups, strict=True)
    )
    return _SelectorCapacity(chunks, max(map(len, groups)))


# Each packed pair contains alternate nibbles of two native BFP4 tiles.
# Expand it once per immutable codebook and retain the packed source for Fine.
EXPAND = r"""
    constexpr uint32_t D=get_compile_time_arg_val(BUILD_CT_DIM);
    constexpr uint32_t BYTES=D/32*576, chunk=D*8;
    const uint32_t first=get_arg_val<uint32_t>(BUILD_RT_FIRST);
    const uint32_t end=get_arg_val<uint32_t>(BUILD_RT_STOP);
    const uint32_t buf=get_write_ptr(BUILD_SCRATCH), dst=buf+chunk;
    using Words=volatile tt_l1_ptr uint32_t*;
    for(uint32_t page=0;page<D/32;++page) {
        auto head=reinterpret_cast<Words>(dst+page*576);
        for(uint32_t i=0;i<16;++i) head[i]=0x80808080u;
    }
    for(uint32_t p=first;p<end;++p) {
        noc_async_read(packed.get_noc_addr(p>>1)+(p&1)*chunk,buf,chunk);
        noc_async_read_barrier();
        for(uint32_t pair=0;pair<D/64;++pair) {
            auto data=reinterpret_cast<Words>(buf+pair*512);
            auto lo=reinterpret_cast<Words>(dst+pair*1152+64);
            auto hi=lo+144;
            #pragma GCC unroll 8
            for(uint32_t i=0;i<128;++i) {
                const uint32_t x=data[i];
                lo[i]=(x<<1)&0x66666666u;
                hi[i]=(x>>1)&0x66666666u;
            }
        }
        noc_async_write(dst,expanded.get_noc_addr(p),BYTES);
        noc_async_write_barrier();
    }
"""


def prepare_operands(tt, device, buffers, dim):
    """Create per-engine BFP4 operands before the first Coarse invocation."""
    from seoulkv4._build.dm import allocate, dataflow_program

    # Do not undo the memory policy of a DRAM-parked layer cache.
    if any(
        tt.get_memory_config(cell["upper"]).buffer_type != tt.BufferType.L1
        for cell in buffers["coarse"]
    ):
        return buffers
    grid = device.compute_with_storage_grid_size()
    native = dim // 32 * 576
    cells = []
    for cell in buffers["coarse"]:
        packed = cell["upper"]
        pages = packed.shape[0] * 2
        workers = min(110, grid.x * grid.y, pages)
        expanded = allocate(tt, device, pages, native, tt.uint8, l1=True)
        op = dataflow_program(
            tt,
            device,
            EXPAND,
            dict(packed=packed, expanded=expanded),
            pages=dict(packed=16 * dim, expanded=native),
            scalars=dict(dim=dim),
            jobs=[
                dict(first=i * pages // workers, stop=(i + 1) * pages // workers)
                for i in range(workers)
            ],
            scratch=dim * 8 + native,
        )
        tt.generic_op(*op)
        cells.append(dict(cell, expanded=expanded))
    return dict(buffers, coarse=cells)


def build_cell(
    tt,
    device,
    cell,
    points,
    *,
    select=False,
    debug_heads=False,
    external_query=None,
    external_norm=None,
    wait_query=False,
    static_buffers=None,
    capacity=None,
):
    """Build one dense cell scorer over a fixed, disjoint worker group."""
    if debug_heads and not select:
        raise ValueError("debug head export requires the Coarse selector")
    ncentroids, chunks = _shape(cell)
    padded = chunks * 32
    if not points or len(points) != len(set(points)) or len(points) > chunks:
        raise ValueError("coarse scoring needs distinct workers, at most one per chunk")

    if static_buffers is None:
        from seoulkv4._payload import coarse_arrays

        static_buffers = {
            name: _upload(tt, device, value, tt.uint8)
            for name, value in coarse_arrays(cell).items()
        }
    upper, scales, residual = (
        static_buffers[name] for name in ("upper", "scales", "residual")
    )
    from seoulkv4._spec import TilePlan

    plan = TilePlan(cell.get("head_dim", 256))
    qnorm = external_norm
    if qnorm is None:
        value = torch.zeros(16, dtype=torch.float32)
        value[:4] = scaled_norm(cell["q"], cell["lam"])
        value[SUM_WORD_OFFSET : SUM_WORD_OFFSET + 4] = query_sum(cell["q"].bfloat16())
        qnorm = _upload(
            tt, device, value.contiguous().view(torch.uint8).reshape(1, 64), tt.uint8
        )
    query = external_query
    if wait_query and (query is None or tuple(query.shape) != (plan.tiles, 128)):
        raise ValueError("live Coarse requires one packed 4x32 Q row per tile")
    if query is None:
        from seoulkv4._kernels.stage1_coarse.coarse_native_codec import stripe_order

        value = torch.zeros((1, 1, 32, plan.dim), dtype=torch.bfloat16)
        order = stripe_order(plan.dim)[coordinate_order()][: plan.dim]
        value[0, 0, :4] = cell["q"].bfloat16()[:, order]
        query = _upload(tt, device, value, tt.bfloat16, tiled=True)

    # The interval tensor belongs only to the isolated scoring checkpoint.
    # Production selection packs into retained L1 rows and must not
    # allocate or retain an unused GDDR score tensor.
    output = None
    if not select:
        output = tt.allocate_tensor_on_device(
            tt.Shape((chunks, 2, 32, 32)),
            tt.bfloat16,
            tt.TILE_LAYOUT,
            device,
            tt.DRAM_MEMORY_CONFIG,
        )

    shards = []
    for worker, point in enumerate(points):
        first = chunks * worker // len(points)
        end = chunks * (worker + 1) // len(points)
        shards.append((point, first, end - first))
    max_chunks = max(span for _, _, span in shards)
    if capacity is not None:
        assert select and max_chunks <= capacity.chunks
        max_chunks = capacity.chunks
    cores = _ranges(tt, points)
    cb_specs = [
        (CB.QUERY, tt.bfloat16, 256, plan.tiles),
        (CB.DECODED_KEYS, tt.bfloat4_b, 576, plan.tiles * OPERAND_BATCH),
        (CB.PACKED_UPPER, tt.uint32, 2048, 4),
        (CB.METADATA, tt.uint8, (max_chunks + 1) * 64, 1),
        (CB.NORMS, tt.bfloat16, 2048, (max_chunks + 23) // 24),
    ]
    if not select:
        cb_specs.extend(
            [
                (CB.LOWER_SCORE_TILES, tt.bfloat16, 2048, 2),
                (CB.UPPER_SCORE_TILES, tt.bfloat16, 2048, 2),
            ]
        )
    cbs = [
        tt.CBDescriptor(
            total_size=page * count,
            core_ranges=cores,
            format_descriptors=format_descriptors(tt, index, dtype, page),
        )
        for index, dtype, page, count in cb_specs
    ]

    groups = {}

    def add_kernel(source, ct, config_type, config_options, point, runtime):
        key = _launch_key(source, ct, config_type, config_options)
        group = groups.setdefault(
            key,
            dict(
                key=key,
                source=source,
                ct=ct,
                config=config_type(**config_options),
                points=[],
                rt=tt.RuntimeArgs(),
            ),
        )
        group["points"].append(point)
        group["rt"][point[0]][point[1]] = runtime

    selection = None
    semaphores = []
    if select:
        from seoulkv4._kernels.stage1_coarse import seoulkv4_coarse_select

        selection = seoulkv4_coarse_select.prepare(
            tt,
            device,
            cell,
            padded,
            points,
            shards,
            debug_heads=debug_heads,
            capacity=capacity,
        )
        cbs.extend(selection["cbs"])
        cb_specs.extend(selection["cb_specs"])
        semaphores = selection["semaphores"]
    from seoulkv4._kernels.stage1_coarse.seoulkv4_coarse_profile import (
        sources as coarse_sources,
    )

    reader_text, compute, writer_text = coarse_sources(
        cached="expanded" in static_buffers,
        select=select,
        debug_heads=debug_heads,
        wait_query=wait_query,
        live_mask=cell.get("live_mask", 15),
        head_dim=cell.get("head_dim", 256),
    )
    from seoulkv4._kernels.stage1_coarse.abi import coarse_abi

    reader_rt, reader_ct = coarse_abi("reader", select=select)
    compute_rt, compute_ct = coarse_abi("compute", select=select)
    writer_rt, writer_ct = coarse_abi(
        "writer", select=select, debug_heads=debug_heads, workers=len(points)
    )
    reader_tensors = dict(
        upper=static_buffers.get("expanded", upper),
        scales=scales,
        residual=residual,
        qnorm=qnorm,
        query=query,
    )
    writer_tensors = dict(output=selection["output"] if select else output)
    if debug_heads:
        writer_tensors["heads"] = selection["heads"]
    for index, (point, first, local_chunks) in enumerate(shards):
        select_args = selection["args"](index) if selection is not None else None
        writer_fields = dict(
            output=writer_tensors["output"].buffer_address(), first_chunk=first
        )
        if select:
            writer_fields.update(select_args["writer"])
            writer_fields.update(
                n=local_chunks * 32, total=padded, live=ncentroids, p=int(cell["p"])
            )
            if debug_heads:
                writer_fields["heads"] = selection["heads"].buffer_address()
        add_kernel(
            reader_text,
            reader_ct.pack(
                tt,
                tensors=reader_tensors,
                **({} if select else dict(chunks=local_chunks)),
            ),
            tt.ReaderConfigDescriptor,
            {},
            point,
            reader_rt.pack(
                **{
                    name: tensor.buffer_address()
                    for name, tensor in reader_tensors.items()
                },
                first_chunk=first,
                **(select_args["reader"] if select else {}),
                **(dict(score_chunks=local_chunks, live=ncentroids) if select else {}),
            ),
        )
        add_kernel(
            compute,
            compute_ct.pack(
                tt, tensors={}, phase=2, **({} if select else dict(n=local_chunks * 32))
            ),
            tt.ComputeConfigDescriptor,
            dict(
                math_fidelity=tt.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                dst_full_sync_en=True,
            ),
            point,
            compute_rt.pack(
                **(dict(select_args["compute"], n=local_chunks * 32) if select else {})
            ),
        )
        add_kernel(
            writer_text,
            writer_ct.pack(
                tt,
                tensors=writer_tensors,
                **({} if select else dict(chunks=local_chunks)),
            ),
            tt.WriterConfigDescriptor,
            {},
            point,
            writer_rt.pack(**writer_fields),
        )

    kernels = _descriptors(tt, groups.values())
    descriptor = tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=semaphores)
    io = list(reader_tensors.values())
    if output is not None:
        io.append(output)
    if selection is not None:
        io.extend(selection["io"])

    def run():
        tt.generic_op(io, descriptor)

    return dict(
        run=run,
        descriptor=descriptor,
        cb_specs=cb_specs,
        io=io,
        output=output if selection is None else selection["output"],
        intervals=output,
        heads=None if selection is None else selection["heads"],
        selection=selection,
        ncentroids=ncentroids,
        padded=padded,
        chunks=chunks,
        workers=len(points),
        shards=shards,
        launch_groups=list(groups.values()),
        upper=upper,
        query=query,
        qnorm=qnorm,
    )


def build_all(
    tt,
    device,
    cells,
    groups,
    *,
    select=False,
    debug_heads=False,
    external_queries=None,
    external_norms=None,
    wait_query=False,
    static_buffers=None,
):
    """Build four disjoint cell scorers as one TT program."""
    if len(cells) != len(groups):
        raise ValueError("one worker group per cell required")
    for values in (external_queries, external_norms):
        if values is not None and len(values) != len(cells):
            raise ValueError("one external query/norm tensor per cell required")
    points = [point for group in groups for point in group]
    if len(points) != len(set(points)):
        raise ValueError("coarse cell worker groups must be disjoint")
    capacity = (
        _selector_capacity(cells, groups)
        if select and wait_query and not debug_heads
        else None
    )
    states = [
        build_cell(
            tt,
            device,
            cell,
            group,
            select=select,
            debug_heads=debug_heads,
            external_query=(
                None if external_queries is None else external_queries[index]
            ),
            external_norm=None if external_norms is None else external_norms[index],
            wait_query=wait_query,
            static_buffers=None if static_buffers is None else static_buffers[index],
            capacity=capacity,
        )
        for index, (cell, group) in enumerate(zip(cells, groups))
    ]
    descriptor = launch_descriptor(tt, states)
    io = [tensor for state in states for tensor in state["io"]]

    def run():
        tt.generic_op(io, descriptor)

    return dict(
        run=run,
        descriptor=descriptor,
        io=io,
        states=states,
        workers=sum(state["workers"] for state in states),
        program_count=1,
    )


def launch_descriptor(tt, states):
    """Share launch handles and matching CB prefixes across all active slots."""
    groups = [[coord for coord, _, _ in state["shards"]] for state in states]
    launches = _merge_launch_groups(tt, [state["launch_groups"] for state in states])
    cbs, semaphores = consolidate(tt, states, groups)
    descriptor = tt.ProgramDescriptor(
        kernels=_descriptors(tt, launches),
        cbs=cbs,
        semaphores=semaphores,
    )
    return descriptor
