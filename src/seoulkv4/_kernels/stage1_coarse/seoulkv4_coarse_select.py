"""K512 threshold tree and source-owned survivor masks for Stage-I coarse.

Workers write dense head masks at fixed offsets. The root publishes a rank
directory so Fine can independently enumerate balanced survivor ranges.
"""

from __future__ import annotations

import math

from seoulkv4._kernels.common.core_ranges import core_ranges as _ranges
from seoulkv4._kernels.common.mask_handoff import (
    HEADER_WORDS,
    decode_directory,
    tag_offset,
)
from seoulkv4._kernels.stage1_coarse.abi import (
    MASK_SCORES,
)
from seoulkv4._kernels.stage1_coarse.abi import (
    CoarseCB as CB,
)
from seoulkv4._kernels.stage1_coarse.abi import (
    CoarseSemaphore as SEM,
)
from seoulkv4._kernels.stage1_coarse.configuration import format_descriptors


def prepare(
    tt, device, cell, padded, points, shards, *, debug_heads=False, capacity=None
):
    p = int(cell["p"])
    if p % 16 or not 16 <= p <= 512:
        raise ValueError("coarse K512 requires P in 16..512, multiple of16")
    if len(shards) % 4 or not 4 <= len(shards) <= 32:
        raise ValueError("coarse selection requires four-core cohorts")
    cohorts = []
    for start in range(0, len(shards), 4):
        members = shards[start : start + 4]
        base = members[0][1] * 32
        end = (members[-1][1] + members[-1][2]) * 32
        cohorts.append((base, end - base))
    if cohorts[-1][0] + cohorts[-1][1] != padded:
        raise ValueError("coarse cohorts do not cover the padded centroid range")
    max_local = max(span * 32 for _, _, span in shards)
    chunks = max(math.ceil(width / 512) for _, width in cohorts)
    workers = len(points)
    if capacity is not None:
        # A four-worker cohort spans at most 4 * capacity.chunks groups
        # of 32 centroids. One K512 page covers 16 such groups.
        assert chunks <= (capacity.chunks + 3) // 4 and workers <= capacity.workers
        max_local = capacity.chunks * 32
        chunks = (capacity.chunks + 3) // 4
        workers = capacity.workers
    mask_tiles = math.ceil(max_local / MASK_SCORES)
    pitch = mask_tiles * MASK_SCORES
    cores = _ranges(tt, points)
    frontier_specs = (
        [
            (CB.FRONTIER_VALUES, tt.bfloat16, 2048, 1),
            (CB.FRONTIER_INDICES, tt.uint32, 4096, 1),
            (CB.PEER_FRONTIERS, tt.uint8, 3072, 3),
            (CB.MERGE_VALUES, tt.bfloat16, 2048, 1),
            (CB.MERGE_INDICES, tt.uint32, 4096, 1),
        ]
        if debug_heads
        else [
            (CB.FRONTIER_VALUES, tt.uint32, 4096, 1),
            (CB.PEER_FRONTIERS, tt.uint32, 2048, 3),
        ]
    )
    specs = [
        (CB.LOCAL_SCORE_TILES, tt.bfloat16, 2048, chunks),
        # Production sends PACK bytes directly. Only debug stages a 3 KiB frontier.
        (CB.SELECTOR_SCRATCH, tt.uint8, 3072 if debug_heads else HEADER_WORDS * 4, 1),
        (CB.WORKER_COUNTS, tt.uint8, workers * 64, 1),
        (CB.LOWER_INTERVALS, tt.bfloat16, pitch * 8, 1),
        (CB.UPPER_INTERVALS, tt.bfloat16, pitch * 8, 1),
        (CB.CONTROL, tt.uint8, 64, 1),
        (CB.HEADER_READY, tt.uint8, 64, 1),
        (CB.MASK_WORDS, tt.uint8, MASK_SCORES // 2, mask_tiles),
        *frontier_specs,
    ]
    cbs = [
        tt.CBDescriptor(
            total_size=page * count,
            core_ranges=cores,
            format_descriptors=format_descriptors(tt, index, dtype, page),
        )
        for index, dtype, page, count in specs
    ]
    semaphores = [
        tt.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in SEM
    ]
    output = tt.allocate_tensor_on_device(
        tt.Shape((math.ceil((tag_offset(padded) + padded) / 1024), 1024)),
        tt.uint32,
        tt.ROW_MAJOR_LAYOUT,
        device,
        tt.L1_MEMORY_CONFIG,
    )
    heads = None
    if debug_heads:
        heads = tt.allocate_tensor_on_device(
            tt.Shape((4, p)),
            tt.uint32,
            tt.ROW_MAJOR_LAYOUT,
            device,
            tt.DRAM_MEMORY_CONFIG,
        )
    physical = [
        device.worker_core_from_logical_core(tt.CoreCoord(*point)) for point in points
    ]

    def args(index):
        cohort, head = divmod(index, 4)
        base, width = cohorts[cohort]
        stride = cohort & -cohort
        parent = cohort - stride if cohort else 0
        level = stride.bit_length() - 1 if cohort else 0
        root = physical[0]
        parent_core = physical[parent * 4 + head]
        group_xy = [
            value
            for core in physical[cohort * 4 : cohort * 4 + 4]
            for value in (core.x, core.y)
        ]
        all_xy = [value for core in physical for value in (core.x, core.y)]
        return dict(
            reader=dict(width=width, cohort=cohort, cohorts=len(cohorts)),
            compute=dict(
                chunks=math.ceil(width / 512),
                tail=(width - 1) % 512 + 1,
                base=base,
                cohort=cohort,
                cohorts=len(cohorts),
            ),
            writer=dict(
                base=base,
                cohort=cohort,
                head=head,
                worker=index,
                workers=len(points),
                root_x=root.x,
                root_y=root.y,
                parent_x=parent_core.x,
                parent_y=parent_core.y,
                parent_level=level,
                cohort_peers=group_xy,
                worker_peers=all_xy,
            ),
        )

    return dict(
        io=[output] + ([heads] if heads is not None else []),
        output=output,
        heads=heads,
        live=int(cell["ncentroids"] if "ncentroids" in cell else len(cell["upper"])),
        cbs=cbs,
        cb_specs=specs,
        semaphores=semaphores,
        args=args,
        cohorts=cohorts,
    )


def readback(tt, state):
    """Reconstruct ordered tags for diagnostics without a Fine launch."""
    return decode_directory(tt.to_torch(state["output"]), state["live"])
