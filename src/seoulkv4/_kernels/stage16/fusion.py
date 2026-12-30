"""Production fused refinement, using the validated tensor/accessor ABI.

The lower-level builders supply tensor lifetimes/runtime accessors, not
dispatched split programs. No rendered C++ is inspected or transformed.
"""

from seoulkv4.config import STAGE16_PER_SHARD
from seoulkv4._kernels.codegen import refinement_fusion as codegen
from seoulkv4._kernels.stage16.fusion_abi import (
    FRONTIER_PACKET_BYTES,
    STAGE2_TILES_PER_READER,
    STAGE2_UNION_MAX,
    FusionCB as CB,
)
from seoulkv4._kernels.stage16.fusion_abi import FusionSemaphore as SEM


def combine(tt, a, b, *, n16, context, head_dim=256, retained_dram=False, local_middle=False):
    tiles = head_dim // 32
    local = n16 // 4
    if local > 2048 or n16 % 4:
        raise ValueError("fused refinement requires four <=2048-entry shards")
    if a["worker_groups"] != b["worker_groups"]:
        raise ValueError("refinement topology mismatch")
    ids = max(1, (context - 1).bit_length())
    quarter = (((local + 31) // 32) + 3) // 4
    old = a["descriptor"].kernels
    cores = old[0].core_ranges
    specs = []

    def cb(index, dtype, size, pages=1, *, tile=None):
        specs.append(
            dict(id=int(index), format=str(dtype), page_size=size, pages=pages)
        )
        return tt.CBDescriptor(
            total_size=size * pages,
            core_ranges=cores,
            format_descriptors=[
                tt.CBFormatDescriptor(
                    buffer_index=int(index), data_format=dtype, page_size=size,
                    **({"tile": tile} if tile is not None else {}),
                )
            ],
        )

    cbs = [
        cb(CB.DECODED_KEYS, tt.bfloat16, 2048, tiles),
        cb(
            CB.PARTIAL_CACHE, tt.uint32, 512, 4 * quarter,
            tile=tt.TileDescriptor(height=4, width=32),
        ),
        cb(CB.TOPK_SECOND_INPUT, tt.bfloat16, 2048),
        cb(CB.COPY_WITNESS, tt.bfloat16, 2048, 2),
        cb(CB.UNION_META, tt.uint32, ((STAGE2_UNION_MAX + 16) // 16) * 64),
        cb(
            CB.STAGE2_QUERY, tt.bfloat16, 256, tiles,
            tile=tt.TileDescriptor(height=4, width=32),
        ),
        cb(CB.STAGE2_FRONTIER, tt.uint32, 4096, 2),
        cb(CB.STAGE16_FRONTIER, tt.float32, 4096, 2),
        cb(CB.LIVE_CONTROL, tt.bfloat16, 16, 2),
        cb(CB.STAGE16_MERGE, tt.uint32, STAGE16_PER_SHARD * 16),
        cb(CB.STAGE16_THRESHOLD, tt.uint32, 4096),
        cb(
            CB.MATRIX_QUERY, tt.bfloat16, 256, tiles,
            tile=tt.TileDescriptor(height=4, width=32),
        ),
        cb(CB.DECODE_SCRATCH, tt.bfloat16, 2048, tiles),
        cb(CB.PACKED_CANDIDATES, tt.uint32, 16 * head_dim, 4),
        cb(CB.PACKED_MIDDLE, tt.uint32, 16 * head_dim, quarter),
        cb(CB.SOURCE_IDS, tt.uint32, ((local * 4 + 190) // 64) * 64),
        # One page holds four head-major rows. Both phases reuse it after
        # all outbound score reads have completed, including empty quarters.
        cb(
            CB.HEAD_SCORE_ROWS, tt.bfloat16, 256 * max(quarter, STAGE2_TILES_PER_READER),
            tile=tt.TileDescriptor(height=4, width=32),
        ),
        cb(CB.STAGE2_EXCHANGE, tt.uint32, 4096),
        cb(CB.SELECTOR_INPUT, tt.bfloat16, 4096),
        # Four head packets on each shard owner, then the final IDs and unscaled BF16 scores.
        # The Stage II exchange reuses the first packet after all gathers.
        cb(CB.WRITER_SCRATCH, tt.uint8, 4 * FRONTIER_PACKET_BYTES + 768),
    ]
    if head_dim == 192:
        # Only 96-byte low rows may require a separate aligned GDDR read.
        cbs.append(cb(CB.ROW_SCRATCH, tt.uint32, 4096))
    kernels = []
    for kind, donor in zip(
        ("reader", "compute", "writer"), (old[0], old[1], b["descriptor"].kernels[2])
    ):
        kernels.append(
            tt.KernelDescriptor(
                kernel_source=getattr(codegen, kind)(
                    local=local,
                    id_bits=ids,
                    head_dim=head_dim,
                    **({"retained_dram": retained_dram, "local_middle": local_middle} if kind == "reader" else {}),
                ),
                source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores,
                compile_time_args=list(donor.compile_time_args),
                runtime_args=donor.runtime_args,
                config=donor.config,
            )
        )
    descriptor = tt.ProgramDescriptor(
        kernels=kernels,
        cbs=cbs,
        semaphores=[
            tt.SemaphoreDescriptor(id=int(sem), core_ranges=cores, initial_value=0)
            for sem in SEM
        ],
    )
    io, seen = [], set()
    for tensor in (*a["io"], *b["io"]):
        if id(tensor) not in seen:
            io.append(tensor)
            seen.add(id(tensor))

    def run():
        tt.generic_op(io, descriptor)
        return b["outputs"]

    return dict(
        b,
        run=run,
        descriptor=descriptor,
        io=io,
        stage16_dynamic_input_count=True,
        head_dim=head_dim,
        stage16_schedule=a["stage16_schedule"],
        fusion_cb_specs=specs,
        fusion_cb_bytes=sum(s["page_size"] * s["pages"] for s in specs),
    )
