"""QueryPrepare owns its argument words and circular-buffer IDs."""

from enum import IntEnum, unique

from seoulkv4._kernels.common.argument_abi import CompileABI, Field, layout


@unique
class QueryPrepareCB(IntEnum):
    RAW_QUERY = 0
    QUERY_TILES = 2
    SCALE_TILES = 3
    NORM_TILE = 4
    # Private FP32 transport. Normal products are rounded to BF16. If Q * a
    # overflows, 0x7f00 with a nonzero low half carries BF16(Q * a / 256).
    # Tiny products and BF16 rounding boundaries retain the original FP32.
    PRODUCT_TILES = 5
    OUTPUT_SCRATCH = 6


@unique
class QueryPrepareSemaphore(IntEnum):
    OPERANDS_READY = 0
    RAW_READY = 1
    EARLY_WRITER_DONE = 2


WRITERS_PER_GROUP = 2
# Store the four live FP32 rows of each top face. Keep a fixed group stride
# for all supported widths, including the padded tail of the archive.
SCALE_FACES_PER_GROUP = 8 * 2
SCALE_PAGE_BYTES = 4 * 16 * 4


def scale_shape(heads):
    return (heads * SCALE_FACES_PER_GROUP, SCALE_PAGE_BYTES)


def packet_bytes(writers):
    """Size of one writer-owned portion of the aligned output packet."""
    if writers not in (1, WRITERS_PER_GROUP):
        raise ValueError("invalid QueryPrepare writer count")
    return 16384 // writers


PACKET_BYTES = packet_bytes(WRITERS_PER_GROUP)
PACKET_ELEMENTS = PACKET_BYTES // 2
SCRATCH_BYTES = 5 * PACKET_BYTES + 64
MAX_COARSE_CONSUMERS = 28

READER_RT = layout("raw_query", "scales", "group", "status", "page", "kv")
READER_CT = CompileABI(layout(), ("raw_query", "scales", "status"))
COMPUTE_CT = CompileABI(layout("lambda_bits"), ())
WRITER_RT = layout(
    "coarse",
    "fine",
    "norm",
    "stage15",
    "matrix",
    "compact",
    "group",
    "worker",
    Field("peers", 2 * (WRITERS_PER_GROUP - 1)),
    "owner_x",
    "owner_y",
    "consumer_count",
    Field("consumers", 2 * MAX_COARSE_CONSUMERS),
    "lambda_bits",
)
WRITER_CT = CompileABI(
    layout("consumer_ready_semaphore"),
    ("coarse", "fine", "norm", "stage15", "matrix", "compact"),
)
