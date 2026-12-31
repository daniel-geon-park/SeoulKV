"""Small host descriptions of native static buffers; no TTNN dependency."""

from dataclasses import dataclass
from math import lcm
from numbers import Real

from ._heads import validate_kv_heads


HEAD_DIMS = (128, 192, 256)
FINE_BLOCK_ROWS = 8
MIDDLE_BLOCK_ROWS = 4
_FP32_MAX = float.fromhex("0x1.fffffep+127")


def validate_context(context):
    if type(context) is not int or not 6400 <= context <= 524288 or context % 4:
        raise ValueError("index context must be a multiple of 4 in [6400, 524288]")


def validate_centroid_count(nc):
    # Fine packs a position in 16 bits. Coarse consumes full groups of 32.
    if type(nc) is not int or not 32 <= nc <= 65536 or nc % 32:
        raise ValueError("centroid count must be a multiple of 32 in [32, 65536]")


def validate_probe_count(p, nc):
    limit = min(512, nc)
    if type(p) is not int or not 16 <= p <= limit or p % 16:
        raise ValueError(f"each nprobe must be a multiple of 16 in [16, {limit}]")


def validate_lam(lam):
    # QueryPrepare packs this parameter into one FP32 runtime argument.
    if isinstance(lam, bool) or not isinstance(lam, Real) or not 0 <= lam <= _FP32_MAX:
        raise ValueError("lam must be finite, nonnegative and fit in FP32")


def dense_pages(count):
    """Two consecutive dense keys share a page. TT buffers need at least one."""
    return max(1, (count + 1) // 2)


def fine_page_bytes(row_bytes):
    """One aligned block of consecutive centroid residuals per GDDR page."""
    return FINE_BLOCK_ROWS * row_bytes


def middle_page_bytes(row_bytes):
    """One aligned block of consecutive Stage 1.6 token residuals per GDDR page."""
    return MIDDLE_BLOCK_ROWS * row_bytes


def page_bytes(row_bytes):
    """Smallest 64-byte-aligned page containing an integer number of rows."""
    return lcm(64, row_bytes)


@dataclass(frozen=True)
class TilePlan:
    """Logical K depth. Storage stride belongs to the buffer that owns it."""

    dim: int

    def __post_init__(self):
        validate_dim(self.dim)

    @property
    def tiles(self):
        return self.dim // 32

    def batches(self, limit=4):
        """Yield the start and live tile count of each Dst batch."""
        if limit <= 0:
            raise ValueError("tile batch limit must be positive")
        return tuple(
            (start, min(limit, self.tiles - start))
            for start in range(0, self.tiles, limit)
        )

    def defines(self):
        return (
            f"#define SKV4_DIM {self.dim}\n"
            f"#define SKV4_TILES {self.tiles}\n"
        )


def kernel_layout(dim):
    """Widths for compiled kernels. Packed input rows may have a larger stride."""
    plan = TilePlan(dim)
    plane = dim // 4
    return (
        plan.defines()
        + f"#define SKV4_PLANE {plane}\n"
        f"#define SKV4_PAGE4 {page_bytes(2 * plane)}\n"
        f"#define SKV4_ROWS4 {page_bytes(2 * plane) // (2 * plane)}\n"
    )


def validate_dim(d):
    if type(d) is not int or d not in HEAD_DIMS:
        raise ValueError(f"expected head_dim in {HEAD_DIMS}, got {d}")
    return d


@dataclass(frozen=True)
class CellSpec:
    context: int
    r0: int
    r1: int
    ncentroids: int
    p: int
    lam: float
    key_hash: str | None = None

    def runtime(self):
        return dict(
            context=self.context,
            r0=self.r0,
            r1=self.r1,
            ncentroids=self.ncentroids,
            p=self.p,
            lam=self.lam,
            group_scale_size=32,
            summary_codec="group-scale-32-v1",
            centroid_codec="fp16-scale-odd-v1",
            fine_scoring="post-scale-bf16",
        )


@dataclass(frozen=True)
class IndexSpec:
    cells: tuple[CellSpec, ...]
    postings: tuple[dict, ...]
    backend: str = "torch"
    seed: int | None = None

    head_dim: int = 256

    def __post_init__(self):
        validate_dim(self.head_dim)
        validate_kv_heads(len(self.cells))
        if len(self.postings) != len(self.cells):
            raise ValueError("expected one posting table per KV head")
        for cell in self.cells:
            validate_context(cell.context)
            validate_centroid_count(cell.ncentroids)

    @property
    def n_kv_heads(self):
        return len(self.cells)

    @classmethod
    def from_host(cls, cells, payload):
        return cls(
            tuple(
                CellSpec(
                    context=int(c["context"]),
                    r0=int(c["r0"]),
                    r1=int(c["r1"]),
                    ncentroids=len(c["upper"]),
                    p=int(c["p"]),
                    lam=float(c["lam"]),
                    key_hash=c.get("key_hash"),
                )
                for c in cells
            ),
            tuple(dict(p["stats"]) for p in payload["postings"]),
            seed=cells[0].get("seed"),
            head_dim=cells[0]["centroids"].shape[-1],
        )
