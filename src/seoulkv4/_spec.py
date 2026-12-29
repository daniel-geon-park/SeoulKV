"""Small host descriptions of native static buffers; no TTNN dependency."""

from dataclasses import dataclass
from math import lcm


HEAD_DIMS = (128, 192, 256)
FINE_BLOCK_ROWS = 8
MIDDLE_BLOCK_ROWS = 4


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
