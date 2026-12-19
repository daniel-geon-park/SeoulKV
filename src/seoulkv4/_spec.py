"""Small host descriptions of native static buffers; no TTNN dependency."""

from dataclasses import dataclass
from math import lcm


HEAD_DIMS = (128, 192, 256)


def page_bytes(row_bytes):
    """Smallest 64-byte-aligned page containing an integer number of rows."""
    return lcm(64, row_bytes)


def kernel_layout(dim):
    """Widths for compiled readers. Internal scored rows still occupy 64 bytes."""
    validate_dim(dim)
    plane = dim // 4
    return (
        f"#define SKV4_DIM {dim}\n"
        f"#define SKV4_PLANE {plane}\n"
        f"#define SKV4_PAGE2 {page_bytes(plane)}\n"
        f"#define SKV4_PAGE4 {page_bytes(2 * plane)}\n"
        f"#define SKV4_ROWS2 {page_bytes(plane) // plane}\n"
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
