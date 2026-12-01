"""Small host descriptions of native static buffers; no TTNN dependency."""

from dataclasses import dataclass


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
        )
