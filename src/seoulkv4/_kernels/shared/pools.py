"""Bound the shared candidate lists before capture. Never inspect live counts here."""

from dataclasses import dataclass
from typing import Any

from seoulkv4._build.dm import allocate
from seoulkv4._kernels.common.query_metadata import allocate_status

ROWS = 32


@dataclass(frozen=True)
class Pool:
    capacity: int
    stride: int
    ids: Any
    counts: Any
    positions: Any = None

    @property
    def pages(self):
        return self.stride // ROWS


def score_pages(bits, tokens):
    """Page count per query and BF16 values per page for an SFPU run."""
    if bits not in (2, 4, 8):
        raise ValueError("expected a two, four or eight bit key")
    run = 2048 if bits == 2 else 512
    return ((tokens + run - 1) // run) | 1, run


def allocate_pool(tt, device, layout, capacity, *, positions=False):
    stride = (capacity + ROWS - 1) // ROWS * ROWS
    pages = layout.n_kv_heads * (stride // ROWS)
    return Pool(
        capacity,
        stride,
        allocate(tt, device, pages, ROWS, tt.uint32, l1=True),
        allocate_status(tt, device, layout.n_kv_heads),
        allocate(tt, device, pages, ROWS, tt.uint32, l1=True) if positions else None,
    )


def capacities(layout, zones, args):
    """Every selector reads all pages, even for candidates found in later waves."""
    a = min(
        zones.local_begin - zones.sink, layout.blocks * args.skv4_stage15_candidates
    )
    b = min(a, layout.group * args.skv4_stage15_union_m)
    return a, b, min(b, layout.group * args.skv4_stage16_m)


def program(tt, io, descriptor):
    def run():
        tt.generic_op(io, descriptor)

    return dict(io=io, descriptor=descriptor, run=run)
