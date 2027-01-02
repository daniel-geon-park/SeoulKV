"""Bound the shared candidate lists before capture. Never inspect live counts here."""

from dataclasses import dataclass
from typing import Any

from seoulkv4._build.dm import allocate
from seoulkv4._heads import SLOTS, TILE_ROWS
from seoulkv4._kernels.common.query_metadata import allocate_status

ROWS = 32
POSTING_WORKERS = 96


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


def posting_stride(layout, spec):
    # Split ranks of distinct CIDs, at most two 32-ID pages per posting.
    workers = POSTING_WORKERS // layout.n_kv_heads
    capacity = max(min(c.p * layout.group, c.ncentroids) for c in spec.cells)
    return 2 * ((capacity + workers - 1) // workers)


def prefix_stride(layout, pool):
    workers = POSTING_WORKERS // layout.n_kv_heads
    return (pool.pages + workers - 1) // workers


def staging_shape(layout, spec, inputs):
    """One L1 allocation, reused after each consuming program exits.

    Both compactions use 128-byte pages. The last user stores FP32 partials
    in pages of up to 16 rows. Allocating in the largest page size covers
    the per-bank tail of every smaller divisor for any interleave count.
    """
    rows = min(layout.blocks, SLOTS) * TILE_ROWS
    pages = max(
        POSTING_WORKERS * posting_stride(layout, spec),
        POSTING_WORKERS * prefix_stride(layout, inputs[2]),
        len(layout.tiles) * TILE_ROWS * inputs[4].pages,
    )
    return (pages + rows - 1) // rows, rows * ROWS


def program(tt, io, descriptor):
    def run():
        tt.generic_op(io, descriptor)

    return dict(io=io, descriptor=descriptor, run=run)
