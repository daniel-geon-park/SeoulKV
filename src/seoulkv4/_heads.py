"""Logical GQA ownership and the bounded query tiles scheduled on Blackhole."""

from dataclasses import dataclass
from math import gcd

# The compute operand has four rows. A slot reserves a physical worker group.
# Neither number is the number of KV heads in an index.
TILE_ROWS = 4
SLOTS = 4


def _check_power(value, limit, name):
    if type(value) is not int or not 1 <= value <= limit or value & (value - 1):
        raise ValueError(f"{name} must be a power of two in [1, {limit}]")


def validate_q_heads(count):
    _check_power(count, 64, "number of Q heads")
    return count


def validate_kv_heads(count):
    _check_power(count, 4, "number of KV heads")
    return count


@dataclass(frozen=True)
class QueryTile:
    kv: int
    block: int
    first: int
    rows: int

    @property
    def mask(self):
        return (1 << self.rows) - 1


@dataclass(frozen=True)
class HeadLayout:
    n_heads: int
    n_kv_heads: int

    def __post_init__(self):
        validate_q_heads(self.n_heads)
        validate_kv_heads(self.n_kv_heads)
        if self.n_heads % self.n_kv_heads:
            raise ValueError(
                "the number of Q heads must be divisible by the number of KV heads"
            )

    @property
    def group(self):
        return self.n_heads // self.n_kv_heads

    @property
    def blocks(self):
        return (self.group + TILE_ROWS - 1) // TILE_ROWS

    @property
    def requires_tile_join(self):
        """At least one KV input has multiple independently scheduled producers."""
        return self.blocks > 1

    @property
    def page_rows(self):
        # Powers of two guarantee that every block has exactly this many rows.
        return gcd(self.group, TILE_ROWS)

    @property
    def tiles(self):
        return tuple(
            QueryTile(kv, off // TILE_ROWS, kv * self.group + off, self.page_rows)
            for kv in range(self.n_kv_heads)
            for off in range(0, self.group, TILE_ROWS)
        )

    @property
    def resident_waves(self):
        """Keep each worker slot on one KV even with unequal codebooks and P."""
        width = min(self.blocks, SLOTS // self.n_kv_heads)
        tiles = self.tiles
        return tuple(
            tuple(
                tiles[kv * self.blocks + start + lane]
                for kv in range(self.n_kv_heads)
                for lane in range(width)
            )
            for start in range(0, self.blocks, width)
        )

    @property
    def waves(self):
        tiles = self.tiles
        return tuple(tiles[i : i + SLOTS] for i in range(0, len(tiles), SLOTS))
