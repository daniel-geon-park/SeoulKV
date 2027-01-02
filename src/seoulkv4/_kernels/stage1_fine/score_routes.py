"""Keep Fine selection local and schedule scoring across the two NoC groups."""

from dataclasses import dataclass

from seoulkv4._heads import TILE_ROWS
from seoulkv4._kernels.common.mask_handoff import HEADER_WORDS, tag_offset


HOME = (28, 28, 28, 24)
MIN_WORKERS = 21


def selection_partitions(layout, cells):
    """Use the same Fine cuts across padded, multi-tile and mixed-budget tasks.

    A native K512 local tie depends on its 512-lane origin. A homogeneous
    direct handoff of full operands keeps the original index-slot boundaries.
    When we mask, split or change the probe budget, the same logical job must
    keep its boundaries even as the work moves between physical slots.
    Only the selection split changes. Every worker still scores and merges.
    """
    full_operands = all(
        tile.block == 0 and tile.rows == TILE_ROWS for tile in layout.tiles
    )
    if full_operands and len({cell["p"] for cell in cells}) == 1:
        return 0
    return min(
        min(HOME) // 4,
        *(max(1, (cell["ncentroids"] + 31) // 32 // 4) for cell in cells),
    )


@dataclass(frozen=True)
class ScoreRoutes:
    workers: tuple[int, ...]
    capacity: int
    scale_bytes: int
    inputs: dict[str, list[int]]
    xy: list[int]


def prepare_routes(tt, device, cells, groups, shared_upper, tags, queries, buffers):
    """Build one immutable address table, shared by the resident Fine descriptors."""
    slots = len(cells)
    if not 1 <= slots <= len(HOME) or tuple(map(len, groups)) != HOME[:slots]:
        raise ValueError("live Fine requires a prefix of the 7/7/7/6 selector cohorts")
    if len({cell.get("head_dim", 256) for cell in cells}) != 1:
        raise ValueError("live Fine requires a common head dimension")
    arrays = (shared_upper, tags, queries, buffers)
    if any(v is None or len(v) != slots for v in arrays):
        raise ValueError("live Fine requires one K, Q and mask input per slot")
    # build() clips each group to full cohorts for short codebooks. Keep
    # their original selector partition and fixed offsets into the XY table.
    tiles = [(int(cell["ncentroids"]) + 31) // 32 for cell in cells]
    workers = tuple(min(h, max(4, t)) // 4 * 4 for h, t in zip(HOME, tiles))
    minimum = min(MIN_WORKERS, *workers)
    if minimum < max(workers) // 4:
        raise ValueError("a Fine score shard would span more than two cohorts")
    capacity = max(2, (max(tiles) + minimum - 1) // minimum) * 32
    # A donor can score any slot. Directory i is at i*HEADER_WORDS,
    # followed by up to a whole mask (even two IDs can be far apart).
    # After enumeration the same space holds compact per-key scales plus
    # one 64-byte page per 512 centroids in the sorted inclusive span.
    # Keep the entire CB prefix identical across all scoring groups.
    scale_bytes = max(
        ((slots - 1) * HEADER_WORDS + tag_offset(max(tiles) * 32)) * 4,
        capacity * 4 + ((max(tiles) + 15) // 16) * 64,
    )
    packed = []
    for group in groups:
        coords = [device.worker_core_from_logical_core(tt.CoreCoord(*p)) for p in group]
        if not all(0 <= c.x < 256 and 0 <= c.y < 256 for c in coords):
            raise ValueError("Fine virtual NoC coordinates must fit in two bytes")
        xy = [c.x | (c.y << 8) for c in coords]
        packed.extend(a | (b << 16) for a, b in zip(xy[::2], xy[1::2]))
    inputs = dict(
        upper=[t.buffer_address() for t in shared_upper],
        lower=[b["lower"].buffer_address() for b in buffers],
        tables=[b["tables"].buffer_address() for b in buffers],
        ids=[t.buffer_address() for t in tags],
        query=[t.buffer_address() for t in queries],
    )
    # The runtime ABI has fixed offsets. Inactive entries are never read.
    for field in inputs.values():
        field.extend([0] * (len(HOME) - slots))
    packed.extend([0] * (sum(HOME) // 2 - len(packed)))
    return ScoreRoutes(workers, capacity, scale_bytes, inputs, packed)


def schedule(workers=HOME):
    """Specialize only for the static selector counts. Loads change every Q."""
    a, b, c, d = (*workers, *([0] * (len(HOME) - len(workers))))
    minimum = min(MIN_WORKERS, *workers)
    return (
        f"""
constexpr uint32_t active_slots = {len(workers)};
constexpr uint32_t min_workers = {minimum}, budget = {sum(workers)};
constexpr uint32_t home_count(uint32_t i) {{
    return i < 2 ? (i ? {b} : {a}) : (i == 2 ? {c} : {d});
}}
"""
        + _SOLVER
    )


_SOLVER = r"""
struct ScorePlan {
    uint32_t own, slot, rank, workers;
};

inline ScorePlan score_plan(uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                            uint32_t slot, uint32_t lane) {
    auto high = [](uint32_t x, uint32_t y) { return x > y ? x : y; };
    auto clamp = [](uint32_t n, uint32_t lo, uint32_t hi) {
        return n < lo ? lo : n > hi ? hi : n;
    };
    // Find the smallest feasible maximum number of tiles per worker.
    constexpr uint32_t limit = budget - (active_slots - 1) * min_workers;
    const uint32_t largest = high(high(a, b), high(c, d));
    uint32_t peak = high((a+b+c+d+budget-1)/budget, (largest+limit-1)/limit);
    if (!peak) peak = 1;
    uint32_t na, nb, nc, nd;
    for (;;) {
        na = home_count(0) ? high(min_workers, (a+peak-1)/peak) : 0;
        nb = home_count(1) ? high(min_workers, (b+peak-1)/peak) : 0;
        nc = home_count(2) ? high(min_workers, (c+peak-1)/peak) : 0;
        nd = home_count(3) ? high(min_workers, (d+peak-1)/peak) : 0;
        if (na+nb+nc+nd <= budget) break;
        ++peak;
    }

    // Keep the original NoC split whenever it achieves that peak, then retain
    // the original lanes within each pair as far as each minimum allows.
    const uint32_t split = clamp(home_count(0)+home_count(1), na+nb, budget-nc-nd);
    const uint32_t first = clamp(home_count(0), na, split-nb);
    const uint32_t third = clamp(home_count(2), nc, budget-split-nd);
    auto count = [&](uint32_t i) {
        return i < 2 ? (i ? split-first : first) : (i == 2 ? third : budget-split-third);
    };
    const uint32_t own = count(slot);
    if (lane < own) return {own, slot, lane, own};

    // Enumerate donor tails and receiving slots in KV order. Exhaust each
    // pair's local donors before appending workers from the other NoC.
    auto surplus = [&](uint32_t i) {
        return home_count(i) > count(i) ? home_count(i) - count(i) : 0u;
    };
    auto need = [&](uint32_t i) {
        return count(i) > home_count(i) ? count(i) - home_count(i) : 0u;
    };
    uint32_t pair = slot & 2u;
    uint32_t offset = lane - own + ((slot & 1) ? surplus(pair) : 0);
    const uint32_t local = need(pair) + need(pair+1);
    if (offset >= local) {
        pair ^= 2u;
        offset = offset - local + surplus(pair) + surplus(pair+1);
    }
    const uint32_t left = need(pair);
    const uint32_t target = pair + (offset >= left);
    const uint32_t rank = home_count(target) + (offset >= left ? offset-left : offset);
    return {own, target, rank, count(target)};
}
"""
