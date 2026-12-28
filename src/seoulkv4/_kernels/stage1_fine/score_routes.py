"""Keep Fine selection local and schedule scoring across the two NoC groups."""

from dataclasses import dataclass


HOME = (28, 28, 28, 24)
MIN_WORKERS = 21


@dataclass(frozen=True)
class ScoreRoutes:
    workers: tuple[int, ...]
    capacity: int
    inputs: dict[str, list[int]]
    xy: list[int]


def prepare_routes(tt, device, cells, groups, shared_upper, tags, queries, buffers):
    """Build one immutable address table, shared by all four Fine descriptors."""
    if tuple(map(len, groups)) != HOME:
        raise ValueError("live Fine requires 7/7/7/6 selector cohorts")
    if len({cell.get("head_dim", 256) for cell in cells}) != 1:
        raise ValueError("live Fine requires a common head dimension")
    arrays = (shared_upper, tags, queries, buffers)
    if any(v is None or len(v) != 4 for v in arrays):
        raise ValueError("live Fine requires four resident K, Q and mask inputs")
    # build() clips each group to full cohorts for short codebooks. Keep
    # their original selector partition and fixed offsets into the XY table.
    tiles = [(int(cell["ncentroids"]) + 31) // 32 for cell in cells]
    workers = tuple(min(h, max(4, t)) // 4 * 4 for h, t in zip(HOME, tiles))
    minimum = min(MIN_WORKERS, *workers)
    if minimum < max(workers) // 4:
        raise ValueError("a Fine score shard would span more than two cohorts")
    # CB6 must hold four directories and the mask bytes before scale lookup.
    # At least two 32-key tiles give 4352 B even for a very short codebook.
    capacity = max(2, (max(tiles) + minimum - 1) // minimum) * 32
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
    return ScoreRoutes(workers, capacity, inputs, packed)


def schedule(workers=HOME):
    """Specialize only for the static selector counts. Loads change every Q."""
    a, b, c, d = workers
    minimum = min(MIN_WORKERS, *workers)
    return (
        f"""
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
    constexpr uint32_t limit = budget - 3 * min_workers;
    const uint32_t largest = high(high(a, b), high(c, d));
    uint32_t peak = high((a+b+c+d+budget-1)/budget, (largest+limit-1)/limit);
    if (!peak) peak = 1;
    uint32_t na, nb, nc, nd;
    for (;;) {
        na = high(min_workers, (a+peak-1)/peak);
        nb = high(min_workers, (b+peak-1)/peak);
        nc = high(min_workers, (c+peak-1)/peak);
        nd = high(min_workers, (d+peak-1)/peak);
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
