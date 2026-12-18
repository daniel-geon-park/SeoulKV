"""Bounded Leaf schedule. Preserve seed and label offsets across regrouping."""

WORKERS = 110
BATCHES = 5
SLOTS = 32
CENTERS = 2 * WORKERS
KEYS = 1024
ROUTES = 32768
MAX_ROWS = 8192
MAX_CENTERS = 64


def groups(n):
    return (n + 31) // 32


def batches(slices):
    """Return five single-wave batches, or None for the general eager builder."""
    ordered = sorted(slices, key=lambda s: (-groups(s[3]), -s[2], s[0]))
    if any(s[2] > MAX_ROWS or groups(s[3]) > MAX_CENTERS for s in ordered):
        return None
    for concentrate in (True, False):
        result = [[] for _ in range(BATCHES)]
        used = [[0, 0, 0] for _ in result]
        for item in ordered:
            r, g = groups(item[2]), groups(item[3])
            best = None
            for i, (c, k, p) in enumerate(used):
                if (
                    len(result[i]) == SLOTS
                    or c + g > CENTERS
                    or k + r > KEYS
                    or p + r * g > ROUTES
                ):
                    continue
                if concentrate and i < 2:
                    best = (c, len(result[i]), i)
                    break
                candidate = c, len(result[i]), i
                if best is None or candidate < best:
                    best = candidate
            if best is None:
                break
            c, _, i = best
            result[i].append(item)
            used[i] = [c + g, used[i][1] + r, used[i][2] + r * g]
        else:
            if all(result):
                return result
    return None


# The device planner uses the key offsets for tie-breaking. These increase
# strictly with the original IDs of all nonempty buckets.
HEADER = (
    f"""
constexpr uint32_t worker_count = {WORKERS}, batch_count = {BATCHES}, slots = {SLOTS};
constexpr uint32_t key_groups = {KEYS}, center_groups = {CENTERS}, route_pages = {ROUTES};
constexpr uint32_t max_rows = {MAX_ROWS}, max_groups = {MAX_CENTERS};
"""
    + r"""
struct BucketSlice {
    uint32_t offset, leaf, rows, leaves, key_row, center_row, route_page, pad;
    uint32_t keys() const { return (rows+31)/32; }
    uint32_t groups() const { return (leaves+31)/32; }
};
static_assert(sizeof(BucketSlice) == 32);
"""
)

# Embedded in the planner after the seed-order prefix sums. Keep the full
# array on L1 scratch, never on the small data-mover stack.
PLACE = r"""
#ifdef BUILD_RT_PLACEMENT
auto sorted = reinterpret_cast<BucketSlice*>(base + 4096);
auto bins = sorted + 128;
uint32_t live = 0;
bool bounded = !packet[0];
for (uint32_t i = 0; i < buckets; ++i) {
    const uint32_t nrow = counts[i];
    if (!nrow) continue;
    auto& b = sorted[live++];
    b = {packet[16+2*i] - nrow, packet[17+2*i] - leaves[i], nrow, leaves[i]};
    bounded &= b.rows <= max_rows && b.groups() <= max_groups;
}
if (bounded) {
    std::sort(sorted, sorted+live, [](const BucketSlice& a, const BucketSlice& b) {
        if (a.groups() != b.groups()) return a.groups() > b.groups();
        if (a.rows != b.rows) return a.rows > b.rows;
        return a.offset < b.offset;
    });
}
for (uint32_t pass = 0; bounded && pass < 2; ++pass) {
    uint32_t c[batch_count]{}, k[batch_count]{}, p[batch_count]{}, used[batch_count]{};
    bool ok = true;
    for (uint32_t i = 0; i < live; ++i) {
        const auto& b = sorted[i];
        const uint32_t g = b.groups(), r = b.keys();
        uint32_t j = batch_count;
        for (uint32_t t = 0; t < batch_count; ++t) {
            if (used[t] >= slots || c[t]+g > center_groups || k[t]+r > key_groups ||
                p[t]+r*g > route_pages) continue;
            if (!pass && t < 2) { j = t; break; }
            if (j == batch_count || c[t]<c[j] || (c[t]==c[j] && used[t]<used[j])) j = t;
        }
        if (j == batch_count) { ok = false; break; }
        auto& out = bins[j*slots + used[j]++];
        out = b;
        out.key_row = 32*k[j];
        out.center_row = 32*c[j];
        out.route_page = p[j];
        c[j] += g;
        k[j] += r;
        p[j] += r*g;
    }
    for (uint32_t j=0; j<batch_count; ++j) ok &= used[j] > 0;
    if (!ok) continue;
    for (uint32_t j=0; j<batch_count; ++j) {
        auto* start = bins + j*slots;
        for (uint32_t t=used[j]; t<slots; ++t) start[t] = {};
        noc_async_write(reinterpret_cast<uint32_t>(start), get_noc_addr(j, placement),
                        slots * sizeof(BucketSlice));
    }
    packet[3] = 1;
    break;
}
#endif
"""
