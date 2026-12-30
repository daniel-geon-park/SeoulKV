"""Address each 32-center owner's rows while the winner IDs are still local."""

from .dm import allocate, launch


def workspace(tt, device, rows, leaves):
    return allocate(tt, device, ((rows + 31) // 32) * ((leaves + 31) // 32), 16, tt.uint32)


# One page per (32 keys, 32 centers). The member bits run backwards so
# ctz visits rows in descending order, even on cores without hardware clz.
# Read local_id[r] only for a set bit. The remaining bytes are scratch.
HEADER = r"""
struct alignas(64) LeafRoute {
    uint32_t members;
    uint32_t dirty;
    uint8_t local_id[32];
    // On the last key tile of a top-1 shard, group zero carries this
    // shard's cumulative change flag. It fits in the existing 64 B page.
    uint32_t moved;
};
static_assert(sizeof(LeafRoute) == 64);

inline void clear_routes(volatile tt_l1_ptr LeafRoute* routes, uint32_t groups, bool track) {
    for (uint32_t g = 0; g < groups; ++g) {
        routes[g].members = 0;
        routes[g].dirty = track ? 0 : ~0u;
    }
}

inline void route_one(volatile tt_l1_ptr LeafRoute* routes, uint32_t groups,
                      uint32_t r, uint32_t next, uint32_t old, bool track) {
    auto& page = routes[next/32];
    page.members = page.members | (1u << (31-r));
    page.local_id[r] = next % 32;
    if (track && next != old) {
        page.dirty = page.dirty | (1u << (next%32));
        if (old/32 < groups) {
            auto& prior = routes[old/32];
            prior.dirty = prior.dirty | (1u << (old%32));
        }
    }
}

inline void route_rows(uint32_t scratch, uint32_t groups, uint32_t count,
                       bool track, const volatile tt_l1_ptr uint32_t* lab) {
    auto routes = reinterpret_cast<volatile tt_l1_ptr LeafRoute*>(scratch);
    clear_routes(routes, groups, track);
    for (uint32_t r = 0; r < count; ++r)
        route_one(routes, groups, r, lab[16*r], lab[16*r+2], track);
}
"""

# Standalone update checks supply labels without running the matrix scorer.
# Keep this adapter outside the production assignment/update loop.
FROM_LABELS = r"""
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t n = get_arg_val<uint32_t>(BUILD_RT_ROWS);
const uint32_t groups = get_arg_val<uint32_t>(BUILD_RT_GROUPS);
auto lab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
for (uint32_t b = get_arg_val<uint32_t>(BUILD_RT_FIRST); b < get_arg_val<uint32_t>(BUILD_RT_LAST); ++b) {
    const uint32_t count = n-b*32 < 32 ? n-b*32 : 32;
    for (uint32_t r = 0; r < count; ++r)
        noc_async_read(labels.get_noc_addr(b*32+r), base+r*64, 64);
    noc_async_read_barrier();
    route_rows(base+2048, groups, count, get_arg_val<uint32_t>(BUILD_RT_TRACK), lab);
    for (uint32_t g = 0; g < groups; ++g)
        noc_async_write(base+2048+g*64, routes.get_noc_addr(b*groups+g), 64);
    noc_async_write_barrier();
}
"""


def from_labels(tt, device, bucket):
    groups = bucket.padded_leaves // 32
    blocks = (bucket.size + 31) // 32
    grid = device.compute_with_storage_grid_size()
    workers = min(grid.x * grid.y, blocks)
    routes = workspace(tt, device, bucket.size, bucket.leaves)
    launch(
        tt, device, FROM_LABELS,
        dict(labels=bucket.labels, routes=routes),
        pages=dict(labels=64, routes=64),
        scalars={},
        jobs=[
            dict(
                rows=bucket.size, groups=groups, track=int(bucket.track_changes),
                first=blocks*w//workers, last=blocks*(w+1)//workers,
            )
            for w in range(workers)
        ],
        scratch=2048 + groups * 64,
        preamble=HEADER,
    )
    return routes
