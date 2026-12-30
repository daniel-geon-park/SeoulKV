"""Advance independent leaf buckets together, with ordered FP32 reductions per centroid."""

from dataclasses import dataclass

from . import kmeans, leaf_reduce, leaf_routes, leaf_scoring
from .dm import allocate, launch, repeat_rounds
from . import tiling, leaf_schedule
from .tiling import TILE_OPERANDS

# The bounded update keeps two uint16 arrays of this many rows in L1.
MAX_NATIVE_ROWS = 8192

UPDATE = (
    leaf_reduce.DATAFLOW
    + r"""
// Each data mover owns one block of 32 centroids within a bucket.
constexpr uint32_t width = 32, batch_rows = 16;
const auto x = TensorAccessor(keys_args, LEAF_ARG(BUILD_RT_KEY_BASE), 2*SKV4_DIM);
const auto owner_routes = TensorAccessor(routes_args, LEAF_ARG(BUILD_RT_ROUTE_BASE), 64);
const auto tiled = TensorAccessor(tiles_args, LEAF_ARG(BUILD_RT_TILE_BASE), 2048);
const auto dst = TensorAccessor(output_args, LEAF_ARG(BUILD_RT_OUT_BASE), 2*SKV4_DIM);
const uint32_t n = LEAF_ARG(BUILD_RT_ROWS);
auto send = [&](uint32_t word, const tt_l1_ptr uint32_t* members = nullptr) {
    cb_reserve_back(tag_cb, 1);
    auto tag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(tag_cb));
    tag[0] = word;
    if (word & quartet_end) {
        // The original optimized RISC code rounded 1/m once, then
        // multiplied every coordinate by that FP32 reciprocal.
        for (uint32_t i = 0; i < 4; ++i) {
            FloatWord scale;
            const uint32_t m = members[i];
            scale.f = m ? 1.f / float(m) : 0.f;
            tag[1+i] = scale.u;
        }
    }
    cb_push_back(tag_cb, 1);
};
// The same queue carries a scatter terminator, then a rescale header.
// Every stream, even an idle writer, must participate in both phases.
auto empty_stream = [&]() {
    send(0);
    send(0);
};
if (!n) { empty_stream(); return; }
const uint32_t shards = LEAF_ARG(BUILD_RT_SHARDS);
const uint32_t first = LEAF_ARG(BUILD_RT_CFIRST);
const uint32_t key_row = LEAF_ARG(BUILD_RT_KEY_ROW);
const uint32_t center_row = LEAF_ARG(BUILD_RT_CENTER_ROW);
const uint32_t route_page = LEAF_ARG(BUILD_RT_ROUTE_PAGE);
const uint32_t tile_addr = get_write_ptr(BUILD_SCRATCH);
auto counts = reinterpret_cast<tt_l1_ptr uint32_t*>(tile_addr);
const uint32_t row_addr = reinterpret_cast<uint32_t>(counts + width);
auto owners = reinterpret_cast<tt_l1_ptr uint16_t*>(row_addr);
auto links = owners + n;
const uint32_t route_addr = row_addr + ((4*n+63)/64)*64;
const auto packets = reinterpret_cast<const volatile tt_l1_ptr LeafRoute*>(route_addr);
const uint32_t blocks = (n+31)/32;
const uint32_t stride = LEAF_ARG(BUILD_RT_GROUPS);
uint32_t dirty = 0;
for (uint32_t b = 0; b < blocks; b += batch_rows) {
    const uint32_t end = b+batch_rows < blocks ? b+batch_rows : blocks;
    for (uint32_t j = b; j < end; ++j)
        noc_async_read(owner_routes.get_noc_addr(route_page + j*stride + first/width), route_addr + j*64, 64);
    noc_async_read_barrier();
    for (uint32_t j = b; j < end; ++j) dirty |= packets[j].dirty;
}
if (!dirty) { empty_stream(); return; }

// Only this owner's rows enter the linked lists. Walk them backwards so
// prepending preserves FP32 summation order, including uneven shard cuts.
uint32_t heads[8], loc[8];
for (uint32_t g = 0; g < 8; ++g) heads[g] = n;
for (uint32_t c = 0; c < width; ++c) counts[c] = 0;
uint32_t shard = shards-1, start = n*shard/shards, seen = 0;
for (uint32_t b = blocks; b > 0;) {
    const auto& page = packets[--b];
    for (uint32_t bits = page.members; bits; bits &= bits-1) {
        const uint32_t lane = 31 - __builtin_ctz(bits);
        const uint32_t c = page.local_id[lane];
        if (!(dirty & (1u << c))) continue;
        const uint32_t r = b*32 + lane;
        while (r < start) {
            start = n*(--shard)/shards;
            seen = 0;
        }
        ++counts[c];
        owners[r] = valid_row | (c & 3) | ((seen & (1u << c)) ? 0 : shard_end);
        seen |= 1u << c;
        links[r] = heads[c/4];
        heads[c/4] = r;
    }
}
uint32_t groups = 0;
for (uint32_t g = 0; g < 8; ++g) {
    uint32_t r = heads[g];
    if (r == n) continue;
    loc[g] = groups++;
    while (r < n) {
        uint32_t word = 0;
        cb_reserve_back(input_cb, 1);
        const uint32_t ptr = get_write_ptr(input_cb);
        for (uint32_t i = 0; i < 4 && r < n; ++i) {
            noc_async_read(x.get_noc_addr(key_row + r), ptr+i*512, 2*SKV4_DIM);
            word |= owners[r] << (4*i);
            r = links[r];
        }
        noc_async_read_barrier();
        cb_push_back(input_cb, 1);
        if (r == n) send(word | quartet_end, counts + 4*g);
        else send(word);
    }
}
send(0);
if (!groups) { send(0); return; }
// Every group yields two tiles, means then ordered norms.
cb_wait_front(sum_cb, 2*groups);
cb_reserve_back(tag_cb, 1);
auto scales = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(tag_cb));
const bool pack_tiles = LEAF_ARG(BUILD_RT_TILE_BASE) != 0;
scales[0] = groups | (pack_tiles ? rebuild_tiles : 0);
cb_reserve_back(mean_cb, groups);
const uint32_t means = get_write_ptr(mean_cb);
const uint32_t sums = get_read_ptr(sum_cb);
for (uint32_t group = 0; group < groups; ++group) {
    // Copy all four means as raw bits to the UInt32 UNPACK stream.
    noc_async_read(get_noc_addr(sums + group*8192), means + group*4096, 4096);
    const auto norms = reinterpret_cast<const volatile tt_l1_ptr float*>(
        sums + group*8192 + 4096);
    for (uint32_t f = 0; f < 4; ++f) {
        FloatWord inv;
        inv.f = invnorm(norms[16*f], 1e-12f);
        scales[1 + 4*group+f] = inv.u;
    }
}
noc_async_read_barrier();
cb_push_back(mean_cb, groups);
cb_push_back(tag_cb, 1);
cb_wait_front(out_cb, groups);
// One SFPU face is already one packed 512-byte BF16 row. Rebuild the
// tile block from live rows and unchanged rows without scalar face edits.
const uint32_t packed = get_read_ptr(out_cb);
if (pack_tiles) cb_reserve_back(rows_cb, SKV4_TILES);
for (uint32_t c = 0; c < width; ++c) {
    uint64_t src;
    if (counts[c]) {
        const uint32_t addr = packed + (loc[c/4]*4 + c%4)*512;
        noc_async_write(addr, dst.get_noc_addr(center_row + first + c), 2*SKV4_DIM);
        src = get_noc_addr(addr);
    } else {
        src = dst.get_noc_addr(center_row + first + c);
    }
    if (pack_tiles) noc_async_read(src, get_write_ptr(rows_cb) + c*2*SKV4_DIM, 2*SKV4_DIM);
}
if (pack_tiles) {
    noc_async_read_barrier();
    cb_push_back(rows_cb, SKV4_TILES);
}
noc_async_write_barrier();
cb_pop_front(out_cb, groups);
if (pack_tiles) {
    cb_wait_front(tiles_cb, SKV4_TILES);
    for (uint32_t t = 0; t < SKV4_TILES; ++t)
        noc_async_write(get_read_ptr(tiles_cb)+t*2048, tiled.get_noc_addr((center_row + first) / 32 * SKV4_TILES + t), 2048);
    noc_async_write_barrier();
    cb_pop_front(tiles_cb, SKV4_TILES);
}
cb_pop_front(sum_cb, 2*groups);
"""
)


@dataclass
class Bucket:
    offset: int
    leaf: int
    size: int
    leaves: int
    keys: object
    centers: object
    labels: object = None
    key_tiles: object = None
    track_changes: bool = False
    center_tiles: object = None
    tiled: bool = False
    routes: object = None
    routed_labels: object = None
    key_row: int = 0
    center_row: int = 0
    route_page: int = 0

    @property
    def padded_leaves(self):
        return (self.leaves + 31) // 32 * 32


def _tiles(tt, device, source):
    return tt.allocate_tensor_on_device(
        source.shape, tt.bfloat16, tt.TILE_LAYOUT, device, tt.DRAM_MEMORY_CONFIG
    )


def _buffers(tt, device, size, leaves, head_dim=256):
    keys = allocate(tt, device, size, head_dim, tt.bfloat16)
    centers = allocate(tt, device, (leaves + 31) // 32 * 32, head_dim, tt.bfloat16)
    return dict(
        keys=keys,
        centers=centers,
        labels=allocate(tt, device, size, 16, tt.uint32),
        routes=leaf_routes.workspace(tt, device, size, leaves)
        if size <= MAX_NATIVE_ROWS
        else None,
        key_tiles=_tiles(tt, device, keys) if size <= MAX_NATIVE_ROWS else None,
        center_tiles=_tiles(tt, device, centers) if size <= MAX_NATIVE_ROWS else None,
    )


def arena(tt, device, head_dim=256, *, direct=False):
    """The fixed schedule reads the partition in place, keeping just its tiles."""
    rows = leaf_schedule.KEYS * 32
    key_rows = {} if direct else dict(keys=allocate(tt, device, rows, head_dim, tt.bfloat16))
    key_tiles = tt.allocate_tensor_on_device(
        tt.Shape((rows, head_dim)), tt.bfloat16, tt.TILE_LAYOUT, device, tt.DRAM_MEMORY_CONFIG
    )
    centers = allocate(tt, device, leaf_schedule.CENTERS * 32, head_dim, tt.bfloat16)
    return dict(
        **key_rows,
        centers=centers,
        key_tiles=key_tiles,
        center_tiles=_tiles(tt, device, centers),
        labels=allocate(tt, device, rows, 16, tt.uint32),
        routes=allocate(tt, device, leaf_schedule.ROUTES, 16, tt.uint32),
    )


def _capacity(n):
    """Round up to a quarter of the next power of two, capped at 50% slack."""
    quantum = 1 << max(0, (n - 1).bit_length() - 2)
    return (n + quantum - 1) // quantum * quantum


def workspace(tt, device, slices, batch_size, *, pool=None, head_dim=256):
    """Reuse slots after the emission fence, including across heads of one build."""
    slots = []
    for i in range(min(batch_size, len(slices))):
        column = slices[i::batch_size]
        rows = max(s[2] for s in column)
        leaves = max(s[3] for s in column)
        # Oversized buckets use a fallback that infers live rows from shape.
        if rows > MAX_NATIVE_ROWS:
            slots.append(None)
        elif pool is None:
            slots.append(_buffers(tt, device, rows, leaves, head_dim))
        else:
            old_rows, old_leaves, buffers = pool.get(i, (0, 0, None))
            if rows > old_rows or leaves > old_leaves:
                rows = max(old_rows, _capacity(rows))
                leaves = max(old_leaves, _capacity(leaves))
                buffers = _buffers(tt, device, rows, leaves, head_dim)
                pool[i] = (rows, leaves, buffers)
            slots.append(buffers)
    return slots


def update_batch(tt, device, buckets, *, defer_sync=False):
    # Large buckets already use synchronous, chunked assignment. Bound
    # the per-RISC row lists to the same size and use the ordered two-pass
    # reduction for those buckets, which have no persistent center tiles.
    native = []
    for bucket in buckets:
        if bucket.size > MAX_NATIVE_ROWS:
            bucket.centers = kmeans.update(
                tt,
                device,
                bucket.keys,
                bucket.labels,
                bucket.centers,
                live=bucket.leaves,
                epsilon=1e-12,
            )
        else:
            native.append(bucket)
    if not native:
        return []
    buckets = native
    grid = device.compute_with_storage_grid_size()
    capacity = grid.x * grid.y
    work = []
    sources = []
    for bucket in buckets:
        routes = bucket.routes if bucket.routed_labels is bucket.labels else None
        if routes is None:
            if defer_sync:
                raise ValueError(
                    "deferred update requires assignment and its live routing buffer"
                )
            routes = leaf_routes.from_labels(tt, device, bucket)
        sources.append(routes)
        padded = bucket.padded_leaves
        shards = min(capacity, (bucket.size + 255) // 256)
        job = dict(
            key_base=bucket.keys.buffer_address(),
            route_base=routes.buffer_address(),
            tile_base=bucket.center_tiles.buffer_address()
            if bucket.center_tiles is not None
            else 0,
            out_base=bucket.centers.buffer_address(),
            rows=bucket.size,
            shards=shards,
            cfirst=0,
            groups=padded // 32,
            key_row=bucket.key_row,
            center_row=bucket.center_row,
            route_page=bucket.route_page,
        )
        work.extend(dict(job, cfirst=first) for first in range(0, padded, 32))
    first = buckets[0]
    dim = int(first.keys.shape[-1])
    # All tensors have identical interleaved page layouts for a given operand.
    # The per-worker addresses select the actual bucket. Keep ALL owners alive
    # until every wave finishes, including outputs from earlier waves.
    witnesses = dict(
        keys=first.keys,
        routes=sources[0],
        tiles=next(
            (b.center_tiles for b in buckets if b.center_tiles is not None),
            first.centers,
        ),
        output=first.centers,
    )
    programs = []
    for start in range(0, len(work), 2 * capacity):
        wave = work[start : start + 2 * capacity]
        readers, writers = wave[:capacity], wave[capacity:]
        if writers:
            # Each processor owns complete, disjoint 32-centroid output tiles.
            # Both keep the original per-centroid FP32 summation order.
            idle = dict(readers[0], rows=0)
            writers += [idle] * (len(readers) - len(writers))
        program = launch(
            tt,
            device,
            UPDATE,
            witnesses,
            head_dim=dim,
            pages=dict(keys=2 * dim, routes=64, tiles=2048, output=2 * dim),
            scalars={},
            jobs=readers,
            writer_jobs=writers or None,
            defer_sync=defer_sync,
            preamble=leaf_routes.HEADER,
            compute=leaf_reduce.compute(bool(writers)),
            compute_cbs=leaf_reduce.buffers(tt, bool(writers), dim),
            # Counts, two uint16 row lists, and one
            # 64-byte membership page per block of 32 keys.
            scratch=128
            + max(64 * ((j["rows"] + 15) // 16 + (j["rows"] + 31) // 32) for j in wave),
        )

        programs.append((list(witnesses.values()), program))
    return programs


COPY_ROWS = r"""
constexpr uint32_t row_bytes = 2*SKV4_DIM, depth = 16;
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t offset = LEAF_ARG(BUILD_RT_OFFSET);
const uint32_t key_row = LEAF_ARG(BUILD_RT_KEY_ROW);
const auto dst = TensorAccessor(output_args, LEAF_ARG(BUILD_RT_DEST), row_bytes);
const auto ids = TensorAccessor(label_rows_args, LEAF_ARG(BUILD_RT_LABEL_BASE), 64);
const uint32_t init = base + depth * row_bytes;
auto old = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(init);
for (uint32_t w = 0; w < 16; ++w) old[w] = 0;
// Every assigned centroid must be dirty on the first Lloyd update.
old[0] = 0xffffffffu;
const uint32_t last = LEAF_ARG(BUILD_RT_LAST);
for (uint32_t row = LEAF_ARG(BUILD_RT_FIRST); row < last; row += depth) {
    const uint32_t count = last-row < depth ? last-row : depth;
    for (uint32_t i = 0; i < count; ++i)
        noc_async_read(keys.get_noc_addr(offset+row+i), base+i*row_bytes, row_bytes);
    noc_async_read_barrier();
    for (uint32_t i = 0; i < count; ++i) {
        noc_async_write(base+i*row_bytes, dst.get_noc_addr(key_row+row+i), row_bytes);
        noc_async_write(init, ids.get_noc_addr(key_row+row+i), 64);
    }
    noc_async_write_barrier();
}
"""


def row_ranges(device, sizes):
    """Partition nonempty buckets into contiguous ranges that fit one worker grid."""
    grid = device.compute_with_storage_grid_size()
    slots = max(1, grid.x * grid.y - len(sizes) + 1)
    chunk = (sum(sizes) + slots - 1) // slots
    for bucket, size in enumerate(sizes):
        for first in range(0, size, chunk):
            yield bucket, first, min(first + chunk, size)


def score_ranges(buckets, workers, *, top_one):
    """Balance key tiles by a weight derived from the centroid span."""
    if len(buckets) > workers:
        raise ValueError("each leaf bucket requires at least one worker")
    if not buckets:
        return

    # Retain the validated schedule while moving selection into Dst.
    # These are relative scheduling weights, not BRISC comparison counts.
    costs = []
    for bucket in buckets:
        groups, tail = divmod(bucket.leaves, 128 if top_one else 64)
        width = 16 if top_one else 32
        cost = width * groups + min(width, tail) + 10
        costs.append(((bucket.size + 31) // 32, cost))

    # Find the smallest per-worker budget that fits the grid. At a given
    # budget each worker can take at most budget // cost rows of tiles.
    low = max(cost for _, cost in costs)
    high = max(rows * cost for rows, cost in costs)
    while low < high:
        limit = (low + high) // 2
        needed = sum(1 + (rows - 1) // (limit // cost) for rows, cost in costs)
        if needed <= workers:
            high = limit
        else:
            low = limit + 1

    for i, (rows, cost) in enumerate(costs):
        parts = 1 + (rows - 1) // (low // cost)
        for part in range(parts):
            yield i, rows * part // parts, rows * (part + 1) // parts


def extract_keys(tt, device, bucketed, buckets, *, defer_sync=False):
    dim = int(bucketed.shape[-1])
    sizes = [b.size for b in buckets]
    work = [
        dict(
            first=first,
            last=last,
            label_base=buckets[i].labels.buffer_address(),
            offset=buckets[i].offset,
            dest=buckets[i].keys.buffer_address(),
            key_row=buckets[i].key_row,
        )
        for i, first, last in row_ranges(device, sizes)
    ]
    launch(
        tt,
        device,
        COPY_ROWS,
        dict(keys=bucketed, output=buckets[0].keys, label_rows=buckets[0].labels),
        head_dim=dim,
        pages=dict(keys=2 * dim, output=2 * dim, label_rows=64),
        scalars={},
        jobs=work,
        scratch=16 * 512 + 64,
        defer_sync=defer_sync,
    )


def tile_operands(tt, device, buckets, *, defer_sync=False):
    dim = int(buckets[0].keys.shape[-1])
    operands = []

    for bucket in buckets:
        if bucket.tiled:
            continue
        if bucket.key_tiles is None:
            bucket.key_tiles = _tiles(tt, device, bucket.keys)
            bucket.center_tiles = _tiles(tt, device, bucket.centers)
        # Tensor capacity can exceed the live range in a reused slot.
        operands.append((bucket.keys, bucket.key_tiles, bucket.size, bucket.key_row))
        operands.append(
            (
                bucket.centers,
                bucket.center_tiles,
                bucket.padded_leaves,
                bucket.center_row,
            )
        )
        bucket.tiled = True
    # Two operands per bucket may exceed the grid on smaller test devices.
    grid = device.compute_with_storage_grid_size()
    workers = grid.x * grid.y
    for start in range(0, len(operands), workers):
        wave = operands[start : start + workers]
        jobs = [
            dict(
                first=first,
                last=last,
                src=wave[i][0].buffer_address(),
                dst=wave[i][1].buffer_address(),
                rows_count=wave[i][2],
                row_base=wave[i][3],
            )
            for i, first, last in row_ranges(
                device, [(n + 31) // 32 for _, _, n, _ in wave]
            )
        ]
        launch(
            tt,
            device,
            TILE_OPERANDS,
            dict(rows=wave[0][0], tiles=wave[0][1]),
            head_dim=dim,
            pages=dict(rows=2 * dim, tiles=2048),
            scalars={},
            jobs=jobs,
            writer_jobs=jobs,
            scratch=64,
            compute=tiling.COMPUTE,
            compute_cbs=tiling.buffers(tt, dim),
            compute_uses_jobs=True,
            defer_sync=defer_sync,
        )


def assign_batch(tt, device, buckets, *, refining=False, defer_sync=False, head_dim=256):
    """Score independent leaf buckets and select labels in worker-local SRAM."""
    native = []
    for bucket in buckets:
        if bucket.size > MAX_NATIVE_ROWS:
            # Keep the tiled key workspace bounded for an unusually skewed bucket.
            bucket.labels = kmeans.assign(
                tt, device, bucket.keys, bucket.centers, live=bucket.leaves
            )
        else:
            native.append(bucket)
    if not native:
        return
    tile_operands(tt, device, native, defer_sync=defer_sync)
    groups = []
    for bucket in native:
        bucket.track_changes = refining and bucket.labels is not None
        if bucket.labels is None:
            bucket.labels = allocate(tt, device, bucket.size, 16, tt.uint32)
        if refining and bucket.routes is None:
            bucket.routes = leaf_routes.workspace(
                tt, device, bucket.size, bucket.leaves
            )
        bucket.routed_labels = bucket.labels if refining else None
        groups.append(
            leaf_scoring.ScoreGroup(
                bucket.key_tiles,
                bucket.center_tiles,
                bucket.labels,
                bucket.size,
                bucket.leaves,
                bucket.track_changes,
                bucket.routes if refining else None,
                bucket.key_row,
                bucket.center_row,
                bucket.route_page,
                head_dim=head_dim,
            )
        )
    grid = device.compute_with_storage_grid_size()
    ranges = score_ranges(native, grid.x * grid.y, top_one=refining)
    return leaf_scoring.score(
        tt, device, groups, ranges, top_one=refining, defer_sync=defer_sync
    )


GATHER_BUCKETS = (
    r"""
const auto source = TensorAccessor(keys_args, LEAF_ARG(BUILD_RT_KEY_BASE), 2*SKV4_DIM);
const auto dest = TensorAccessor(centroids_args, LEAF_ARG(BUILD_RT_CENT_BASE), 2*SKV4_DIM);
"""
    + kmeans.GATHER_ROWS
)


def gather_seeds(tt, device, initial, buckets, *, defer_sync=False):
    dim = int(buckets[0].keys.shape[-1])
    jobs = [
        dict(
            first=first,
            last=last,
            live=buckets[i].leaves,
            id_offset=buckets[i].leaf,
            key_base=buckets[i].keys.buffer_address(),
            cent_base=buckets[i].centers.buffer_address(),
            key_row=buckets[i].key_row,
            center_row=buckets[i].center_row,
        )
        for i, first, last in row_ranges(device, [b.padded_leaves for b in buckets])
    ]
    launch(
        tt,
        device,
        GATHER_BUCKETS,
        dict(keys=buckets[0].keys, indices=initial, centroids=buckets[0].centers),
        head_dim=dim,
        pages=dict(keys=2 * dim, indices=64, centroids=2 * dim),
        scalars={},
        jobs=jobs,
        scratch=kmeans.gather_scratch(dim),
        defer_sync=defer_sync,
    )


def fit(tt, device, bucketed, initial, slices, *, slots, iterations, defer_sync=False, head_dim=256):
    buckets = [
        Bucket(*s, **(slots[i] or _buffers(tt, device, s[2], s[3], head_dim)))
        for i, s in enumerate(slices)
    ]
    active = [b for b in buckets if b.size >= b.leaves]
    # Large buckets allocate new labels on each pass. Only the bounded path
    # retains every address through the final spill assignment and emission.
    queued = all(b.size <= MAX_NATIVE_ROWS for b in buckets)
    try:
        # COPY initializes the previous winners too. One in-order queue
        # guarantees COPY -> GATHER -> tiling, with every address retained
        # through the emission fence (or the exception drain below).
        extract_keys(tt, device, bucketed, buckets, defer_sync=queued)
        gather_seeds(tt, device, initial, buckets, defer_sync=queued)
        if active and iterations:
            for _ in range(iterations):
                assignment = assign_batch(
                    tt, device, active, refining=True, defer_sync=queued, head_dim=head_dim
                )
                updates = update_batch(tt, device, active, defer_sync=queued)
                if queued:
                    repeat_rounds(
                        tt,
                        device,
                        [assignment, *updates],
                        iterations - 1,
                        defer_sync=True,
                    )
                    break
        assign_batch(tt, device, buckets, defer_sync=queued, head_dim=head_dim)
    except BaseException:
        if queued:
            tt.synchronize_device(device)
        raise
    if queued and not defer_sync:
        tt.synchronize_device(device)
    return buckets
