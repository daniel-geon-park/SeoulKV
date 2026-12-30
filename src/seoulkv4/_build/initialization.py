"""Device seed schedules for coarse and bucket-local spherical Lloyd."""

from .dm import allocate, dataflow_program, submit
from .planner import TOPK

# State lives in the circular buffer. Keep the RNG and STL selection arrays
# off the small dataflow RISC stack.
SEED_TYPES = (
    TOPK
    + r"""
struct SeedRng {
    uint32_t state[624], next;
    void reset(uint32_t seed) {
        state[0] = seed;
        for (uint32_t i = 1; i < 624; ++i)
            state[i] = 1812433253u * (state[i-1] ^ (state[i-1] >> 30)) + i;
        next = 624;
    }
    void twist() {
        // Keep the in-place MT19937 recurrence. In the second range the
        // offset word has already been updated, including state[0] at wrap.
        auto mix = [](uint32_t high, uint32_t low, uint32_t offset) {
            const uint32_t y = (high & 0x80000000u) | (low & 0x7fffffffu);
            return offset ^ (y >> 1) ^ ((0u - (low & 1u)) & 0x9908b0dfu);
        };
        #pragma GCC unroll 4
        for (uint32_t i = 0; i < 227; ++i)
            state[i] = mix(state[i], state[i+1], state[i+397]);
        #pragma GCC unroll 4
        for (uint32_t i = 227; i < 623; ++i)
            state[i] = mix(state[i], state[i+1], state[i-227]);
        state[623] = mix(state[623], state[0], state[396]);
        next = 0;
    }
    // Skip previous batches without tempering unused values. Each worker
    // starts from exactly the serial MT state, including padded draws.
    void discard(uint32_t n) {
        while (n > 624-next) {
            n -= 624-next;
            twist();
        }
        next += n;
    }
    uint32_t draw() {
        if (next == 624) twist();
        uint32_t y = state[next++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        return y ^ (y >> 18);
    }
};

struct Priority { uint32_t value, row; };
struct RandomRows {
    using iterator_category = std::input_iterator_tag;
    using value_type = Priority;
    using difference_type = int32_t;
    using pointer = const Priority*;
    using reference = Priority;
    SeedRng* rng;
    uint32_t pos, valid, end;
    Priority current;
    void load() {
        uint32_t bits = rng->draw() & 0xffffffu;
        current = {pos < valid ? bits : 0xffffffffu, pos};
    }
    Priority operator*() const { return current; }
    RandomRows& operator++() {
        if (++pos < end) load();
        return *this;
    }
    bool operator!=(const RandomRows& b) const { return pos != b.pos; }
    bool operator==(const RandomRows& b) const { return pos == b.pos; }
};
"""
)

# The first two 64B packets stage permutation pages, the third is the append
# buffer. Short prefixes of large permutations use only swap history.
# Larger shuffles can use a paged GDDR permutation. Consumed positions
# never need updating once their selected rows have been emitted.
COMMON = r"""
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
auto page = reinterpret_cast<uint32_t*>(base);
auto selected = page + 32;
auto primary = reinterpret_cast<SeedRng*>(base + 192);
auto fallback = primary + 1;
auto ends = reinterpret_cast<uint32_t*>(base + 5248);
auto storage = reinterpret_cast<uint32_t*>(base + 6400);
constexpr uint32_t capacity = 32768;
const uint32_t seed = get_arg_val<uint32_t>(BUILD_RT_SEED);
uint32_t written = 0;
uint32_t pending = 0;
auto flush = [&]() {
    // Two adjacent seed jobs can share an output page. Only write this
    // worker's aligned subrange, never its neighbor's prefix or suffix.
    const uint32_t offset = 4 * (pending%16);
    noc_async_write(base + 128 + offset, indices.get_noc_addr(pending/16) + offset,
                    4 * (written-pending));
    noc_async_write_barrier();
    pending = written;
};
auto append = [&](uint32_t row) {
    selected[written % 16] = row;
    if ((++written % 16) == 0) flush();
};
auto shuffle = [&](uint32_t n, uint32_t k, uint32_t local_seed) {
    if (n < k) {
        for (uint32_t i = 0; i < k; ++i) append(i % n);
        return;
    }
    fallback->reset(local_seed);
    if (k <= 128 && n > capacity) {
        // randperm consumes positions in increasing order. Undo the earlier
        // swaps to recover the original row at j. Before undoing swap t the
        // position is always > t, so only its partner can match.
        for (uint32_t i = 0; i < k; ++i) {
            uint32_t row = i + fallback->draw() % (n-i);
            storage[i] = row;
            for (uint32_t t = i; t > 0; --t)
                if (storage[t-1] == row) row = t-1;
            append(row);
        }
        return;
    }
    if (n <= capacity) {
        for (uint32_t i = 0; i < n; ++i) storage[i] = i;
        for (uint32_t i = 0; i < k; ++i) {
            uint32_t j = i + fallback->draw() % (n-i);
            append(storage[j]);
            storage[j] = storage[i];
        }
        return;
    }
    for (uint32_t i = 0; i < n; i += 16) {
        for (uint32_t a = 0; a < 16; ++a) page[a] = i+a;
        noc_async_write(base, scratch_perm.get_noc_addr(i/16), 64);
        noc_async_write_barrier();
    }
    for (uint32_t i = 0; i < k; ++i) {
        uint32_t j = i + fallback->draw() % (n-i);
        noc_async_read(scratch_perm.get_noc_addr(i/16), base, 64);
        noc_async_read(scratch_perm.get_noc_addr(j/16), base+64, 64);
        noc_async_read_barrier();
        append(page[16+j%16]);
        page[16+j%16] = page[i%16];
        noc_async_write(base+64, scratch_perm.get_noc_addr(j/16), 64);
        noc_async_write_barrier();
    }
};
"""

FINISH = r"""
if (pending < written && written == get_arg_val<uint32_t>(BUILD_RT_LEAVES)) {
    while (written % 16) append(0);
}
if (pending < written) flush();
"""

COARSE = (
    COMMON
    + r"""
shuffle(get_arg_val<uint32_t>(BUILD_RT_KEYS), get_arg_val<uint32_t>(BUILD_RT_LEAVES), seed);
"""
    + FINISH
)

LOCAL = (
    COMMON
    + r"""
const uint32_t buckets = get_arg_val<uint32_t>(BUILD_RT_BUCKETS);
noc_async_read(schedule.get_noc_addr(0), base+5248,
               get_compile_time_arg_val(BUILD_CT_SCHEDULE_BYTES));
noc_async_read_barrier();
auto size = [&](uint32_t i, uint32_t field) {
    return ends[16+2*i+field] - (i ? ends[14+2*i+field] : 0u);
};
const uint32_t first_bucket = get_arg_val<uint32_t>(BUILD_RT_FIRST);
const uint32_t last_bucket = get_arg_val<uint32_t>(BUILD_RT_LAST);
written = pending = first_bucket ? ends[15+2*first_bucket] : 0;
primary->reset(seed + 0x48494552u);
auto rows = reinterpret_cast<Priority*>(storage);
auto before = [](const Priority& a, const Priority& b) { return a.value < b.value; };
for (uint32_t start = 0; start < last_bucket; start += 16) {
    uint32_t stop = std::min<uint32_t>(start + 16, buckets);
    uint32_t max_n = 0, max_l = 0;
    for (uint32_t i = start; i < stop; ++i) {
        max_n = std::max(max_n, size(i,0));
        max_l = std::max(max_l, size(i,1));
    }
    if (!max_n) continue;
    bool separate = uint64_t(stop-start) * max_n * max_l > (16u << 20) || max_l > max_n;
    // Each worker recovers the exact primary position, including draws for
    // padded rows in its first partial batch. Fallback consumes none.
    const uint32_t first_live = std::min(stop, std::max(start, first_bucket));
    if (!separate) primary->discard((first_live-start)*max_n);
    for (uint32_t i = first_live; i < std::min(stop, last_bucket); ++i) {
        uint32_t n = size(i,0), k = size(i,1);
        if (separate) {
            if (n) shuffle(n, k, seed + 0x48494552u + i);
            continue;
        }
        RandomRows first{primary,0,n,max_n,{}}, last{primary,max_n,n,max_n,{}};
        first.load();
        if (max_n <= capacity) {
            for (uint32_t r = 0; r < max_n; ++r, ++first) rows[r] = *first;
            ordered_topk(rows, max_n, max_l, before);
        } else {
            // The 2^24 product limit implies k*64 <= max_n here, exactly
            // the reference's partial_sort branch. Stream through a bounded heap.
            std::partial_sort_copy(first, last, rows, rows+max_l, before);
        }
        for (uint32_t r = 0; r < k; ++r) append(rows[r < n ? r : 0].row);
    }
}
"""
    + FINISH
)


def seed_workers(device, plan):
    """Reserve one worker per 16-bucket batch when shuffles fit private L1."""
    if plan.max_rows > 32768:
        return 1
    previous = 0
    for end, _ in plan.ends:
        if end - previous > 32768:
            # A paged fallback shuffle uses the single shared permutation.
            return 1
        previous = end
    grid = device.compute_with_storage_grid_size()
    return min(
        ((plan.bucket_count or len(plan.ends)) + 15) // 16, max(1, grid.x * grid.y - 1)
    )


def seed_program(
    tt, device, *, keys, leaves, seed, plan=None, worker_offset=0, layer_workers=None
):
    ids = allocate(tt, device, (leaves + 15) // 16, 16, tt.uint32)
    # Only long shuffles with more than 128 draws use the GDDR table.
    perm_rows = (keys + 15) // 16 if keys > 32768 and leaves > 128 else 1
    permutation = allocate(tt, device, perm_rows, 16, tt.uint32)
    tensors = dict(indices=ids, scratch_perm=permutation)
    pages = dict(indices=64, scratch_perm=64)
    # Torch's CPU MT19937 initializes its state from the seed's low word.
    job = dict(seed=seed & 0xFFFFFFFF, leaves=leaves)
    scalars = {}
    if plan is None:
        jobs = [dict(job, keys=keys)]
        body = COARSE
    else:
        tensors["schedule"] = plan.tensor
        pages["schedule"] = scalars["schedule_bytes"] = int(plan.tensor.shape[1]) * 4
        buckets = plan.bucket_count or len(plan.ends)
        workers = layer_workers or seed_workers(device, plan)
        unit = 1 if layer_workers else 16
        batches = (buckets + unit - 1) // unit
        jobs = [
            dict(
                job,
                buckets=buckets,
                first=unit * (i * batches // workers),
                last=min(buckets, unit * ((i + 1) * batches // workers)),
            )
            for i in range(workers)
        ]
        body = LOCAL
    program = dataflow_program(
        tt,
        device,
        body,
        tensors,
        pages=pages,
        scalars=scalars,
        jobs=jobs,
        worker_offset=worker_offset,
        preamble=SEED_TYPES,
        scratch=6400 + 32768 * (8 if plan else 4),
    )
    return ids, program


def make_ids(tt, device, *, keys, leaves, seed, plan=None, queue=None):
    ids, program = seed_program(
        tt, device, keys=keys, leaves=leaves, seed=seed, plan=plan
    )
    submit(tt, device, program, queue=queue)
    return ids


def layer_ids(tt, device, plans, *, keys, leaves, seed, queue=None):
    """One disjoint worker range and private RNG scratch per head."""
    widths = [seed_workers(device, plan) for plan in plans]
    grid = device.compute_with_storage_grid_size()
    # Split the bounded simultaneous layer into bucket ranges. All partial
    # seed pages have a unique owner per word. Preserve single-worker
    # ownership of the paged scratch for oversized fallback buckets.
    layer_workers = None
    if 24 * len(plans) <= grid.x * grid.y and all(w == 8 for w in widths):
        layer_workers = 24
        widths = [layer_workers] * len(plans)
    if sum(widths) > grid.x * grid.y:
        return [
            make_ids(
                tt, device, keys=keys, leaves=leaves, seed=seed, plan=plan, queue=queue
            )
            for plan in plans
        ]

    ids, inputs, kernels, cbs = [], [], [], []
    offset = 0
    for plan, width in zip(plans, widths, strict=True):
        output, (io, program) = seed_program(
            tt,
            device,
            keys=keys,
            leaves=leaves,
            seed=seed,
            plan=plan,
            worker_offset=offset,
            layer_workers=layer_workers,
        )
        ids.append(output)
        inputs.extend(io)
        kernels.extend(program.kernels)
        cbs.extend(program.cbs)
        offset += width
    combined = tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    submit(tt, device, (inputs, combined), queue=queue)
    return ids
