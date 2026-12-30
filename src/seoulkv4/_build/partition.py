"""Stable device bucket partition with only aggregate counts read by the host."""

from seoulkv4._build.dm import allocate, launch
from seoulkv4._build.kmeans import jobs

# Packed Coarse assignments use a byte per key and a 64-byte page per
# 32 keys. Align the worker cuts in partition() to these page boundaries.
LABELS = r"""
constexpr bool packed = get_compile_time_arg_val(BUILD_CT_PACKED);
auto read_labels = [&](uint32_t r, uint32_t size, uint32_t buf) {
    if constexpr (packed) {
        noc_async_read(labels.get_noc_addr(r/32), buf, 64);
    } else {
        for (uint32_t i = 0; i < size; ++i)
            noc_async_read(labels.get_noc_addr(r+i), buf+i*64, 64);
    }
};
auto label = [](uint32_t buf, uint32_t i) -> uint32_t {
    if constexpr (packed)
        return reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(buf)[i];
    return reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(buf)[i*16];
};
"""

HISTOGRAM = LABELS + r"""
constexpr uint32_t width = get_compile_time_arg_val(BUILD_CT_WIDTH);
constexpr uint32_t batch = 32;
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
auto cnt = reinterpret_cast<tt_l1_ptr uint32_t*>(base);
const uint32_t buffer = base + width*4;
for (uint32_t c = 0; c < width; ++c) cnt[c] = 0;
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
for (uint32_t r = get_arg_val<uint32_t>(BUILD_RT_FIRST); r < last; r += batch) {
    const uint32_t size = last - r < batch ? last - r : batch;
    read_labels(r, size, buffer);
    noc_async_read_barrier();
    for (uint32_t i = 0; i < size; ++i) {
        const uint32_t c = label(buffer, i);
        if (c < width) ++cnt[c];
    }
}
// Local inclusive counts let independent 16-bucket slabs recover the
// number of rows in all preceding buckets with one adjacent line.
for (uint32_t c = 1; c < width; ++c) cnt[c] += cnt[c-1];
noc_async_write(base, partials.get_noc_addr(get_arg_val<uint32_t>(BUILD_RT_WORKER)), width*4);
noc_async_write_barrier();
"""

PREFIX = r"""
constexpr uint32_t workers = get_compile_time_arg_val(BUILD_CT_WORKERS);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t totals = base + workers*128;
auto rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 64);
auto sums = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(totals);
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
for (uint32_t slab = get_arg_val<uint32_t>(BUILD_RT_FIRST); slab < last; ++slab) {
    const uint32_t offset = slab*64;
    for (uint32_t w = 0; w < workers; ++w) {
        const uint64_t src = partials.get_noc_addr(w) + offset;
        if (slab) noc_async_read<128>(src-64, base+w*128, 128);
        else noc_async_read<64>(src, base+w*128+64, 64);
    }
    noc_async_read_barrier();
    uint32_t prefix = 0;
    for (uint32_t w = 0; w < workers; ++w) {
        auto line = rows + w*32;
        uint32_t preceding = slab ? line[-1] : 0;
        prefix += preceding;
        #pragma GCC unroll 16
        for (uint32_t c = 0; c < 16; ++c) {
            const uint32_t next = line[c];
            line[c] = next - preceding;
            preceding = next;
        }
    }
    for (uint32_t c = 0; c < 16; ++c) {
        uint32_t total = 0;
        for (uint32_t w = 0; w < workers; ++w) {
            const uint32_t value = rows[w*32+c];
            rows[w*32+c] = prefix + total;
            total += value;
        }
        sums[c] = total;
        prefix += total;
    }
    for (uint32_t w = 0; w < workers; ++w)
        noc_async_write<64>(base+w*128+64, cursors.get_noc_addr(w)+offset, 64);
    noc_async_write<64>(totals, counts.get_noc_addr(0)+offset, 64);
    noc_async_write_barrier();
}
"""


SCATTER = LABELS + r"""
constexpr uint32_t width = get_compile_time_arg_val(BUILD_CT_WIDTH);
constexpr uint32_t r0 = get_compile_time_arg_val(BUILD_CT_R0);
constexpr uint32_t batch = 32, bytes = 2 * SKV4_DIM;
const uint32_t worker = get_arg_val<uint32_t>(BUILD_RT_WORKER);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t buffer = base + width*4, packet = buffer + batch*64;
const uint32_t input = packet + batch*64;
auto cursor = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto token = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(packet);
noc_async_read(cursors.get_noc_addr(worker), base, width*4);
for (uint32_t d = 0; d < 16*batch; ++d) token[d] = 0;
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
for (uint32_t r = get_arg_val<uint32_t>(BUILD_RT_FIRST); r < last; r += batch) {
    const uint32_t size = last - r < batch ? last - r : batch;
    read_labels(r, size, buffer);
    for (uint32_t i = 0; i < size; ++i)
        noc_async_read<bytes>(keys.get_noc_addr(r+i), input+i*bytes, bytes);
    noc_async_read_barrier();
    // Compute ranks in token order. Keys and token packets keep distinct
    // slots until every write in this batch has completed.
    for (uint32_t i = 0; i < size; ++i) {
        const uint32_t c = label(buffer, i);
        if (c >= width) continue;
        const uint32_t dest = cursor[c];
        cursor[c] = dest + 1;
        token[i*16] = r0 + r + i;
        noc_async_write<bytes>(input+i*bytes, output.get_noc_addr(dest), bytes);
        noc_async_write<64>(packet+i*64, tokens.get_noc_addr(dest), 64);
    }
    noc_async_write_barrier();
}
"""

EMIT_BATCH = 32


def emit_scratch(dim):
    # One slot holds either a label/token pair or a BF16 centroid row.
    return EMIT_BATCH * max(128, 2 * dim)


EMIT_ROWS = f"constexpr uint32_t batch = {EMIT_BATCH};\n" + r"""
#ifdef BUILD_RT_KEY_ROW
const uint32_t key_row = LEAF_ARG(BUILD_RT_KEY_ROW);
const uint32_t center_row = LEAF_ARG(BUILD_RT_CENTER_ROW);
#else
constexpr uint32_t key_row = 0, center_row = 0;
#endif
const uint32_t offset = LEAF_ARG(BUILD_RT_OFFSET), leaf = LEAF_ARG(BUILD_RT_LEAF);
constexpr uint32_t r0 = get_compile_time_arg_val(BUILD_CT_R0), bytes = 2*SKV4_DIM;
const uint32_t base = get_write_ptr(BUILD_SCRATCH), ids = base + batch*64;
auto label = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
const auto token = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids);
const uint32_t last = LEAF_ARG(BUILD_RT_LAST), clast = LEAF_ARG(BUILD_RT_CLAST);
for (uint32_t r = LEAF_ARG(BUILD_RT_FIRST); r < last; r += batch) {
    const uint32_t size = last - r < batch ? last - r : batch;
    for (uint32_t i = 0; i < size; ++i) {
        noc_async_read(source_labels.get_noc_addr(key_row+r+i), base+64*i, 64);
        noc_async_read(tokens.get_noc_addr(offset+r+i), ids+64*i, 64);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < size; ++i) {
        const uint32_t dst = token[16*i] - r0;
        label[16*i] = label[16*i] + leaf;
        label[16*i+1] = label[16*i+1] + leaf;
        noc_async_write<64>(base+64*i, memberships.get_noc_addr(dst), 64);
    }
    noc_async_write_barrier();
}
// All membership writes have drained. Reuse the same area for center rows.
for (uint32_t c = LEAF_ARG(BUILD_RT_CFIRST); c < clast; c += batch) {
    const uint32_t size = clast - c < batch ? clast - c : batch;
    for (uint32_t i = 0; i < size; ++i)
        noc_async_read(source_centroids.get_noc_addr(center_row+c+i), base+bytes*i, bytes);
    noc_async_read_barrier();
    for (uint32_t i = 0; i < size; ++i)
        noc_async_write<bytes>(base+bytes*i, centroids.get_noc_addr(leaf+c+i), bytes);
    noc_async_write_barrier();
}
"""


EMIT = (
    "const auto& source_labels=labels; const auto& source_centroids=local_centroids;\n"
    + EMIT_ROWS
)
EMIT_BUCKETS = (
    r"""
const auto source_labels = TensorAccessor(labels_args, LEAF_ARG(BUILD_RT_LABEL_BASE), 64);
const auto source_centroids = TensorAccessor(local_centroids_args, LEAF_ARG(BUILD_RT_CENT_BASE), 2*SKV4_DIM);
"""
    + EMIT_ROWS
)


def partition(tt, device, x, labels, *, k0, r0, queue=None):
    width = (k0 + 15) // 16 * 16
    n = int(x.shape[-2])
    work = jobs(device, n)
    cores = len(work)
    packed = int(labels.shape[-2]) != n
    if packed:
        blocks = (n + 31) // 32
        if int(labels.shape[-2]) != blocks or k0 > 128:
            raise ValueError("unexpected packed Coarse label shape")
        # Each RISC owns whole label pages, a private prefix and
        # disjoint output positions. Number both halves in input order.
        parts = 2 * cores if blocks >= 2 * cores else cores
        work = [
            dict(first=32 * job["first"], last=min(n, 32 * job["last"]))
            for job in jobs(device, blocks, workers=parts)
        ]
    workers = len(work)
    tasks = [dict(j, worker=w) for w, j in enumerate(work)]
    reader = tasks[:cores]
    writer = tasks[cores:] or None
    partials = allocate(tt, device, workers, width, tt.uint32)
    cursors = allocate(tt, device, workers, width, tt.uint32)
    counts = allocate(tt, device, 1, width, tt.uint32)
    launch(
        tt,
        device,
        HISTOGRAM,
        dict(labels=labels, partials=partials),
        queue=queue,
        pages=dict(labels=64, partials=width * 4),
        scalars=dict(width=width, packed=int(packed)),
        jobs=reader,
        writer_jobs=writer,
    )
    launch(
        tt,
        device,
        PREFIX,
        dict(partials=partials, cursors=cursors, counts=counts),
        queue=queue,
        pages=dict(partials=width * 4, cursors=width * 4, counts=width * 4),
        scalars=dict(workers=workers),
        jobs=jobs(device, width // 16, workers=cores),
        scratch=workers * 128 + 64,
    )
    dim = int(x.shape[-1])
    output = allocate(tt, device, n, dim, tt.bfloat16)
    tokens = allocate(tt, device, n, 16, tt.uint32)
    launch(
        tt,
        device,
        SCATTER,
        dict(keys=x, labels=labels, cursors=cursors, output=output, tokens=tokens),
        queue=queue,
        head_dim=dim,
        pages=dict(keys=2 * dim, labels=64, cursors=width * 4, output=2 * dim, tokens=64),
        scalars=dict(width=width, r0=r0, packed=int(packed)),
        jobs=reader,
        writer_jobs=writer,
    )
    return output, tokens, counts


def emit(tt, device, c, labels, tokens, output, memberships, *, offset, leaf, nc, r0):
    dim = int(output.shape[-1])
    n = int(labels.shape[-2])
    work = jobs(device, n)
    # Cover all centroid rows independently of the key range on each worker.
    launch(
        tt,
        device,
        EMIT,
        dict(
            labels=labels,
            tokens=tokens,
            local_centroids=c,
            centroids=output,
            memberships=memberships,
        ),
        head_dim=dim,
        pages=dict(
            labels=64, tokens=64, local_centroids=2 * dim, centroids=2 * dim, memberships=64
        ),
        scalars=dict(r0=r0),
        scratch=emit_scratch(dim),
        jobs=[
            dict(
                j,
                cfirst=nc * w // len(work),
                clast=nc * (w + 1) // len(work),
                offset=offset,
                leaf=leaf,
            )
            for w, j in enumerate(work)
        ],
    )


def emit_buckets(
    tt, device, buckets, tokens, centroids, memberships, *, r0, ranges, defer_sync=False
):
    dim = int(centroids.shape[-1])
    jobs = []
    for i, first, last in ranges:
        b = buckets[i]
        jobs.append(
            dict(
                first=first,
                last=last,
                offset=b.offset,
                leaf=b.leaf,
                cfirst=b.leaves * first // b.size,
                clast=b.leaves * last // b.size,
                label_base=b.labels.buffer_address(),
                cent_base=b.centers.buffer_address(),
                key_row=b.key_row,
                center_row=b.center_row,
            )
        )
    launch(
        tt,
        device,
        EMIT_BUCKETS,
        dict(
            labels=buckets[0].labels,
            tokens=tokens,
            local_centroids=buckets[0].centers,
            centroids=centroids,
            memberships=memberships,
        ),
        head_dim=dim,
        pages=dict(
            labels=64, tokens=64, local_centroids=2 * dim, centroids=2 * dim, memberships=64
        ),
        scalars=dict(r0=r0),
        jobs=jobs,
        scratch=emit_scratch(dim),
        defer_sync=defer_sync,
    )
