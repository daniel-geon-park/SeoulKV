"""Device spill-2 CSR, mate records and next-fit metadata pages and token-major prefixes."""

from dataclasses import dataclass

from seoulkv4._build.dm import allocate, dataflow_program, launch, read_control, submit
from seoulkv4._build.kmeans import jobs
from seoulkv4._postings import PAGE_BYTES, POSTING_LIMIT
from seoulkv4._kernels.common.seoulkv4_cluster_blocks import (
    PREFIX_BLOCK_ROWS,
    posting_stats,
)

# Every scatter worker needs all list bases. Stripe the small shared table
# across DRAM banks while keeping each private cursor table contiguous.
OFFSET_BYTES = 4096
HISTOGRAM_BATCH = 16


def _shard_bytes(nc):
    # One byte per bucket, including the short final descriptor slab.
    return (nc + 63) // 64 * 64


HISTO = r"""
const uint32_t nc = get_compile_time_arg_val(BUILD_CT_NC);
constexpr uint32_t batch = get_compile_time_arg_val(BUILD_CT_BATCH);
static_assert(batch % 8 == 0);
constexpr uint32_t records = get_compile_time_arg_val(BUILD_CT_RECORDS);
constexpr uint32_t stride = 16/records;
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t lut = base + batch*64, counters = lut + batch*128;
auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto inv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lut);
auto count = reinterpret_cast<tt_l1_ptr uint8_t*>(counters);
constexpr uint32_t cap = get_compile_time_arg_val(BUILD_CT_CAP);
static_assert(cap < 127);
uint32_t error = 0;
// Issue local zero-page transfers instead of clearing all centroid counts
// with one scalar store per centroid. The first read barrier covers them.
for (uint32_t d = 0; d < nc; d += MEM_ZEROS_SIZE) {
    uint32_t n = nc - d;
    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), counters+d,
                   n < MEM_ZEROS_SIZE ? n : MEM_ZEROS_SIZE);
}
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
for (uint32_t r = get_arg_val<uint32_t>(BUILD_RT_FIRST); r < last; r += batch) {
    const uint32_t n = last-r < batch ? last-r : batch;
    for (uint32_t i = 0; i < n; i += records)
        noc_async_read<64>(memberships.get_noc_addr((r+i)/records), base + 4*stride*i, 64);
    noc_async_read_barrier();
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t a = ids[stride*i], b = ids[stride*i+1];
        if (a >= nc || b >= nc || a == b) {
            error = 1;
            continue;
        }
        noc_async_read(inverse.get_noc_addr(a/16), lut + 128*i, 64);
        noc_async_read(inverse.get_noc_addr(b/16), lut + 128*i + 64, 64);
    }
    noc_async_read_barrier();
    if (error) break;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t a = inv[32*i + ids[stride*i]%16];
        uint32_t b = inv[32*i + 16 + ids[stride*i+1]%16];
        // Compact only the consumed row. Each output page holds eight
        // token pairs and belongs to exactly one histogram worker.
        ids[2*i] = a;
        ids[2*i+1] = b;
        // Keep exact counts through cap. Any excess causes PLAN to
        // rebuild every cursor in token order from the original pairs.
        const uint32_t na = count[a], nb = count[b];
        count[a] = na + (na <= cap);
        count[b] = nb + (nb <= cap);
    }
    for (uint32_t i = 0; i < n; i += 8) {
        const uint32_t size = n-i < 8 ? n-i : 8;
        noc_async_write<64>(base + 8*i, remapped.get_noc_addr((r+i)/8), size*8);
    }
    noc_async_write_barrier();
}
const uint32_t worker = get_arg_val<uint32_t>(BUILD_RT_WORKER);
noc_async_write(counters, partials.get_noc_addr(worker), nc);
for (uint32_t d = 0; d < 16; ++d) ids[d] = 0;
ids[0] = error;
noc_async_write(base, errors.get_noc_addr(worker), 64);
noc_async_write_barrier();
"""

# Disjoint slabs keep the original worker order inside each list.
PREFIX_WIDTH = 64
PREFIX_WORKERS = r"""
constexpr uint32_t width = get_compile_time_arg_val(BUILD_CT_WIDTH);
static_assert(width % 64 == 0);
constexpr uint32_t nc = get_compile_time_arg_val(BUILD_CT_NC);
constexpr uint32_t nw = get_compile_time_arg_val(BUILD_CT_WORKERS);
static_assert(nc % 16 == 0);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
auto starts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
const uint32_t totals_addr = base + nw * width;
auto counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(totals_addr);
for (uint32_t slab = get_arg_val<uint32_t>(BUILD_RT_FIRST);
     slab < get_arg_val<uint32_t>(BUILD_RT_LAST); ++slab) {
    const uint32_t first = slab * width;
    const uint32_t size = nc - first < width ? nc - first : width;
    for (uint32_t w = 0; w < nw; ++w)
        noc_async_read<width>(partials.get_noc_addr(w) + first, base + w*width, size);
    noc_async_read_barrier();
    // Run 16 exclusive scans in four registers. Each byte is at most
    // 127 in both operands, so adding a word never carries between
    // buckets. Saturate each byte with a high bit to 127. Values above
    // cap only signal a repair, which overwrites all provisional ranks.
    for (uint32_t j = 0; j < size; j += 16) {
        uint32_t sums[4] = {};
        for (uint32_t w = 0; w < nw; ++w) {
            #pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t pos = (w*width+j)/4 + k;
                const uint32_t next = starts[pos] + sums[k];
                starts[pos] = sums[k];
                const uint32_t high = next & 0x80808080u;
                sums[k] = (next & 0x7f7f7f7fu) | (high - (high >> 7));
            }
        }
        #pragma GCC unroll 16
        for (uint32_t k = 0; k < 16; ++k)
            counts[j+k] = (sums[k/4] >> (8*(k%4))) & 255;
    }
    for (uint32_t w = 0; w < nw; ++w)
        noc_async_write<width>(base + w*width, cursors.get_noc_addr(w) + first, size);
    noc_async_write(totals_addr, totals.get_noc_addr(0) + first*4, size*4);
    noc_async_write_barrier();
}
"""

PLAN = r"""
constexpr uint32_t nc = get_compile_time_arg_val(BUILD_CT_NC);
constexpr uint32_t nw = get_compile_time_arg_val(BUILD_CT_WORKERS);
constexpr uint32_t n = get_compile_time_arg_val(BUILD_CT_N);
constexpr uint32_t cap = get_compile_time_arg_val(BUILD_CT_CAP);
constexpr uint32_t page_bytes = get_compile_time_arg_val(BUILD_CT_PAGE_BYTES);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t counts_addr = base + 65536, offsets_addr = counts_addr + nc*4;
const uint32_t bins_addr = offsets_addr + nc*4;
const uint32_t bounds_addr = bins_addr + ((cap + 16) / 16) * 64;
auto count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts_addr);
auto off = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(offsets_addr);
auto freq = reinterpret_cast<tt_l1_ptr uint32_t*>(bins_addr);
auto bound = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bounds_addr);
auto packet = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
uint32_t error = 0;
noc_async_read(totals.get_noc_addr(0), counts_addr, nc*4);
for (uint32_t w = 0; w < nw; ++w)
    noc_async_read(errors.get_noc_addr(w), base + w*64, 64);
for (uint32_t i = 0; i <= cap; ++i) freq[i] = 0;
noc_async_read_barrier();
for (uint32_t w = 0; w < nw; ++w) error |= packet[16*w];
// Reserve original memberships before moving excess ones. Keep the parallel
// histogram and worker cursors untouched for the usual, already bounded case.
static_assert(cap == 64 && nc % 16 == 0);
// For bounded token counts, run + 63 reaches bit 7 or higher iff
// the run exceeds 64. Skip the clipping stores on the common path.
uint32_t excess = 0;
#pragma GCC unroll 8
for (uint32_t c = 0; c < nc; ++c) excess |= count[c] + 63u;
const bool overflow = (excess >> 7) != 0;
if (overflow) {
    for (uint32_t c = 0; c < nc; ++c) {
        if (count[c] > cap) count[c] = cap;
        off[c] = 0;
    }
}
if (overflow && !error) {
    // Reuse the zeroed offsets as per-list emission counters. Preserve the
    // histogram's contiguous token ranges and SCATTER's worker order.
    auto emitted = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(offsets_addr);
    constexpr uint32_t batch = 128;
    auto pairs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    uint32_t dest = 0;
    for (uint32_t w = 0; w < nw && !error; ++w) {
        noc_async_write(offsets_addr, cursors.get_noc_addr(w), nc);
        noc_async_write_barrier();
        // Match _token_jobs, including the partial final page.
        const uint32_t end = w+1 == nw ? n : (n*(w+1)/nw) & ~7u;
        for (uint32_t r = (n*w/nw) & ~7u; r < end && !error; r += batch) {
            const uint32_t rows = end - r < batch ? end - r : batch;
            for (uint32_t i = 0; i < rows; i += 8)
                noc_async_read<64>(remapped.get_noc_addr((r+i)/8), base + 8*i, 64);
            noc_async_read_barrier();
            for (uint32_t i = 0; i < rows && !error; ++i) {
                auto pair = pairs + i * 2;
                const uint32_t first = pair[0] > pair[1];
                bool changed = false;
                for (uint32_t j = 0; j < 2; ++j) {
                    const uint32_t slot = first ^ j;
                    uint32_t cid = pair[slot];
                    if (emitted[cid] == cap) {
                        const uint32_t mate = pair[1 - slot];
                        uint32_t tries = 0;
                        while (count[dest] == cap || dest == mate) {
                            if (++tries == nc) { error |= 4; break; }
                            if (++dest == nc) dest = 0;
                        }
                        if (error) break;
                        cid = dest;
                        pair[slot] = cid;
                        ++count[cid];
                        if (++dest == nc) dest = 0;
                        changed = true;
                    }
                    ++emitted[cid];
                }
                if (changed)
                    noc_async_write<8>(base + 8*i, remapped.get_noc_addr((r+i)/8) + (i%8)*8, 8);
            }
            noc_async_write_barrier();
        }
    }
}
// Reuse the count plane for final packed descriptors. Each 64-byte
// write owns its source line until the single final barrier.
constexpr uint32_t lines = page_bytes / 64;
static_assert(page_bytes % 64 == 0 && (lines & (lines-1)) == 0);
uint32_t next = 0, total = 0, maximum = 0, used = 0;
for (uint32_t i = 0; i < nc; i += 16) {
    #pragma GCC unroll 4
    for (uint32_t c = i; c < i+16; ++c) {
        const uint32_t run = count[c];
        const uint32_t length = (run+7) >> 3;
        if ((next & (lines-1)) + length > lines)
            next = (next + lines-1) & ~(lines-1);
        count[c] = (next << 8) | run;
        off[c] = next << 6;
        next += length;
        total += run;
        used += length;
        ++freq[run];
        if (run > maximum) maximum = run;
    }
    noc_async_write<64>(counts_addr + i*4, descriptors.get_noc_addr(i/16), 64);
}
if (total != 2*n) error |= 2;
constexpr uint32_t stripe = get_compile_time_arg_val(BUILD_CT_STRIPE);
for (uint32_t pos = 0; pos < nc*4; pos += stripe) {
    const uint32_t bytes = nc*4-pos < stripe ? nc*4-pos : stripe;
    noc_async_write<stripe>(offsets_addr + pos, offsets.get_noc_addr(pos/stripe), bytes);
}

// Only lengths matter for the worst-case cumulative bounds. The spill
// repair above guarantees there are at most cap distinct nonzero lengths.
uint32_t pos = 0, sum = 0;
bound[pos++] = 0;
for (uint32_t len = maximum; len > 0 && pos <= 512; --len) {
    const uint32_t num = freq[len];
    for (uint32_t i = 0; i < num && pos <= 512; ++i) {
        sum += len;
        bound[pos++] = sum;
    }
}
while (pos <= 512) bound[pos++] = sum;
while (pos < 528) bound[pos++] = 0;
for (uint32_t c = 0; c < 33; ++c)
    noc_async_write<64>(bounds_addr + c*64, bounds.get_noc_addr(c), 64);
packet[0] = error;
packet[1] = maximum;
packet[2] = (maximum * 8 + 63) & ~63u;
packet[3] = page_bytes;
// Empty lists at an exact page boundary never allocate another page.
packet[4] = next ? (next + lines-1) / lines : 1;
packet[5] = total;
packet[6] = used << 6;
for (uint32_t i = 7; i < 16; ++i) packet[i] = 0;
noc_async_write<64>(base, status.get_noc_addr(0), 64);
noc_async_write_barrier();
"""

# At 128K, 2*n records plus at most 56B of alignment per list are
# <4 MiB per head. Next-fit uses at most twice that many 16KiB pages.
PAGE_LIMIT = 512

GUARD = r"""
#ifdef BUILD_RT_STATUS
// The planner has finished before this program. Every worker checks
// the same immutable header before dereferencing any dynamic offsets.
{
    const uint32_t addr = get_write_ptr(BUILD_SCRATCH);
    noc_async_read(status.get_noc_addr(0), addr, 64);
    noc_async_read_barrier();
    const auto* words = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(addr);
    if (words[0] || words[3] != get_compile_time_arg_val(BUILD_CT_FIXED_BYTES) ||
        words[4] > get_compile_time_arg_val(BUILD_CT_LIMIT)) return;
}
#endif
"""

SCATTER = (
    GUARD
    + r"""
constexpr uint32_t nc = get_compile_time_arg_val(BUILD_CT_NC);
constexpr uint32_t r0 = get_compile_time_arg_val(BUILD_CT_R0);
constexpr uint32_t page_bytes = get_compile_time_arg_val(BUILD_CT_PAGE_BYTES);
constexpr uint32_t batch = 32;
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t offsets_base = base + ((nc+63)/64)*64;
const uint32_t labels = offsets_base + nc*4, packets = labels + batch * 8;
auto cursor = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base);
const auto start = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(offsets_base);
const auto ids = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(labels);
constexpr uint32_t stripe = get_compile_time_arg_val(BUILD_CT_STRIPE);
constexpr uint32_t stripes = (nc*4 + stripe - 1) / stripe;
const uint32_t worker = get_arg_val<uint32_t>(BUILD_RT_WORKER);
noc_async_read(cursors.get_noc_addr(worker), base, nc);
// Rotate the first page to distribute simultaneous requests.
uint32_t p = worker % stripes;
for (uint32_t j = 0; j < stripes; ++j) {
    const uint32_t pos = p * stripe;
    const uint32_t bytes = nc*4-pos < stripe ? nc*4-pos : stripe;
    noc_async_read<stripe>(offsets.get_noc_addr(p), offsets_base + pos, bytes);
    if (++p == stripes) p = 0;
}
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
for (uint32_t r = get_arg_val<uint32_t>(BUILD_RT_FIRST); r < last; r += batch) {
    const uint32_t count = last - r < batch ? last - r : batch;
    for (uint32_t i = 0; i < count; i += 8)
        noc_async_read<64>(remapped.get_noc_addr((r+i)/8), labels + i*8, 64);
    noc_async_read_barrier();
    for (uint32_t i = 0; i < count; ++i) {
        // Worker prefixes give disjoint slots even within a shared line.
        // Match both addresses modulo 64 and retain each packet until ACK.
        const uint32_t a = ids[i*2], b = ids[i*2+1];
        for (uint32_t side = 0; side < 2; ++side) {
            const uint32_t cid = side ? b : a;
            const uint32_t slot = cursor[cid];
            cursor[cid] = slot + 1;
            const uint32_t addr = start[cid] + slot * 8;
            const uint32_t src = packets + (2*i+side)*64 + addr%64;
            auto packet = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
            packet[0] = r0 + r + i;
            packet[1] = side ? a : b;
            noc_async_write<8>(src, pages.get_noc_addr(addr/page_bytes) + addr%page_bytes, 8);
        }
    }
    noc_async_write_barrier();
}
"""
)

ZERO = r"""
const uint32_t page_bytes=get_compile_time_arg_val(BUILD_CT_PAGE_BYTES),base=get_write_ptr(BUILD_SCRATCH);
auto p=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
for(uint32_t d=0;d<1024;++d)p[d]=0;
for(uint32_t r=get_arg_val<uint32_t>(BUILD_RT_FIRST);r<get_arg_val<uint32_t>(BUILD_RT_LAST);++r)
    for(uint32_t at=0;at<page_bytes;at+=4096) {
        uint32_t size=page_bytes-at<4096?page_bytes-at:4096;
        noc_async_write(base,pages.get_noc_addr(r)+at,size);
    }
noc_async_write_barrier();
"""

COPY = (
    GUARD
    + r"""
const uint32_t context=get_compile_time_arg_val(BUILD_CT_CONTEXT);
const uint32_t head=get_compile_time_arg_val(BUILD_CT_HEAD),base=get_write_ptr(BUILD_SCRATCH);

// One physical prefix per retrieval token. Reads are 64-byte aligned
// even for D=128/192. Compact short rows in place before a whole-block write.
constexpr uint32_t rows = get_compile_time_arg_val(BUILD_CT_BLOCK_ROWS);
constexpr uint32_t width = get_compile_time_arg_val(BUILD_CT_PLANE);
constexpr uint32_t begin = get_compile_time_arg_val(BUILD_CT_R0);
constexpr uint32_t end = begin + get_compile_time_arg_val(BUILD_CT_N);
constexpr uint32_t origin = begin - begin % rows;
constexpr uint32_t batch = 8;
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
for (uint32_t b = get_arg_val<uint32_t>(BUILD_RT_FIRST); b < last; b += batch) {
    const uint32_t count = last - b < batch ? last - b : batch;
    for (uint32_t i = 0; i < count * rows; ++i) {
        const uint32_t token = origin + b * rows + i;
        const auto src = token >= begin && token < end
            ? prefix.get_noc_addr(head * context + token) : get_noc_addr(MEM_ZEROS_BASE);
        noc_async_read(src, base + i * 64, 64);
    }
    noc_async_read_barrier();
    auto words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t at = i * rows * 64;
        if constexpr (width < 64) {
            for (uint32_t j = 1; j < rows; ++j)
                for (uint32_t k = 0; k < width / 4; ++k)
                    words[at/4 + j * (width/4) + k] = words[at/4 + j * 16 + k];
        }
        noc_async_write(base + at, token_rows.get_noc_addr(b + i), rows * width);
    }
    noc_async_write_barrier();
}
"""
)


@dataclass(frozen=True)
class Histogram:
    rows: int
    partials: object
    errors: object
    remapped: object


def _token_jobs(device, n):
    """Whole eight-token pages, with the short final page on the last worker."""
    work = jobs(device, n)
    for job in work:
        job["first"] &= ~7
        if job["last"] != n:
            job["last"] &= ~7
    return work


def histogram_program(tt, device, memberships, inverse, nc, *, packed_rows=None):
    """Prepare BRISC histogram work that can run alongside NCRISC centroid packing."""
    records = 1 if packed_rows is None else 8
    n = int(memberships.shape[-2]) if packed_rows is None else packed_rows
    if n <= 0 or (n + records - 1) // records != int(memberships.shape[-2]):
        raise ValueError("Incorrect membership table extent")
    work = _token_jobs(device, n)
    nw = len(work)
    partials = allocate(tt, device, nw, _shard_bytes(nc), tt.uint8)
    errors = allocate(tt, device, nw, 16, tt.uint32)
    remapped = allocate(tt, device, (n + 7) // 8, 16, tt.uint32)
    program = dataflow_program(
        tt,
        device,
        HISTO,
        dict(
            memberships=memberships,
            inverse=inverse,
            partials=partials,
            remapped=remapped,
            errors=errors,
        ),
        pages=dict(
            memberships=64, inverse=64, partials=_shard_bytes(nc), remapped=64, errors=64
        ),
        scalars=dict(nc=nc, batch=HISTOGRAM_BATCH, records=records, cap=POSTING_LIMIT),
        jobs=[dict(j, worker=w) for w, j in enumerate(work)],
        # Three 64-byte pages per token and one byte per centroid.
        # The other RISC also needs its own scratch in the combined program.
        scratch=HISTOGRAM_BATCH * 3 * 64 + _shard_bytes(nc),
        writer_only=True,
    )
    return Histogram(n, partials, errors, remapped), program


def build(
    tt,
    device,
    memberships,
    inverse,
    prefix,
    *,
    nc,
    r0,
    context,
    head,
    dim=256,
    histogram=None,
    queue=None,
):
    if histogram is None:
        histogram, program = histogram_program(tt, device, memberships, inverse, nc)
        tt.generic_op(*program)
        tt.synchronize_device(device)
    return build_heads(
        tt, device, [histogram], prefix,
        nc=nc, r0=r0, context=context, first_head=head, dim=dim, queue=queue,
    )[0]


@dataclass(frozen=True)
class PostingPlan:
    rows: int
    remapped: object
    cursors: object
    offsets: object
    descriptors: object
    bounds: object
    status: object


def _prepare(tt, device, histogram, nc, worker, queue):
    partials = histogram.partials
    remapped = histogram.remapped
    errors = histogram.errors
    n = histogram.rows
    nw = len(jobs(device, n))
    cursors = allocate(tt, device, nw, _shard_bytes(nc), tt.uint8)
    totals = allocate(tt, device, 1, nc, tt.uint32)
    slabs = (nc + PREFIX_WIDTH - 1) // PREFIX_WIDTH
    grid = device.compute_with_storage_grid_size()
    launch(
        tt,
        device,
        PREFIX_WORKERS,
        dict(partials=partials, cursors=cursors, totals=totals),
        pages=dict(
            partials=_shard_bytes(nc), cursors=_shard_bytes(nc), totals=nc * 4
        ),
        queue=queue,
        scalars=dict(nc=nc, workers=nw, width=PREFIX_WIDTH),
        jobs=jobs(device, slabs, workers=grid.x * grid.y),
        scratch=(nw + 4) * PREFIX_WIDTH,
    )
    pages = (nc * 4 + OFFSET_BYTES - 1) // OFFSET_BYTES
    offsets = allocate(tt, device, pages, OFFSET_BYTES // 4, tt.uint32)
    descriptors = allocate(tt, device, nc // 16, 16, tt.uint32, l1=True)
    bounds = allocate(tt, device, 33, 16, tt.uint32)
    status = allocate(tt, device, 1, 16, tt.uint32)
    program = dataflow_program(
        tt,
        device,
        PLAN,
        dict(
            totals=totals,
            remapped=remapped,
            cursors=cursors,
            errors=errors,
            offsets=offsets,
            descriptors=descriptors,
            bounds=bounds,
            status=status,
        ),
        pages=dict(
            totals=nc * 4,
            remapped=64,
            cursors=_shard_bytes(nc),
            errors=64,
            offsets=OFFSET_BYTES,
            descriptors=64,
            bounds=64,
            status=64,
        ),
        worker_offset=worker,
        scalars=dict(
            nc=nc, workers=nw, n=n, cap=POSTING_LIMIT,
            page_bytes=PAGE_BYTES, stripe=OFFSET_BYTES,
        ),
        jobs=[dict(first=0, last=nc)],
        # Header and overflow scratch, counts, offsets, frequency bins,
        # then the padded 528-word bound table.
        scratch=65536 + nc * 8 + ((POSTING_LIMIT + 16) // 16 + 33) * 64,
    )
    plan = PostingPlan(n, remapped, cursors, offsets, descriptors, bounds, status)
    return plan, program


def build_heads(
    tt, device, histograms, prefix, *, nc, r0, context, first_head=0, dim=256, queue=None
):
    """Run the serial next-fit planners on distinct workers in one program."""
    plans, inputs, kernels, cbs = [], [], [], []
    for worker, histogram in enumerate(histograms):
        plan, (io, program) = _prepare(tt, device, histogram, nc, worker, queue)
        plans.append(plan)
        inputs.extend(io)
        kernels.extend(program.kernels)
        cbs.extend(program.cbs)
    # Prefixes must be ready before any planner can repair overflows. All
    # status words and corrected cursors are visible before the first scatter.
    combined = tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    submit(tt, device, (inputs, combined), queue=queue)
    return [
        _finish(tt, device, plan, prefix, nc, r0, context, head, dim, queue)
        for head, plan in enumerate(plans, first_head)
    ]


def _finish(tt, device, plan, prefix, nc, r0, context, head, dim, queue):
    n = plan.rows
    work = _token_jobs(device, n)
    grid = device.compute_with_storage_grid_size()
    status = plan.status
    if queue is None:
        stat = read_control(tt, status, 16)
        stats = manifest(nc, stat, dim, r0=r0)
        page_bytes, npages = stat[3:5]
        guard, guard_pages, limits = {}, {}, {}
    else:
        page_bytes, npages, total = PAGE_BYTES, PAGE_LIMIT, 2 * n
        stats = queue.postings(status, nc, total, dim, r0=r0)
        guard, guard_pages = dict(status=status), dict(status=64)
        limits = dict(fixed_bytes=page_bytes, limit=npages)
    # Zero alignment gaps before the disjoint 8-byte posting writes.
    pages = allocate(tt, device, npages, page_bytes, tt.uint8)
    launch(
        tt,
        device,
        ZERO,
        dict(pages=pages),
        pages=dict(pages=page_bytes),
        queue=queue,
        scalars=dict(page_bytes=page_bytes),
        jobs=jobs(device, npages, workers=grid.x * grid.y if queue else None),
    )
    launch(
        tt,
        device,
        SCATTER,
        dict(
            remapped=plan.remapped,
            cursors=plan.cursors,
            offsets=plan.offsets,
            pages=pages,
            **guard,
        ),
        pages=dict(
            remapped=64,
            cursors=_shard_bytes(nc),
            offsets=OFFSET_BYTES,
            pages=page_bytes,
            **guard_pages,
        ),
        queue=queue,
        scalars=dict(nc=nc, r0=r0, page_bytes=page_bytes, stripe=OFFSET_BYTES, **limits),
        jobs=[dict(j, worker=w) for w, j in enumerate(work)],
        # Byte cursors, uint32 offsets, two IDs and two private lines per token.
        scratch=_shard_bytes(nc) + nc * 4 + 32 * (8 + 2 * 64),
    )
    blocks = (r0 % PREFIX_BLOCK_ROWS + n + PREFIX_BLOCK_ROWS - 1) // PREFIX_BLOCK_ROWS
    row_bytes = PREFIX_BLOCK_ROWS * (dim // 4)
    if isinstance(prefix, tuple):
        token_rows = prefix[head]
        if tuple(token_rows.shape) != (blocks, row_bytes):
            raise ValueError("encoded prefix does not match the retrieval interval")
    else:
        # The standalone posting builder also accepts flat 64-byte prefix rows.
        token_rows = allocate(tt, device, blocks, row_bytes, tt.uint8)
        launch(
            tt,
            device,
            COPY,
            dict(prefix=prefix, token_rows=token_rows, **guard),
            pages=dict(prefix=64, token_rows=row_bytes, **guard_pages),
            queue=queue,
            scalars=dict(
                context=context,
                head=head,
                plane=dim // 4,
                r0=r0,
                n=n,
                block_rows=PREFIX_BLOCK_ROWS,
                **limits,
            ),
            jobs=jobs(device, blocks, workers=grid.x * grid.y),
        )
    return (
        dict(descriptors=plan.descriptors, pages=pages, token_rows=token_rows),
        plan.bounds,
        stats,
    )


def manifest(nc, stat, dim=256, *, r0):
    _, maximum, max_block, page_bytes, npages, total, used = stat[:7]
    if (
        stat[0]
        or total % 2
        or maximum > POSTING_LIMIT
        or page_bytes != PAGE_BYTES
        or max_block != (maximum * 8 + 63) // 64 * 64
    ):
        raise ValueError("invalid spill-2 membership or metadata size")
    return posting_stats(
        nc=nc,
        memberships=total,
        maximum=maximum,
        page_bytes=page_bytes,
        pages=npages,
        used=used,
        r0=r0,
        r1=r0 + total // 2,
        width=dim // 4,
    )
