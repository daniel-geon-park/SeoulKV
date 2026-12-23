"""Device spill-2 CSR, mate records and next-fit metadata pages and token-major prefixes."""

from dataclasses import dataclass

from seoulkv4._build.dm import allocate, dataflow_program, launch, read_control
from seoulkv4._build.kmeans import jobs
from seoulkv4._postings import PAGE_BYTES, POSTING_LIMIT
from seoulkv4._kernels.common.seoulkv4_cluster_blocks import (
    PREFIX_BLOCK_ROWS,
    posting_stats,
)

HISTOGRAM_BATCH = 16
HISTO = r"""
const uint32_t nc = get_compile_time_arg_val(BUILD_CT_NC);
constexpr uint32_t batch = get_compile_time_arg_val(BUILD_CT_BATCH);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t lut = base + batch*64, counters = lut + batch*128;
auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto inv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lut);
auto count = reinterpret_cast<tt_l1_ptr uint32_t*>(counters);
uint32_t error = 0;
// Issue local zero-page transfers instead of clearing all centroid counts
// with one scalar store per centroid. The first read barrier covers them.
for (uint32_t d = 0; d < nc*4; d += MEM_ZEROS_SIZE) {
    uint32_t n = nc*4 - d;
    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), counters+d,
                   n < MEM_ZEROS_SIZE ? n : MEM_ZEROS_SIZE);
}
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
for (uint32_t r = get_arg_val<uint32_t>(BUILD_RT_FIRST); r < last; r += batch) {
    const uint32_t n = last-r < batch ? last-r : batch;
    for (uint32_t i = 0; i < n; ++i)
        noc_async_read(get_noc_addr(r+i, memberships), base + 64*i, 64);
    noc_async_read_barrier();
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t a = ids[16*i], b = ids[16*i+1];
        if (a >= nc || b >= nc || a == b) {
            error = 1;
            continue;
        }
        noc_async_read(get_noc_addr(a/16, inverse), lut + 128*i, 64);
        noc_async_read(get_noc_addr(b/16, inverse), lut + 128*i + 64, 64);
    }
    noc_async_read_barrier();
    if (error) break;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t a = inv[32*i + ids[16*i]%16];
        uint32_t b = inv[32*i + 16 + ids[16*i+1]%16];
        ids[16*i] = a;
        ids[16*i+1] = b;
        ++count[a];
        ++count[b];
        noc_async_write(base + 64*i, get_noc_addr(r+i, remapped), 64);
    }
    noc_async_write_barrier();
}
const uint32_t worker = get_arg_val<uint32_t>(BUILD_RT_WORKER);
noc_async_write(counters, get_noc_addr(worker, partials), nc*4);
for (uint32_t d = 0; d < 16; ++d) ids[d] = 0;
ids[0] = error;
noc_async_write(base, get_noc_addr(worker, errors), 64);
noc_async_write_barrier();
"""

# Disjoint 128-centroid slabs keep the original worker order inside each list.
PREFIX_WORKERS = r"""
constexpr uint32_t width = 128, stride = width * sizeof(uint32_t);
const uint32_t nc = get_compile_time_arg_val(BUILD_CT_NC);
const uint32_t nw = get_compile_time_arg_val(BUILD_CT_WORKERS);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
auto starts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
const uint32_t totals_addr = base + nw * stride;
auto counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(totals_addr);
for (uint32_t slab = get_arg_val<uint32_t>(BUILD_RT_FIRST);
     slab < get_arg_val<uint32_t>(BUILD_RT_LAST); ++slab) {
    const uint32_t first = slab * width;
    const uint32_t size = nc - first < width ? nc - first : width;
    for (uint32_t w = 0; w < nw; ++w)
        noc_async_read(get_noc_addr(w, partials) + first*4, base + w*stride, size*4);
    noc_async_read_barrier();
    for (uint32_t j = 0; j < size; ++j) counts[j] = 0;
    for (uint32_t w = 0; w < nw; ++w) {
        for (uint32_t j = 0; j < size; ++j) {
            const uint32_t value = starts[w*width+j];
            starts[w*width+j] = counts[j];
            counts[j] += value;
        }
        noc_async_write(base + w*stride, get_noc_addr(w, cursors) + first*4, size*4);
    }
    noc_async_write(totals_addr, get_noc_addr(0, totals) + first*4, size*4);
    noc_async_write_barrier();
}
"""

PLAN = r"""
const uint32_t nc=get_compile_time_arg_val(BUILD_CT_NC),nw=get_compile_time_arg_val(BUILD_CT_WORKERS);
const uint32_t n=get_compile_time_arg_val(BUILD_CT_N),base=get_write_ptr(BUILD_SCRATCH);
auto count=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+65536);
auto off=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+65536+nc*4);
const uint32_t hp=base+65536+2*nc*4+64;
auto heap=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hp);
auto bound=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hp+2048);
const uint32_t temp=hp+2048+2112;
auto packet=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(temp);
uint32_t total=0,error=0,max_count=0,max_block=0,sum_block=0;
for(uint32_t c=0;c<nc+16;++c)off[c]=0;
for(uint32_t c=0;c<512;++c)heap[c]=0;
for(uint32_t w=0;w<nw;++w) {noc_async_read(get_noc_addr(w,errors),temp,64);noc_async_read_barrier();error|=packet[0];}
noc_async_read(get_noc_addr(0,totals),base+65536,nc*4);
noc_async_read_barrier();
// Reserve original memberships before moving excess ones. Keep the parallel
// histogram and worker cursors untouched for the usual, already bounded case.
constexpr uint32_t cap = get_compile_time_arg_val(BUILD_CT_CAP);
bool overflow = false;
for (uint32_t c = 0; c < nc; ++c) {
    if (count[c] > cap) {
        overflow = true;
        count[c] = cap;
    }
}
if (overflow && !error) {
    // Reuse the zeroed offsets as per-list emission counters. Preserve the
    // histogram's contiguous token ranges and SCATTER's worker order.
    constexpr uint32_t batch = 128;
    auto pairs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    uint32_t dest = 0;
    for (uint32_t w = 0; w < nw && !error; ++w) {
        noc_async_write(base + 65536 + nc*4, get_noc_addr(w, cursors), nc*4);
        noc_async_write_barrier();
        const uint32_t end = n * (w + 1) / nw;
        for (uint32_t r = n * w / nw; r < end && !error; r += batch) {
            const uint32_t rows = end - r < batch ? end - r : batch;
            for (uint32_t i = 0; i < rows; ++i)
                noc_async_read(get_noc_addr(r+i, remapped), base + 64*i, 64);
            noc_async_read_barrier();
            for (uint32_t i = 0; i < rows && !error; ++i) {
                auto pair = pairs + i * 16;
                const uint32_t first = pair[0] > pair[1];
                bool changed = false;
                for (uint32_t j = 0; j < 2; ++j) {
                    const uint32_t slot = first ^ j;
                    uint32_t cid = pair[slot];
                    if (off[cid] == cap) {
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
                    ++off[cid];
                }
                if (changed)
                    noc_async_write(base + 64*i, get_noc_addr(r+i, remapped), 64);
            }
            noc_async_write_barrier();
        }
    }
}
for(uint32_t c=0;c<nc;++c) {
    const uint32_t run=count[c];
    off[c]=total;
    total+=run;
    uint32_t bytes=((run*8+63)/64)*64;
    if(run>max_count)max_count=run;
    if(bytes>max_block)max_block=bytes;
    sum_block+=bytes;
    if(run>heap[0]) {
        heap[0]=run;uint32_t at=0;
        while(at*2+1<512){uint32_t child=at*2+1;if(child+1<512 && heap[child+1]<heap[child])++child;
            if(heap[at]<=heap[child]) {break;}
            uint32_t v=heap[at];heap[at]=heap[child];heap[child]=v;at=child;}
    }
}
off[nc]=total;
if(total!=2*n)error|=2;
noc_async_write(base+65536+nc*4,get_noc_addr(0,offsets),(nc+16)*4);
constexpr uint32_t page_bytes = get_compile_time_arg_val(BUILD_CT_PAGE_BYTES);
uint32_t page = 0, at = 0;
for(uint32_t c=0;c<nc;++c) {
    uint32_t num=count[c],bytes=((num*8+63)/64)*64;
    if(at+bytes>page_bytes){++page;at=0;}
    const uint32_t line = page * (page_bytes / 64) + at / 64;
    packet[c % 16] = (line << 8) | num;
    at += bytes;
    if (c % 16 == 15) {
        noc_async_write(temp, get_noc_addr(c / 16, descriptors), 64);
        noc_async_write_barrier();
    }
}
for(uint32_t end=512;end>1;--end) {
    uint32_t v=heap[0];heap[0]=heap[end-1];heap[end-1]=v;
    uint32_t p=0;
    while(p*2+1<end-1){uint32_t child=p*2+1;if(child+1<end-1 && heap[child+1]<heap[child])++child;
        if(heap[p]<=heap[child]) {break;}
        v=heap[p];heap[p]=heap[child];heap[child]=v;p=child;}
}
for(uint32_t c=0;c<528;++c)bound[c]=0;
for(uint32_t c=0;c<512;++c)bound[c+1]=bound[c]+heap[c];
for(uint32_t c=0;c<33;++c)noc_async_write(hp+2048+c*64,get_noc_addr(c,bounds),64);
for(uint32_t c=0;c<16;++c){packet[c]=0;}
packet[0]=error;packet[1]=max_count;packet[2]=max_block;packet[3]=page_bytes;
packet[4]=page+1;packet[5]=total;packet[6]=sum_block;
noc_async_write(temp,get_noc_addr(0,status),64);noc_async_write_barrier();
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
    noc_async_read(get_noc_addr(0, status), addr, 64);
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
const uint32_t nc=get_compile_time_arg_val(BUILD_CT_NC),r0=get_compile_time_arg_val(BUILD_CT_R0);
const uint32_t base=get_write_ptr(BUILD_SCRATCH);
auto cursor=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto label=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+nc*4);
auto packet=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+nc*4+64);
for(uint32_t d=0;d<16;++d)packet[d]=0;
const uint32_t offsets_addr = base + nc*4 + 128;
const auto cluster_start = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(offsets_addr);
noc_async_read(get_noc_addr(0,offsets), offsets_addr, nc*4);
noc_async_read(get_noc_addr(get_arg_val<uint32_t>(BUILD_RT_WORKER),cursors),base,nc*4);
noc_async_read_barrier();
for(uint32_t r=get_arg_val<uint32_t>(BUILD_RT_FIRST);r<get_arg_val<uint32_t>(BUILD_RT_LAST);++r) {
    noc_async_read(get_noc_addr(r,remapped),base+nc*4,64);noc_async_read_barrier();
    for(uint32_t s=0;s<2;++s) {
        packet[0]=r+r0;packet[1]=label[1-s];
        noc_async_write(base+nc*4+64,get_noc_addr(cluster_start[label[s]] + cursor[label[s]]++,entries),64);noc_async_write_barrier();
    }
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
        noc_async_write(base,get_noc_addr(r,pages)+at,size);
    }
noc_async_write_barrier();
"""

COPY = (
    GUARD
    + r"""
const uint32_t context=get_compile_time_arg_val(BUILD_CT_CONTEXT);
const uint32_t head=get_compile_time_arg_val(BUILD_CT_HEAD),base=get_write_ptr(BUILD_SCRATCH);
auto desc=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto off=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+64);
auto entry=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+128);
auto packet=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+192);
uint32_t last_desc = 0xffffffffu;
for(uint32_t c=get_arg_val<uint32_t>(BUILD_RT_FIRST);c<get_arg_val<uint32_t>(BUILD_RT_LAST);++c) {
    if (c / 16 != last_desc) {
        noc_async_read(get_noc_addr(c / 16, descriptors), base, 64);
        noc_async_read(get_noc_addr(0, offsets) + (c / 16)*64, base + 64, 64);
        noc_async_read_barrier();
        last_desc = c / 16;
    }
    constexpr uint32_t page_bytes = get_compile_time_arg_val(BUILD_CT_PAGE_BYTES);
    const uint32_t word = desc[c % 16], address = (word >> 8) * 64;
    const uint32_t page = address / page_bytes, at = address % page_bytes;
    const uint32_t n = word & 255, start = off[c % 16];
    for(uint32_t j=0;j<n;j+=8) {
        for(uint32_t d=0;d<16;++d)packet[d]=0;
        for(uint32_t k=0;k<8 && j+k<n;++k){noc_async_read(get_noc_addr(start+j+k,entries),base+128,64);noc_async_read_barrier();packet[k*2]=entry[0];packet[k*2+1]=entry[1];}
        noc_async_write(base+192,get_noc_addr(page,pages)+at+j*8,64);noc_async_write_barrier();
    }
}

// One physical prefix per retrieval token. Reads are 64-byte aligned
// even for D=128/192. Compact short rows in place before a whole-block write.
constexpr uint32_t rows = get_compile_time_arg_val(BUILD_CT_BLOCK_ROWS);
constexpr uint32_t width = get_compile_time_arg_val(BUILD_CT_PLANE);
constexpr uint32_t begin = get_compile_time_arg_val(BUILD_CT_R0);
constexpr uint32_t end = begin + get_compile_time_arg_val(BUILD_CT_N);
constexpr uint32_t origin = begin - begin % rows;
constexpr uint32_t batch = 8;
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_BLOCK_END);
for (uint32_t b = get_arg_val<uint32_t>(BUILD_RT_BLOCK_BEGIN); b < last; b += batch) {
    const uint32_t count = last - b < batch ? last - b : batch;
    for (uint32_t i = 0; i < count * rows; ++i) {
        const uint32_t token = origin + b * rows + i;
        const auto src = token >= begin && token < end
            ? get_noc_addr(head * context + token, prefix) : get_noc_addr(MEM_ZEROS_BASE);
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
        noc_async_write(base + at, get_noc_addr(b + i, token_rows), rows * width);
    }
    noc_async_write_barrier();
}
"""
)


@dataclass(frozen=True)
class Histogram:
    partials: object
    errors: object
    remapped: object


def histogram_program(tt, device, memberships, inverse, nc):
    """Prepare BRISC histogram work that can run alongside NCRISC centroid packing."""
    n = int(memberships.shape[-2])
    work = jobs(device, n)
    nw = len(work)
    partials = allocate(tt, device, nw, nc, tt.uint32)
    errors = allocate(tt, device, nw, 16, tt.uint32)
    remapped = allocate(tt, device, n, 16, tt.uint32)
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
        pages=dict(memberships=64, inverse=64, partials=nc * 4, remapped=64, errors=64),
        scalars=dict(nc=nc, batch=HISTOGRAM_BATCH),
        jobs=[dict(j, worker=w) for w, j in enumerate(work)],
        # Three 64-byte pages per token and one uint32 counter per centroid.
        # The other RISC also needs its own scratch in the combined program.
        scratch=HISTOGRAM_BATCH * 3 * 64 + nc * 4,
        writer_only=True,
    )
    return Histogram(partials, errors, remapped), program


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
    partials = histogram.partials
    remapped = histogram.remapped
    errors = histogram.errors
    n = int(memberships.shape[-2])
    work = jobs(device, n)
    nw = len(work)
    cursors = allocate(tt, device, nw, nc, tt.uint32)
    totals = allocate(tt, device, 1, nc, tt.uint32)
    slabs = (nc + 127) // 128
    grid = device.compute_with_storage_grid_size()
    launch(
        tt,
        device,
        PREFIX_WORKERS,
        dict(partials=partials, cursors=cursors, totals=totals),
        pages=dict(partials=nc * 4, cursors=nc * 4, totals=nc * 4),
        queue=queue,
        scalars=dict(nc=nc, workers=nw),
        jobs=jobs(device, slabs, workers=grid.x * grid.y),
        scratch=(nw + 1) * 512,
    )
    offsets = allocate(tt, device, 1, nc + 16, tt.uint32)
    descriptors = allocate(tt, device, nc // 16, 16, tt.uint32, l1=True)
    bounds = allocate(tt, device, 33, 16, tt.uint32)
    status = allocate(tt, device, 1, 16, tt.uint32)
    launch(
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
            cursors=nc * 4,
            errors=64,
            offsets=(nc + 16) * 4,
            descriptors=64,
            bounds=64,
            status=64,
        ),
        queue=queue,
        scalars=dict(nc=nc, workers=nw, n=n, cap=POSTING_LIMIT, page_bytes=PAGE_BYTES),
        jobs=[dict(first=0, last=nc)],
        scratch=786432,
    )
    if queue is None:
        stat = read_control(tt, status, 16)
        stats = manifest(nc, stat, dim, r0=r0)
        page_bytes, npages, total = stat[3:6]
        guard, guard_pages, limits = {}, {}, {}
    else:
        page_bytes, npages, total = PAGE_BYTES, PAGE_LIMIT, 2 * n
        stats = queue.postings(status, nc, total, dim, r0=r0)
        guard, guard_pages = dict(status=status), dict(status=64)
        limits = dict(fixed_bytes=page_bytes, limit=npages)
    entries = allocate(tt, device, total, 16, tt.uint32)
    launch(
        tt,
        device,
        SCATTER,
        dict(
            remapped=remapped,
            cursors=cursors,
            offsets=offsets,
            entries=entries,
            **guard,
        ),
        pages=dict(
            remapped=64,
            cursors=nc * 4,
            offsets=(nc + 16) * 4,
            entries=64,
            **guard_pages,
        ),
        queue=queue,
        scalars=dict(nc=nc, r0=r0, **limits),
        jobs=[dict(j, worker=w) for w, j in enumerate(work)],
        scratch=786432,
    )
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
    blocks = (r0 % PREFIX_BLOCK_ROWS + n + PREFIX_BLOCK_ROWS - 1) // PREFIX_BLOCK_ROWS
    row_bytes = PREFIX_BLOCK_ROWS * (dim // 4)
    token_rows = allocate(tt, device, blocks, row_bytes, tt.uint8)
    launch(
        tt,
        device,
        COPY,
        dict(
            descriptors=descriptors,
            offsets=offsets,
            entries=entries,
            prefix=prefix,
            token_rows=token_rows,
            pages=pages,
            **guard,
        ),
        pages=dict(
            descriptors=64,
            offsets=(nc + 16) * 4,
            entries=64,
            prefix=64,
            token_rows=row_bytes,
            pages=page_bytes,
            **guard_pages,
        ),
        queue=queue,
        scalars=dict(
            context=context,
            head=head,
            plane=dim // 4,
            r0=r0,
            n=n,
            block_rows=PREFIX_BLOCK_ROWS,
            page_bytes=PAGE_BYTES,
            **limits,
        ),
        jobs=[
            dict(
                j,
                block_begin=blocks * j["first"] // nc,
                block_end=blocks * j["last"] // nc,
            )
            for j in jobs(device, nc)
        ],
    )
    return (
        dict(descriptors=descriptors, pages=pages, token_rows=token_rows),
        bounds,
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
