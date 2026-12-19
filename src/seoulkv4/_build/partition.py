"""Stable device bucket partition with only aggregate counts read by the host."""

from seoulkv4._build.dm import allocate, launch
from seoulkv4._build.kmeans import jobs

HISTOGRAM = r"""
const uint32_t width=get_compile_time_arg_val(BUILD_CT_WIDTH),base=get_write_ptr(BUILD_SCRATCH);
auto labels_in=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto cnt=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+64);
for(uint32_t c=0;c<width;++c) cnt[c]=0;
for(uint32_t r=get_arg_val<uint32_t>(BUILD_RT_FIRST);r<get_arg_val<uint32_t>(BUILD_RT_LAST);++r) {
    noc_async_read(get_noc_addr(r,labels),base,64);noc_async_read_barrier();
    if(labels_in[0]<width) ++cnt[labels_in[0]];
}
noc_async_write(base+64,get_noc_addr(get_arg_val<uint32_t>(BUILD_RT_WORKER),partials),width*4);noc_async_write_barrier();
"""

PREFIX = r"""
const uint32_t width=get_compile_time_arg_val(BUILD_CT_WIDTH),workers=get_compile_time_arg_val(BUILD_CT_WORKERS);
const uint32_t base=get_write_ptr(BUILD_SCRATCH);
auto rows=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto sums=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+workers*width*4);
for(uint32_t w=0;w<workers;++w) noc_async_read(get_noc_addr(w,partials),base+w*width*4,width*4);
noc_async_read_barrier();
uint32_t prefix=0;
for(uint32_t c=0;c<width;++c) {
    uint32_t total=0;
    for(uint32_t w=0;w<workers;++w) {uint32_t v=rows[w*width+c];rows[w*width+c]=prefix+total;total+=v;}
    sums[c]=total;prefix+=total;
}
for(uint32_t w=0;w<workers;++w) noc_async_write(base+w*width*4,get_noc_addr(w,cursors),width*4);
noc_async_write(base+workers*width*4,get_noc_addr(0,counts),width*4);noc_async_write_barrier();
"""

SCATTER = r"""
const uint32_t width=get_compile_time_arg_val(BUILD_CT_WIDTH),r0=get_compile_time_arg_val(BUILD_CT_R0);
const uint32_t worker=get_arg_val<uint32_t>(BUILD_RT_WORKER),base=get_write_ptr(BUILD_SCRATCH);
auto cursor=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto label=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+width*4);
const uint32_t input=base+width*4+64,packet=input+512;
auto token=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(packet);
for(uint32_t d=0;d<16;++d) token[d]=0;
noc_async_read(get_noc_addr(worker,cursors),base,width*4);noc_async_read_barrier();
for(uint32_t r=get_arg_val<uint32_t>(BUILD_RT_FIRST);r<get_arg_val<uint32_t>(BUILD_RT_LAST);++r) {
    noc_async_read(get_noc_addr(r,labels),base+width*4,64);
    noc_async_read(get_noc_addr(r,keys),input,2*SKV4_DIM);noc_async_read_barrier();
    uint32_t c=label[0];
    if(c>=width) continue;
    const uint32_t dest=cursor[c]++;
    token[0]=r0+r;
    noc_async_write(input,get_noc_addr(dest,output),2*SKV4_DIM);
    noc_async_write(packet,get_noc_addr(dest,tokens),64);noc_async_write_barrier();
}
"""

EMIT_ROWS = r"""
#ifdef BUILD_RT_KEY_ROW
const uint32_t key_row = LEAF_ARG(BUILD_RT_KEY_ROW);
const uint32_t center_row = LEAF_ARG(BUILD_RT_CENTER_ROW);
#else
constexpr uint32_t key_row = 0, center_row = 0;
#endif
const uint32_t offset=LEAF_ARG(BUILD_RT_OFFSET),leaf=LEAF_ARG(BUILD_RT_LEAF);
const uint32_t r0=get_compile_time_arg_val(BUILD_CT_R0);
const uint32_t base=get_write_ptr(BUILD_SCRATCH);
auto label=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto token=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+64);
for(uint32_t r=LEAF_ARG(BUILD_RT_FIRST);r<LEAF_ARG(BUILD_RT_LAST);++r) {
    noc_async_read(get_noc_addr(key_row+r,source_labels),base,64);
    noc_async_read(get_noc_addr(offset+r,tokens),base+64,64);noc_async_read_barrier();
    label[0]+=leaf;label[1]+=leaf;
    noc_async_write(base,get_noc_addr(token[0]-r0,memberships),64);noc_async_write_barrier();
}
for(uint32_t c=LEAF_ARG(BUILD_RT_CFIRST);c<LEAF_ARG(BUILD_RT_CLAST);++c) {
    noc_async_read(get_noc_addr(center_row+c,source_centroids),base+128,2*SKV4_DIM);noc_async_read_barrier();
    noc_async_write(base+128,get_noc_addr(leaf+c,centroids),2*SKV4_DIM);noc_async_write_barrier();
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
    work = jobs(device, int(x.shape[-2]))
    workers = len(work)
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
        scalars=dict(width=width),
        jobs=[dict(j, worker=w) for w, j in enumerate(work)],
    )
    launch(
        tt,
        device,
        PREFIX,
        dict(partials=partials, cursors=cursors, counts=counts),
        queue=queue,
        pages=dict(partials=width * 4, cursors=width * 4, counts=width * 4),
        scalars=dict(width=width, workers=workers),
        jobs=[dict(first=0, last=1)],
        scratch=max(65536, (workers + 1) * width * 4),
    )
    n = int(x.shape[-2])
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
        scalars=dict(width=width, r0=r0),
        jobs=[dict(j, worker=w) for w, j in enumerate(work)],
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
        scratch=640,
        defer_sync=defer_sync,
    )
