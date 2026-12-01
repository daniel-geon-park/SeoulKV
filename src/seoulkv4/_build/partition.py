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
    noc_async_read(get_noc_addr(r,keys),input,512);noc_async_read_barrier();
    uint32_t c=label[0];
    if(c>=width) continue;
    const uint32_t dest=cursor[c]++;
    token[0]=r0+r;
    noc_async_write(input,get_noc_addr(dest,output),512);
    noc_async_write(packet,get_noc_addr(dest,tokens),64);noc_async_write_barrier();
}
"""

EMIT = r"""
const uint32_t offset=get_arg_val<uint32_t>(BUILD_RT_OFFSET),leaf=get_arg_val<uint32_t>(BUILD_RT_LEAF);
const uint32_t r0=get_compile_time_arg_val(BUILD_CT_R0),nc=get_arg_val<uint32_t>(BUILD_RT_NC);
const uint32_t base=get_write_ptr(BUILD_SCRATCH);
auto label=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto token=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+64);
for(uint32_t r=get_arg_val<uint32_t>(BUILD_RT_FIRST);r<get_arg_val<uint32_t>(BUILD_RT_LAST);++r) {
    noc_async_read(get_noc_addr(r,labels),base,64);
    noc_async_read(get_noc_addr(offset+r,tokens),base+64,64);noc_async_read_barrier();
    label[0]+=leaf;label[1]+=leaf;
    noc_async_write(base,get_noc_addr(token[0]-r0,memberships),64);noc_async_write_barrier();
}
for(uint32_t c=get_arg_val<uint32_t>(BUILD_RT_WORKER);c<nc;c+=get_arg_val<uint32_t>(BUILD_RT_STRIDE)) {
    noc_async_read(get_noc_addr(c,local_centroids),base+128,512);noc_async_read_barrier();
    noc_async_write(base+128,get_noc_addr(leaf+c,centroids),512);noc_async_write_barrier();
}
"""


def partition(tt, device, x, labels, *, k0, r0):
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
        pages=dict(labels=64, partials=width * 4),
        scalars=dict(width=width),
        jobs=[dict(j, worker=w) for w, j in enumerate(work)],
    )
    launch(
        tt,
        device,
        PREFIX,
        dict(partials=partials, cursors=cursors, counts=counts),
        pages=dict(partials=width * 4, cursors=width * 4, counts=width * 4),
        scalars=dict(width=width, workers=workers),
        jobs=[dict(first=0, last=1)],
        scratch=max(65536, (workers + 1) * width * 4),
    )
    n = int(x.shape[-2])
    output = allocate(tt, device, n, 256, tt.bfloat16)
    tokens = allocate(tt, device, n, 16, tt.uint32)
    launch(
        tt,
        device,
        SCATTER,
        dict(keys=x, labels=labels, cursors=cursors, output=output, tokens=tokens),
        pages=dict(keys=512, labels=64, cursors=width * 4, output=512, tokens=64),
        scalars=dict(width=width, r0=r0),
        jobs=[dict(j, worker=w) for w, j in enumerate(work)],
    )
    # The only normal readback is the <=128 aggregate bucket counts.
    host_counts = tt.to_torch(counts).flatten()[:k0].long()
    return output, tokens, host_counts


def emit(tt, device, c, labels, tokens, output, memberships, *, offset, leaf, nc, r0):
    n = int(labels.shape[-2])
    work = jobs(device, n)
    # Centroid copying uses an independent strided worker ID, not FIRST (which
    # partitions key rows and can leave gaps when a bucket has few centroids).
    body = EMIT
    launch(
        tt,
        device,
        body,
        dict(
            labels=labels,
            tokens=tokens,
            local_centroids=c,
            centroids=output,
            memberships=memberships,
        ),
        pages=dict(
            labels=64, tokens=64, local_centroids=512, centroids=512, memberships=64
        ),
        scalars=dict(r0=r0),
        jobs=[
            dict(j, stride=len(work), worker=w, offset=offset, leaf=leaf, nc=nc)
            for w, j in enumerate(work)
        ],
    )
