"""Device spherical Lloyd: tensor-FPU scores and owner-reduced centroid updates."""

import struct

from . import leaf_scoring
from .initialization import make_ids
from seoulkv4._build.dm import allocate, launch

GATHER = r"""
const uint32_t base=get_write_ptr(BUILD_SCRATCH);
auto ids=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto row=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base+64);
const uint32_t live=get_arg_val<uint32_t>(BUILD_RT_LIVE);
const uint32_t first=get_arg_val<uint32_t>(BUILD_RT_FIRST),last=get_arg_val<uint32_t>(BUILD_RT_LAST);
uint32_t cached=0xffffffffu;
for(uint32_t i=first;i<last;++i) {
    if(i<live) {
        const uint32_t pos = get_arg_val<uint32_t>(BUILD_RT_ID_OFFSET) + i;
        if(pos/16!=cached) {noc_async_read(get_noc_addr(pos/16,indices),base,64);noc_async_read_barrier();cached=pos/16;}
        noc_async_read(get_noc_addr(ids[pos%16],keys),base+64,512);noc_async_read_barrier();
    } else for(uint32_t d=0;d<256;++d) row[d]=0;
    noc_async_write(base+64,get_noc_addr(i,centroids),512);noc_async_write_barrier();
}
"""

ASSIGN = r"""
const uint32_t live=get_arg_val<uint32_t>(BUILD_RT_LIVE),width=get_compile_time_arg_val(BUILD_CT_WIDTH);
const uint32_t base=get_write_ptr(BUILD_SCRATCH),out=base+width*4;
auto values=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto labels=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out);
for(uint32_t i=0;i<16;++i) labels[i]=0;
for(uint32_t r=get_arg_val<uint32_t>(BUILD_RT_FIRST);r<get_arg_val<uint32_t>(BUILD_RT_LAST);++r) {
    noc_async_read(get_noc_addr(r,scores),base,width*4);noc_async_read_barrier();
    uint32_t a=0,b=0,ai=0,bi=0;
    for(uint32_t c=0;c<live;++c) {
        uint32_t bits=values[c];
        uint32_t v=(bits&0x80000000u)?~bits:(bits^0x80000000u);
        if(v>a) {b=a;bi=ai;a=v;ai=c;} else if(v>b) {b=v;bi=c;}
    }
    labels[0]=ai;labels[1]=bi;
    noc_async_write(out,get_noc_addr(get_arg_val<uint32_t>(BUILD_RT_OFFSET)+r,output),64);noc_async_write_barrier();
}
"""

PARTIAL_UPDATE = r"""
const uint32_t count=get_compile_time_arg_val(BUILD_CT_COUNT),cfirst=get_compile_time_arg_val(BUILD_CT_CFIRST);
const uint32_t worker=get_arg_val<uint32_t>(BUILD_RT_WORKER),base=get_write_ptr(BUILD_SCRATCH);
auto row=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
auto lab=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+512);
auto sum=reinterpret_cast<volatile tt_l1_ptr float*>(base+1024);
const uint32_t cp=base+1024+count*1024;
auto cnt=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cp);
for(uint32_t d=0;d<count*256;++d) sum[d]=0;
for(uint32_t d=0;d<count*16;++d) cnt[d]=0;
for(uint32_t r=get_arg_val<uint32_t>(BUILD_RT_FIRST);r<get_arg_val<uint32_t>(BUILD_RT_LAST);++r) {
    noc_async_read(get_noc_addr(r,labels),base+512,64);noc_async_read_barrier();
    uint32_t c=lab[0];
    if(c<cfirst || c>=cfirst+count) continue;
    c-=cfirst;
    noc_async_read(get_noc_addr(r,keys),base,512);noc_async_read_barrier();
    for(uint32_t d=0;d<256;++d) sum[c*256+d]+=from_bf16(row[d]);
    ++cnt[c*16];
}
for(uint32_t c=0;c<count;++c) {
    noc_async_write(base+1024+c*1024,get_noc_addr(worker*count+c,sums),1024);
    noc_async_write(cp+c*64,get_noc_addr(worker*count+c,counts),64);
}
noc_async_write_barrier();
"""

FINALIZE = r"""
const uint32_t count=get_compile_time_arg_val(BUILD_CT_COUNT),cfirst=get_compile_time_arg_val(BUILD_CT_CFIRST);
const uint32_t workers=get_compile_time_arg_val(BUILD_CT_WORKERS),base=get_write_ptr(BUILD_SCRATCH);
auto sum=reinterpret_cast<volatile tt_l1_ptr float*>(base);
auto input=reinterpret_cast<volatile tt_l1_ptr float*>(base+1024);
auto cnt=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+2048);
auto row=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base+2112);
for(uint32_t c=get_arg_val<uint32_t>(BUILD_RT_FIRST);c<get_arg_val<uint32_t>(BUILD_RT_LAST);++c) {
    for(uint32_t d=0;d<256;++d) sum[d]=0;
    uint32_t n=0;
    for(uint32_t w=0;w<workers;++w) {
        noc_async_read(get_noc_addr(w*count+c,sums),base+1024,1024);
        noc_async_read(get_noc_addr(w*count+c,counts),base+2048,64);noc_async_read_barrier();
        n+=cnt[0];for(uint32_t d=0;d<256;++d) sum[d]+=input[d];
    }
    if(!n) {
        noc_async_read(get_noc_addr(cfirst+c,previous),base+2112,512);noc_async_read_barrier();
    } else {
        float norm=0;
        for(uint32_t d=0;d<256;++d) {sum[d]/=float(n);norm+=sum[d]*sum[d];}
        FloatWord epsilon; epsilon.u=get_compile_time_arg_val(BUILD_CT_EPSILON_BITS);
        float inv=invnorm(norm,epsilon.f);
        for(uint32_t d=0;d<256;++d) row[d]=to_bf16(sum[d]*inv);
    }
    noc_async_write(base+2112,get_noc_addr(cfirst+c,output),512);noc_async_write_barrier();
}
"""


def jobs(device, n, *, workers=None, extra=None):
    grid = device.compute_with_storage_grid_size()
    count = (
        min(grid.x * grid.y, max(1, (n + 255) // 256))
        if workers is None
        else min(workers, n)
    )
    return [
        dict(
            first=n * w // count,
            last=n * (w + 1) // count,
            **(extra(w) if extra else {}),
        )
        for w in range(count)
    ]


def gather(tt, device, x, indices, nc, *, offset=0):
    padded = (nc + 31) // 32 * 32
    centroids = allocate(tt, device, padded, 256, tt.bfloat16)
    launch(
        tt,
        device,
        GATHER,
        dict(keys=x, indices=indices, centroids=centroids),
        pages=dict(keys=512, indices=64, centroids=512),
        scalars={},
        jobs=jobs(device, padded, extra=lambda _: dict(live=nc, id_offset=offset)),
    )
    return centroids


def assign(tt, device, x, centroids, *, live, chunk=8192):
    n = int(x.shape[-2])
    width = int(centroids.shape[-2])
    out = allocate(tt, device, n, 16, tt.uint32)
    # Keep every asynchronous layout intermediate alive until the synchronous
    # consumer finishes; a temporary expression is not an ownership boundary.
    centroid_tiles = tt.to_layout(centroids, tt.TILE_LAYOUT, pad_value=0)
    ct = tt.transpose(centroid_tiles, -1, -2)
    config = tt.WormholeComputeKernelConfig(
        math_fidelity=tt.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    chunk = min(chunk, max(32, ((16 * 2**20 // width) // 32) * 32))
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        xx = tt.slice(x, (start, 0), (end, 256))
        query_tiles = tt.to_layout(xx, tt.TILE_LAYOUT, pad_value=0)
        score_tiles = tt.matmul(
            query_tiles,
            ct,
            dtype=tt.float32,
            memory_config=tt.DRAM_MEMORY_CONFIG,
            compute_kernel_config=config,
        )
        score = tt.to_layout(score_tiles, tt.ROW_MAJOR_LAYOUT)
        launch(
            tt,
            device,
            ASSIGN,
            dict(scores=score, output=out),
            pages=dict(scores=width * 4, output=64),
            scalars=dict(width=width),
            jobs=jobs(
                device, end - start, extra=lambda _: dict(offset=start, live=live)
            ),
            scratch=max(65536, width * 4 + 64),
        )
    return out


def update(tt, device, x, labels, previous, *, live, epsilon=1e-9):
    n = int(x.shape[-2])
    padded = int(previous.shape[-2])
    out = allocate(tt, device, padded, 256, tt.bfloat16)
    work = jobs(device, n)
    workers = len(work)
    for start in range(0, padded, 128):
        count = min(128, padded - start)
        sums = allocate(tt, device, workers * count, 256, tt.float32)
        counts = allocate(tt, device, workers * count, 16, tt.uint32)
        launch(
            tt,
            device,
            PARTIAL_UPDATE,
            dict(keys=x, labels=labels, sums=sums, counts=counts),
            pages=dict(keys=512, labels=64, sums=1024, counts=64),
            scalars=dict(count=count, cfirst=start),
            jobs=[dict(j, worker=w) for w, j in enumerate(work)],
            scratch=262144,
        )
        launch(
            tt,
            device,
            FINALIZE,
            dict(sums=sums, counts=counts, previous=previous, output=out),
            pages=dict(sums=1024, counts=64, previous=512, output=512),
            scalars=dict(
                count=count,
                cfirst=start,
                workers=workers,
                epsilon_bits=struct.unpack("<I", struct.pack("<f", epsilon))[0],
            ),
            jobs=jobs(device, count, workers=min(count, 32)),
        )
    return out


def spherical(
    tt, device, x, nc, *, iterations, seed, initial_ids=None, id_offset=0, epsilon=1e-9
):
    if initial_ids is None:
        initial_ids = make_ids(tt, device, keys=int(x.shape[-2]), leaves=nc, seed=seed)
    c = gather(tt, device, x, initial_ids, nc, offset=id_offset)
    n = int(x.shape[-2])
    key_tiles = tt.to_layout(x, tt.TILE_LAYOUT, pad_value=0)
    labels = allocate(tt, device, n, 16, tt.uint32)
    grid = device.compute_with_storage_grid_size()
    blocks = (n + 31) // 32
    work = jobs(device, blocks, workers=grid.x * grid.y)
    ranges = [(0, job["first"], job["last"]) for job in work]
    for round_id in range(iterations + 1):
        center_tiles = tt.to_layout(c, tt.TILE_LAYOUT, pad_value=0)
        group = leaf_scoring.ScoreGroup(key_tiles, center_tiles, labels, n, nc)
        leaf_scoring.score(tt, device, [group], ranges)
        if round_id < iterations:
            c = update(tt, device, x, labels, c, live=nc, epsilon=epsilon)
    return c, labels
