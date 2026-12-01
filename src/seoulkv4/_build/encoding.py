"""TT dataflow primitives for exact key planes, FP8 records and scale tiles."""

from seoulkv4._build.dm import allocate, launch, read_control
from seoulkv4._build.kmeans import jobs as parallel_jobs

UNTILE = r"""
const uint32_t context=get_compile_time_arg_val(BUILD_CT_CONTEXT),blocks=(context+31)/32;
const uint32_t base=get_write_ptr(BUILD_SCRATCH);
auto tiles=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
auto rows=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base+16384);
for(uint32_t b=get_arg_val<uint32_t>(BUILD_RT_FIRST);b<get_arg_val<uint32_t>(BUILD_RT_LAST);++b) {
    for(uint32_t t=0;t<8;++t)noc_async_read(get_noc_addr(b*8+t,source),base+t*2048,2048);
    noc_async_read_barrier();
    const uint32_t head=b/blocks,first=(b%blocks)*32;
    for(uint32_t r=0;r<32 && first+r<context;++r) {
        for(uint32_t d=0;d<256;++d) {
            const uint32_t face=(r/16)*2+(d%32)/16;
            rows[r*256+d]=tiles[(d/32)*1024+face*256+(r%16)*16+d%16];
        }
        noc_async_write(base+16384+r*512,get_noc_addr(head*context+first+r,output),512);
    }
    noc_async_write_barrier();
}
"""


def row_storage(tt, device, source):
    """Reorder BF16 words without PACK's signed-zero canonicalization."""
    context = int(source.shape[-2])
    if source.layout == tt.ROW_MAJOR_LAYOUT:
        return tt.reshape(source, (4 * context, 256))
    out = allocate(tt, device, 4 * context, 256, tt.bfloat16)
    launch(
        tt,
        device,
        UNTILE,
        dict(source=source, output=out),
        pages=dict(source=2048, output=512),
        scalars=dict(context=context),
        jobs=parallel_jobs(device, 4 * ((context + 31) // 32)),
    )
    return out


PARTIAL_MAX = r"""
const uint32_t context=get_compile_time_arg_val(BUILD_CT_CONTEXT);
const uint32_t head=get_arg_val<uint32_t>(BUILD_RT_HEAD), shard=get_arg_val<uint32_t>(BUILD_RT_SHARD);
const uint32_t first=get_arg_val<uint32_t>(BUILD_RT_FIRST), last=get_arg_val<uint32_t>(BUILD_RT_LAST);
const uint32_t base=get_write_ptr(BUILD_SCRATCH);
auto row=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
auto maxima=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+512);
uint32_t error=0;
for(uint32_t d=0;d<256;++d) maxima[d]=0;
for(uint32_t i=first;i<last;++i) {
    noc_async_read(get_noc_addr(head*context+i, keys),base,512); noc_async_read_barrier();
    for(uint32_t d=0;d<256;++d) {
        const uint32_t a=row[d]&0x7fff;
        if(a>=0x7f80u) error=1;
        else if(a>maxima[d]) maxima[d]=a;
    }
}
noc_async_write(base+512,get_noc_addr(head*16+shard,partials),1024);
noc_async_write_barrier();
maxima[0]=error;
for(uint32_t d=1;d<16;++d) maxima[d]=0;
noc_async_write(base+512,get_noc_addr(head*16+shard,status),64);noc_async_write_barrier();
"""

SCALE = r"""
const uint32_t head=get_arg_val<uint32_t>(BUILD_RT_HEAD), base=get_write_ptr(BUILD_SCRATCH);
auto input=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto output=reinterpret_cast<volatile tt_l1_ptr float*>(base+1024);
auto packet=reinterpret_cast<volatile tt_l1_ptr float*>(base+2048);
for(uint32_t d=0;d<256;++d) output[d]=0;
for(uint32_t shard=0;shard<16;++shard) {
    noc_async_read(get_noc_addr(head*16+shard,partials),base,1024);noc_async_read_barrier();
    for(uint32_t d=0;d<256;++d) {
        const float v=from_bf16(uint16_t(input[d]));
        if(v>output[d]) output[d]=v;
    }
}
for(uint32_t d=0;d<256;++d) if(output[d]<1e-9f) output[d]=1e-9f;
noc_async_write(base+1024,get_noc_addr(head,scales),1024);
for(uint32_t d=0;d<8192;++d) packet[d]=0;
for(uint32_t tile=0;tile<8;++tile)
    for(uint32_t face=0;face<2;++face)
        for(uint32_t row=0;row<4;++row)
            for(uint32_t col=0;col<16;++col)
                packet[tile*1024+face*256+row*16+col]=output[tile*32+face*16+col];
noc_async_write(base+2048,get_noc_addr(head,query_scales),32768);noc_async_write_barrier();
"""

ENCODE = r"""
const uint32_t context=get_compile_time_arg_val(BUILD_CT_CONTEXT);
const uint32_t r0=get_compile_time_arg_val(BUILD_CT_R0), r1=get_compile_time_arg_val(BUILD_CT_R1);
const uint32_t head=get_arg_val<uint32_t>(BUILD_RT_HEAD), shard=get_arg_val<uint32_t>(BUILD_RT_SHARD);
const uint32_t first=get_arg_val<uint32_t>(BUILD_RT_FIRST), last=get_arg_val<uint32_t>(BUILD_RT_LAST);
const uint32_t base=get_write_ptr(BUILD_SCRATCH);
auto k=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
auto v=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base+512);
auto scale=reinterpret_cast<volatile tt_l1_ptr float*>(base+1024);
auto top=reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base+2048);
auto mid=reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base+2112);
auto low=reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base+2176);
auto record=reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base+2304);
auto norm=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base+2816);
auto flag=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base+3328);
noc_async_read(get_noc_addr(head,scales),base+1024,1024);noc_async_read_barrier();
uint32_t error=0;
for(uint32_t i=first;i<last;++i) {
    noc_async_read(get_noc_addr(head*context+i,keys),base,512);
    noc_async_read(get_noc_addr(head*context+i,values),base+512,512);noc_async_read_barrier();
    float sum=0;
    for(uint32_t j=0;j<64;++j) top[j]=mid[j]=0;
    for(uint32_t j=0;j<128;++j) low[j]=0;
    for(uint32_t d=0;d<256;++d) {
        if((k[d]&0x7fff)>=0x7f80 || (v[d]&0x7fff)>=0x7f80) error=1;
        const float x=from_bf16(k[d]), a=scale[d];
        // TT's scalar compiler permits reassociation. These boundaries match
        // Torch FP32's multiply, divide and add, including finite overflow.
        volatile float twice=2.f*a;
        volatile float step=twice/256.f;
        volatile float shifted=x+a;
        const float z=shifted/step;
        FloatWord zw; zw.f=z;
        const bool nan=(zw.u&0x7fffffffu)>0x7f800000u;
        const uint32_t code=nan?0:z<=0.f?0:z>=255.f?255:uint32_t(z);
        top[d/4] |= uint8_t((code>>6)<<(2*(d%4)));
        mid[d/4] |= uint8_t(((code>>4)&3)<<(2*(d%4)));
        low[d/2] |= uint8_t((code&15)<<(4*(d%2)));
        record[d]=fp8(v[d]); record[256+d]=fp8(k[d]);
        sum += x*x;
    }
    const uint32_t row=head*context+i;
    noc_async_write(base+2048,get_noc_addr(row,prefix),64);
    noc_async_write(base+2112,get_noc_addr(row,residual2),64);
    noc_async_write(base+2176,get_noc_addr(row,residual4),128);
    noc_async_write(base+2304,get_noc_addr(row,kv8),512);
    if(i>=r0 && i<r1) {
        const float inv=invnorm(sum);
        for(uint32_t d=0;d<256;++d) norm[d]=to_bf16(from_bf16(k[d])*inv);
        noc_async_write(base+2816,get_noc_addr(head*(r1-r0)+i-r0,normalized),512);
    }
    noc_async_write_barrier();
}
for(uint32_t d=0;d<16;++d) flag[d]=0;
flag[0]=error;
noc_async_write(base+3328,get_noc_addr(head*16+shard,status),64);noc_async_write_barrier();
"""


REDUCE_ERRORS = r"""
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
auto packet = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
uint32_t error = 0;
for (uint32_t i = 0; i < 64; ++i) {
    noc_async_read(get_noc_addr(i, flags), base, 64);
    noc_async_read_barrier();
    error |= packet[0];
}
packet[0] = error;
noc_async_write(base, get_noc_addr(0, result), 64);
noc_async_write_barrier();
"""


def prepare(tt, device, k, v, *, r0, r1):
    """Device-only encoding. Original K/V remain caller-owned."""
    context = int(k.shape[-2])
    k = row_storage(tt, device, k)
    v = row_storage(tt, device, v)
    partials = allocate(tt, device, 64, 256, tt.uint32)
    status = allocate(tt, device, 64, 16, tt.uint32)
    jobs = [
        dict(head=h, shard=s, first=context * s // 16, last=context * (s + 1) // 16)
        for h in range(4)
        for s in range(16)
    ]
    launch(
        tt,
        device,
        PARTIAL_MAX,
        dict(keys=k, partials=partials, status=status),
        pages=dict(keys=512, partials=1024, status=64),
        scalars=dict(context=context),
        jobs=jobs,
    )
    scales = allocate(tt, device, 4, 256, tt.float32)
    query_scales = allocate(tt, device, 4, 32768, tt.uint8, l1=True)
    launch(
        tt,
        device,
        SCALE,
        dict(partials=partials, scales=scales, query_scales=query_scales),
        pages=dict(partials=1024, scales=1024, query_scales=32768),
        scalars={},
        jobs=[dict(head=h) for h in range(4)],
    )
    prefix = allocate(tt, device, 4 * context, 64, tt.uint8)
    residual2 = allocate(tt, device, 4 * context, 64, tt.uint8)
    residual4 = allocate(tt, device, 4 * context, 128, tt.uint8)
    kv8 = allocate(tt, device, 4 * context, 512, tt.fp8_e4m3)
    normalized = allocate(tt, device, 4 * (r1 - r0), 256, tt.bfloat16)
    tensors = dict(
        keys=k,
        values=v,
        scales=scales,
        prefix=prefix,
        residual2=residual2,
        residual4=residual4,
        kv8=kv8,
        normalized=normalized,
        status=status,
    )
    launch(
        tt,
        device,
        ENCODE,
        tensors,
        pages=dict(
            keys=512,
            values=512,
            scales=1024,
            prefix=64,
            residual2=64,
            residual4=128,
            kv8=512,
            normalized=512,
            status=64,
        ),
        scalars=dict(context=context, r0=r0, r1=r1),
        jobs=jobs,
    )
    result = allocate(tt, device, 1, 16, tt.uint32)
    launch(tt, device, REDUCE_ERRORS, dict(flags=status, result=result),
           pages=dict(flags=64, result=64), scalars={}, jobs=[dict(first=0,last=1)])
    if read_control(tt, result, 16)[0]:
        raise ValueError("K/V must be finite")
    return dict(
        scales=scales,
        query_scales=query_scales,
        prefix=prefix,
        residual2=residual2,
        residual4=residual4,
        kv8=tt.reshape(kv8, (4, 1, context, 512)),
        normalized=normalized,
    )
