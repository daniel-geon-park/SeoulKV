"""TT dataflow primitives for exact key planes, FP8 records and scale tiles."""

from seoulkv4._spec import dense_pages, middle_page_bytes, page_bytes
from seoulkv4._build import vector_codec
from seoulkv4._build.dm import allocate, launch, read_control
from seoulkv4._build.kmeans import jobs as parallel_jobs
from seoulkv4._kernels.query_prepare import abi as query_abi

UNTILE = r"""
constexpr uint32_t dim=get_compile_time_arg_val(BUILD_CT_DIM);
const uint32_t context=get_compile_time_arg_val(BUILD_CT_CONTEXT),blocks=(context+31)/32;
const uint32_t base=get_write_ptr(BUILD_SCRATCH);
auto tiles=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
auto rows=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base+16384);
for(uint32_t b=get_arg_val<uint32_t>(BUILD_RT_FIRST);b<get_arg_val<uint32_t>(BUILD_RT_LAST);++b) {
    for(uint32_t t=0;t<dim/32;++t)noc_async_read(source.get_noc_addr(b*(dim/32)+t),base+t*2048,2048);
    noc_async_read_barrier();
    const uint32_t head=b/blocks,first=(b%blocks)*32;
    for(uint32_t r=0;r<32 && first+r<context;++r) {
        for(uint32_t d=0;d<dim;++d) {
            const uint32_t face=(r/16)*2+(d%32)/16;
            rows[r*256+d]=tiles[(d/32)*1024+face*256+(r%16)*16+d%16];
        }
        noc_async_write(base+16384+r*512,output.get_noc_addr(head*context+first+r),dim*2);
    }
    noc_async_write_barrier();
}
"""


def row_storage(tt, device, source):
    """Reorder BF16 words without PACK's signed-zero canonicalization."""
    context, dim = tuple(source.shape)[-2:]
    if source.layout == tt.ROW_MAJOR_LAYOUT:
        return tt.reshape(source, (4 * context, dim))
    out = allocate(tt, device, 4 * context, dim, tt.bfloat16)
    launch(
        tt,
        device,
        UNTILE,
        dict(source=source, output=out),
        pages=dict(source=2048, output=dim * 2),
        scalars=dict(context=context, dim=dim),
        jobs=parallel_jobs(device, 4 * ((context + 31) // 32)),
    )
    return out


def _coordinate_max(tt, keys, context, *, retain=None):
    """BF16 height reduction uses Blackhole GMPOOL for exact magnitudes."""
    # Each width tile is independent. Four splits per head expose 128 work
    # items at 128K. Avoid splitting across head boundaries for ragged inputs.
    splits = 4 if context >= 128 and context % 128 == 0 else 1
    rows = tt.reshape(keys, (4, splits, context // splits, keys.shape[-1]))
    tiles = tt.to_layout(rows, tt.TILE_LAYOUT, pad_value=0)
    absolute = tt.abs(tiles)
    maxima = tt.max(absolute, dim=-2, keepdim=True)
    flat = tt.to_layout(maxima, tt.ROW_MAJOR_LAYOUT)
    if retain is not None:
        retain[:] = [rows, tiles, absolute, maxima, flat]
    return tt.reshape(flat, (4 * splits, keys.shape[-1])), splits


SCALE = r"""
constexpr uint32_t dim=get_compile_time_arg_val(BUILD_CT_DIM);
const uint32_t head=get_arg_val<uint32_t>(BUILD_RT_HEAD), base=get_write_ptr(BUILD_SCRATCH);
auto input=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
auto output=reinterpret_cast<volatile tt_l1_ptr float*>(base+1024);
auto packet=reinterpret_cast<volatile tt_l1_ptr float*>(base+2048);
for(uint32_t d=0;d<256;++d) output[d]=0;
const uint32_t shards = get_compile_time_arg_val(BUILD_CT_SHARDS);
for(uint32_t shard=0;shard<shards;++shard) {
    noc_async_read(partials.get_noc_addr(head*shards+shard),base,dim*2);noc_async_read_barrier();
    for(uint32_t d=0;d<dim;++d) {
        const float v=from_bf16(input[d]);
        if(v>output[d]) output[d]=v;
    }
}
for(uint32_t d=0;d<256;++d) if(output[d]<1e-9f) output[d]=1e-9f;
noc_async_write(base+1024,scales.get_noc_addr(head),1024);
constexpr uint32_t faces = get_compile_time_arg_val(BUILD_CT_SCALE_FACES);
constexpr uint32_t page_bytes = get_compile_time_arg_val(BUILD_CT_SCALE_PAGE_BYTES);
static_assert(page_bytes == 4 * 16 * sizeof(float));
for (uint32_t face = 0; face < faces; ++face) {
    // Separate staging slices keep all page writes live until the barrier.
    for (uint32_t row = 0; row < 4; ++row)
        for (uint32_t col = 0; col < 16; ++col)
            packet[face * 64 + row * 16 + col] = output[face * 16 + col];
    noc_async_write(base + 2048 + face * page_bytes,
                    query_scales.get_noc_addr(head * faces + face), page_bytes);
}
noc_async_write_barrier();
"""

ENCODE = vector_codec.ENCODE


REDUCE_ERRORS = r"""
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
auto packet = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
uint32_t error = 0;
for (uint32_t i = 0; i < get_compile_time_arg_val(BUILD_CT_PACKETS); ++i) {
    noc_async_read(flags.get_noc_addr(i), base, 64);
    noc_async_read_barrier();
    error |= packet[0];
}
packet[0] = error;
noc_async_write(base, result.get_noc_addr(0), 64);
noc_async_write_barrier();
"""


def prepare(tt, device, k, v, *, r0, r1, queue=None):
    """Device-only encoding. Original K/V remain caller-owned."""
    context, dim = tuple(k.shape)[-2:]
    k = row_storage(tt, device, k)
    v = row_storage(tt, device, v)
    grid = device.compute_with_storage_grid_size()
    shards = min(context, grid.x * grid.y // 4)
    packets = 4 * shards
    if queue is None:
        partials, splits = _coordinate_max(tt, k, context)
    else:
        splits = 4 if context >= 128 and context % 128 == 0 else 1
        partials = allocate(tt, device, 4 * splits, dim, tt.bfloat16)

        temporaries = []

        def refresh():
            maxima, _ = _coordinate_max(tt, k, context, retain=temporaries)
            tt.copy(maxima, partials)

        queue.add(refresh)
    status = allocate(tt, device, packets, 16, tt.uint32)

    work = [
        dict(
            head=h,
            shard=s,
            first=context * s // shards,
            last=context * (s + 1) // shards,
        )
        for h in range(4)
        for s in range(shards)
    ]

    scales = allocate(tt, device, 4, 256, tt.float32)
    query_scales = allocate(tt, device, *query_abi.SCALE_SHAPE, tt.uint8, l1=True)
    launch(
        tt,
        device,
        SCALE,
        dict(partials=partials, scales=scales, query_scales=query_scales),
        queue=queue,
        pages=dict(
            partials=2 * dim, scales=1024, query_scales=query_abi.SCALE_PAGE_BYTES
        ),
        scalars=dict(
            shards=splits,
            dim=dim,
            scale_faces=query_abi.SCALE_FACES_PER_GROUP,
            scale_page_bytes=query_abi.SCALE_PAGE_BYTES,
        ),
        scratch=2048 + query_abi.SCALE_FACES_PER_GROUP * query_abi.SCALE_PAGE_BYTES,
        jobs=[dict(head=h) for h in range(4)],
    )
    prefix = allocate(tt, device, 4 * context, 64, tt.uint8)
    p2, p4 = middle_page_bytes(dim // 4), page_bytes(dim // 2)
    residual2 = allocate(tt, device, context * dim // p2, p2, tt.uint8)
    residual4 = allocate(tt, device, 2 * context * dim // p4, p4, tt.uint8)
    pairs = dense_pages(context - r1 + r0)
    kv8 = allocate(tt, device, 2 * context, 2 * dim, tt.fp8_e4m3)
    dense_k = allocate(tt, device, 4 * pairs, 2 * dim, tt.fp8_e4m3)
    # Lloyd uses one head at a time. Keep the four destinations as first-
    # class operands so the trace owns them without a full-layer slice.
    normalized = tuple(
        allocate(tt, device, r1 - r0, dim, tt.bfloat16) for _ in range(4)
    )
    heads = {f"normalized{h}": rows for h, rows in enumerate(normalized)}
    tensors = dict(
        keys=k,
        values=v,
        scales=scales,
        prefix=prefix,
        residual2=residual2,
        residual4=residual4,
        kv8=kv8,
        dense_k=dense_k,
        **heads,
        status=status,
    )
    launch(
        tt,
        device,
        ENCODE,
        tensors,
        queue=queue,
        pages=dict(
            keys=2 * dim,
            values=2 * dim,
            scales=1024,
            prefix=64,
            residual2=p2,
            residual4=p4,
            kv8=2 * dim,
            dense_k=2 * dim,
            **{name: 2 * dim for name in heads},
            status=64,
        ),
        scalars=dict(
            context=context, r0=r0, r1=r1, shards=shards, dim=dim, p2=p2, p4=p4
        ),
        jobs=work,
        writer_jobs=work,
        compute=vector_codec.COMPUTE,
        head_dim=dim,
        compute_cbs=vector_codec.buffers(tt),
        compute_uses_jobs=True,
        # A one-page input alone still lost a V stripe on repeated whole-layer
        # trace replay. Protect both Dst halves until the quartet is packed.
        dst_full_sync=True,
        scratch=3072,
    )
    result = allocate(tt, device, 1, 16, tt.uint32)
    launch(
        tt,
        device,
        REDUCE_ERRORS,
        dict(flags=status, result=result),
        queue=queue,
        pages=dict(flags=64, result=64),
        scalars=dict(packets=packets),
        jobs=[dict(first=0, last=1)],
    )
    if queue is not None:
        queue.status("K/V", result)
    elif read_control(tt, result, 16)[0]:
        raise ValueError("K/V must be finite")
    return dict(
        scales=scales,
        query_scales=query_scales,
        prefix=prefix,
        residual2=residual2,
        residual4=residual4,
        kv8=tt.reshape(kv8, (4, 1, context // 2, 2 * dim)),
        dense_k=tt.reshape(dense_k, (4, 1, pairs, 2 * dim)),
        normalized=normalized,
    )
