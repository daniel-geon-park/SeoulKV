"""Device grouped-centroid quantization and native Coarse/Fine layouts."""

from seoulkv4._build import centroid_sfpu
from .centroid_sort import stable_order
from seoulkv4._build.dm import allocate, launch, read_control
from seoulkv4._build.kmeans import jobs

HALF = r"""
inline uint16_t half_word(float x) {
    FloatWord w;w.f=x;uint32_t sign=(w.u>>16)&0x8000u,exp=(w.u>>23)&255,m=w.u&0x7fffffu;
    if(exp==255) return uint16_t(sign|(m?0x7e00u:0x7c00u));
    int e=int(exp)-112;
    if(e>=31) return uint16_t(sign|0x7c00u);
    if(e < -10) return uint16_t(sign);
    uint32_t q,rem,tie;
    if(e<=0) {m|=0x800000u;uint32_t shift=uint32_t(14-e);q=m>>shift;rem=m&((1u<<shift)-1);tie=1u<<(shift-1);}
    else {q=(uint32_t(e)<<10)|(m>>13);rem=m&8191u;tie=4096;}
    if(rem>tie || (rem==tie && (q&1u))) ++q;
    return uint16_t(sign|q);
}
inline float half_float(uint16_t x) {
    uint32_t exp=(x>>10)&31,m=x&1023u,sign=uint32_t(x&0x8000u)<<16;
    if(!exp) {float v=float(m)*5.9604644775390625e-8f;return sign?-v:v;}
    FloatWord w;w.u=sign|((exp==31?255:exp+112)<<23)|(m<<13);return w.f;
}
"""

ROW_QUANT = centroid_sfpu.ROW
GROUP = centroid_sfpu.GROUP


def build(
    tt,
    device,
    source,
    *,
    dim=256,
    next_seeds=None,
    seed_cores=0,
    inverse=None,
    group_companion=None,
    queue=None,
):
    nc = int(source.shape[-2])
    if nc % 32 or not 32 <= nc <= 65536:
        raise ValueError("grouped centroid count must be32-aligned, <=65536")
    grid = device.compute_with_storage_grid_size()
    rows = allocate(tt, device, nc, 256, tt.uint8)
    ranges = allocate(tt, device, (nc + 63) // 64, 64, tt.uint32)
    row_jobs = jobs(device, nc // 16, workers=grid.x * grid.y - seed_cores)
    launch(
        tt,
        device,
        ROW_QUANT,
        dict(source=source, rows=rows, ranges=ranges),
        preamble=HALF,
        queue=queue,
        pages=dict(source=2 * int(source.shape[-1]), rows=256, ranges=256),
        scalars=dict(dim=dim),
        jobs=row_jobs,
        writer_jobs=row_jobs,
        compute=centroid_sfpu.ROW_COMPUTE,
        compute_cbs=centroid_sfpu.buffers(tt),
        compute_uses_jobs=True,
        scratch=64,
        companion=next_seeds,
    )
    # Radix sort writes both tables in four-byte fragments. Distribute
    # their 64-byte pages across L1 for the following GROUP and HISTO.
    permutation = allocate(tt, device, nc // 16, 16, tt.uint32, l1=True)
    if inverse is None:
        inverse = allocate(tt, device, nc // 16, 16, tt.uint32, l1=True)
    status = allocate(tt, device, 1, 16, tt.uint32)
    stable_order(
        tt,
        device,
        nc=nc,
        ranges=ranges,
        inverse=inverse,
        permutation=permutation,
        status=status,
        queue=queue,
    )
    if queue is not None:
        queue.status("centroids", status)
    elif read_control(tt, status, 16)[0]:
        raise ValueError("nonfinite centroids")
    from seoulkv4._spec import fine_page_bytes

    lower_page = fine_page_bytes(dim // 4)
    upper_groups = (nc + 63) // 64 * 2
    coarse = dict(
        upper=allocate(tt, device, upper_groups // 2, 16 * dim, tt.uint8, l1=True),
        scales=allocate(tt, device, upper_groups, 64, tt.uint8, l1=True),
        residual=allocate(tt, device, upper_groups, 64, tt.uint8, l1=True),
    )
    fine = dict(
        lower=allocate(tt, device, nc * (dim // 4) // lower_page, lower_page, tt.uint8),
        tables=allocate(tt, device, ((nc // 32 + 15) // 16), 64, tt.uint8, l1=True),
    )
    tensors = dict(
        rows=rows,
        ranges=ranges,
        permutation=permutation,
        **coarse,
        lower=fine["lower"],
        tables=fine["tables"],
    )
    # Each group owns 32 rows, one scale word and disjoint packed fields.
    groups = ((nc // 32 + 15) // 16) * 16
    launch(
        tt,
        device,
        GROUP,
        tensors,
        preamble=HALF,
        queue=queue,
        pages=dict(
            rows=256,
            ranges=256,
            permutation=64,
            upper=16 * dim,
            scales=64,
            residual=64,
            lower=lower_page,
            tables=64,
        ),
        scalars=dict(nc=nc, upper_groups=upper_groups, dim=dim, page=lower_page),
        jobs=[
            dict(job, live=min(job["last"], nc // 32))
            for job in jobs(device, groups, workers=grid.x * grid.y)
        ],
        compute=f"#define SKV4_DIM {dim}\n" + centroid_sfpu.GROUP_COMPUTE,
        compute_cbs=centroid_sfpu.buffers(tt),
        compute_uses_jobs=True,
        companion=group_companion,
        scratch=192 + 3 * 64,
    )
    return coarse, fine, inverse, permutation
