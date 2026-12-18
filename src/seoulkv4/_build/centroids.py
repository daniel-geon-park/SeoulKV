"""Device grouped-centroid quantization and native Coarse/Fine layouts."""

from seoulkv4._build import centroid_sfpu
from seoulkv4._build.dm import allocate, launch, read_control
from seoulkv4._build.kmeans import jobs

HALF = r"""
auto half_word=[](float x)->uint16_t {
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
};
auto half_float=[](uint16_t x)->float {
    uint32_t exp=(x>>10)&31,m=x&1023u,sign=uint32_t(x&0x8000u)<<16;
    if(!exp) {float v=float(m)*5.9604644775390625e-8f;return sign?-v:v;}
    FloatWord w;w.u=sign|((exp==31?255:exp+112)<<23)|(m<<13);return w.f;
};
"""

ROW_QUANT = HALF + centroid_sfpu.ROW

SORT = r"""
// Positive half magnitudes have the same ordering as recovered FP32 scales.
constexpr uint32_t bins = 0x7c01, page_rows = 64, max_rows_per_job = 1024;
const uint32_t nc = get_compile_time_arg_val(BUILD_CT_NC);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t first = get_arg_val<uint32_t>(BUILD_RT_FIRST) * max_rows_per_job;
const uint32_t last = first + max_rows_per_job < nc ? first + max_rows_per_job : nc;
const uint32_t pages = (nc + page_rows - 1) / page_rows;
const uint32_t counts_addr = base + pages * 256;
const uint32_t inverse_addr = counts_addr + 0x7c10 * 4;
const uint32_t perm_addr = inverse_addr + max_rows_per_job * 4;
auto keys = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto counts = reinterpret_cast<tt_l1_ptr uint32_t*>(counts_addr);
auto ranks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inverse_addr);
uint32_t error = 0;
for (uint32_t p = 0; p < pages; ++p)
    noc_async_read(get_noc_addr(p, ranges), base + p * 256, 256);
noc_async_read_barrier();
for (uint32_t i = 0; i < bins; ++i) counts[i] = 0;
for (uint32_t i = 0; i < nc; ++i) {
    const uint32_t key = keys[i];
    ++counts[key & 0x7fffu];
    error |= key >> 15;
}
uint32_t offset = 0;
for (uint32_t k = 0; k < bins; ++k) {
    const uint32_t n = counts[k];
    counts[k] = offset;
    offset += n;
}
// Equal keys from lower input shards precede all keys owned by this worker.
for (uint32_t i = 0; i < first; ++i) ++counts[keys[i] & 0x7fffu];
for (uint32_t i = first; i < last; ++i) {
    const uint32_t rank = counts[keys[i] & 0x7fffu]++;
    ranks[i-first] = rank;
    const uint32_t addr = perm_addr + (i-first)*64 + (rank%16)*4;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr) = i;
    noc_async_write(addr, get_noc_addr(rank/16, permutation)+(rank%16)*4, 4);
}
for (uint32_t i = first; i < last; i += 16)
    noc_async_write(inverse_addr + (i-first)*4, get_noc_addr(i/16, inverse), 64);
noc_async_write_barrier();
if (first == 0) {
    auto packet = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inverse_addr);
    for (uint32_t k = 0; k < 16; ++k) packet[k] = k == 0 ? error : 0;
    noc_async_write(inverse_addr, get_noc_addr(0, status), 64);
    noc_async_write_barrier();
}
"""

GROUP = HALF + centroid_sfpu.GROUP


MAPS = r"""
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
auto out = reinterpret_cast<uint32_t*>(base);
// A packed physical field index is a bit permutation of the source
// [row, coordinate] index. Fine uses the same word order for one row.
constexpr uint8_t upper_bits[] = {1,4,5,6,7,8,9,10,11,0,12,2,3};
constexpr uint8_t lower_bits[] = {1,4,5,6,7,0,2,3};
auto permute = [](uint32_t i, const uint8_t* bits, uint32_t length) {
    uint32_t source = 0;
    for (uint32_t bit = 0; bit < length; ++bit)
        source |= ((i >> bit) & 1u) << bits[bit];
    return source;
};
for (uint32_t i = 0; i < 8192; ++i) out[i] = permute(i, upper_bits, 13);
noc_async_write(base, get_noc_addr(0, native_map), 32768);
noc_async_write_barrier();
for (uint32_t i = 0; i < 256; ++i) out[i] = permute(i, lower_bits, 8);
noc_async_write(base, get_noc_addr(0, fine_map), 1024);
noc_async_write_barrier();
"""


def build_maps(tt, device):
    maps = {
        "native_map": allocate(tt, device, 1, 8192, tt.uint32),
        "fine_map": allocate(tt, device, 1, 256, tt.uint32),
    }
    launch(tt, device, MAPS, maps, pages=dict(native_map=32768, fine_map=1024),
           scalars={}, jobs=[dict(first=0, last=1)])
    return maps


def build(
    tt, device, source, maps, *, next_seeds=None, inverse=None, group_companion=None
):
    nc = int(source.shape[-2])
    if nc % 32 or not 32 <= nc <= 65536:
        raise ValueError("grouped centroid count must be32-aligned, <=65536")
    grid = device.compute_with_storage_grid_size()
    rows = allocate(tt, device, nc, 256, tt.uint8)
    ranges = allocate(tt, device, (nc + 63) // 64, 64, tt.uint32)
    row_jobs = jobs(device, nc // 16, workers=grid.x * grid.y - int(next_seeds is not None))
    launch(
        tt,
        device,
        ROW_QUANT,
        dict(source=source, rows=rows, ranges=ranges),
        pages=dict(source=512, rows=256, ranges=256),
        scalars={},
        jobs=row_jobs,
        writer_jobs=row_jobs,
        compute=centroid_sfpu.ROW_COMPUTE,
        compute_cbs=centroid_sfpu.buffers(tt),
        compute_uses_jobs=True,
        scratch=64,
        companion=next_seeds,
    )
    permutation = allocate(tt, device, nc // 16, 16, tt.uint32)
    if inverse is None:
        inverse = allocate(tt, device, nc // 16, 16, tt.uint32)
    status = allocate(tt, device, 1, 16, tt.uint32)
    shards = (nc + 1023) // 1024
    workers = grid.x * grid.y
    for start in range(0, shards, workers):
        launch(
            tt,
            device,
            SORT,
            dict(ranges=ranges, permutation=permutation, inverse=inverse, status=status),
            pages=dict(ranges=256, permutation=64, inverse=64, status=64),
            scalars=dict(nc=nc),
            jobs=[dict(first=i) for i in range(start, min(start + workers, shards))],
            scratch=((nc + 63) // 64) * 256 + 0x7c10 * 4 + 1024 * 68,
        )
    if read_control(tt, status, 16)[0]:
        raise ValueError("nonfinite centroids")
    upper_groups = (nc + 63) // 64 * 2
    coarse = dict(
        upper=allocate(tt, device, upper_groups // 2, 4096, tt.uint8, l1=True),
        scales=allocate(tt, device, upper_groups, 64, tt.uint8, l1=True),
        residual=allocate(tt, device, upper_groups, 64, tt.uint8, l1=True),
    )
    fine = dict(
        lower=allocate(tt, device, nc, 64, tt.uint8),
        tables=allocate(tt, device, ((nc // 32 + 15) // 16), 64, tt.uint8, l1=True),
    )
    tensors = dict(
        rows=rows,
        ranges=ranges,
        permutation=permutation,
        **maps,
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
        pages=dict(
            rows=256,
            ranges=256,
            permutation=64,
            native_map=32768,
            fine_map=1024,
            upper=4096,
            scales=64,
            residual=64,
            lower=64,
            tables=64,
        ),
        scalars=dict(nc=nc, upper_groups=upper_groups),
        jobs=[
            dict(job, live=min(job["last"], nc // 32))
            for job in jobs(device, groups, workers=grid.x * grid.y)
        ],
        compute=centroid_sfpu.GROUP_COMPUTE,
        compute_cbs=centroid_sfpu.buffers(tt),
        compute_uses_jobs=True,
        companion=group_companion,
        scratch=65536,
    )
    return coarse, fine, inverse, permutation
