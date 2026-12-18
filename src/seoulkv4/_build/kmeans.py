"""Device spherical Lloyd: tensor-FPU scores and owner-reduced centroid updates."""

import struct

from . import leaf_scoring
from .initialization import make_ids
from .dm import allocate, dataflow_program, launch, repeat_rounds
from . import tiling
from .tiling import TILE_OPERANDS

GATHER_ROWS = r"""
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
        noc_async_read(get_noc_addr(ids[pos%16],source),base+64,512);noc_async_read_barrier();
    } else for(uint32_t d=0;d<256;++d) row[d]=0;
    noc_async_write(base+64,get_noc_addr(i,dest),512);noc_async_write_barrier();
}
"""

GATHER = "const auto& source = keys; const auto& dest = centroids;\n" + GATHER_ROWS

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
constexpr uint32_t batch = 16, dim = 128, key_bytes = dim*sizeof(uint16_t), label_bytes = 64;
constexpr uint32_t count = get_compile_time_arg_val(BUILD_CT_COUNT);
constexpr uint32_t cfirst = get_compile_time_arg_val(BUILD_CT_CFIRST);
const uint32_t worker = get_arg_val<uint32_t>(BUILD_RT_WORKER);
const uint32_t dim_first = get_arg_val<uint32_t>(BUILD_RT_DIM_FIRST);
const uint32_t first = get_arg_val<uint32_t>(BUILD_RT_FIRST), last = get_arg_val<uint32_t>(BUILD_RT_LAST);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t lab_base = base + batch*key_bytes, sum_base = lab_base + batch*label_bytes;
const uint32_t cnt_base = sum_base + count*dim*sizeof(float);
auto keys_in = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lab_base);
auto sum = reinterpret_cast<volatile tt_l1_ptr float*>(sum_base);
auto cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_base);
for (uint32_t d = 0; d < count*dim; ++d) sum[d] = 0;
for (uint32_t d = 0; d < count*16; ++d) cnt[d] = 0;
for (uint32_t r = first; r < last; r += batch) {
    const uint32_t n = last-r < batch ? last-r : batch;
    for (uint32_t j = 0; j < n; ++j) {
        noc_async_read(get_noc_addr(r+j, labels), lab_base+j*label_bytes, label_bytes);
        noc_async_read(get_noc_addr(r+j, keys, dim_first*sizeof(uint16_t)), base+j*key_bytes, key_bytes);
    }
    noc_async_read_barrier();
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t id = ids[j*16];
        if (id < cfirst || id >= cfirst+count) continue;
        const uint32_t c = id-cfirst;
        for (uint32_t d = 0; d < dim; ++d) sum[c*dim+d] += from_bf16(keys_in[j*dim+d]);
        if (dim_first == 0) ++cnt[c*16];
    }
}
for (uint32_t c = 0; c < count; ++c) {
    noc_async_write(sum_base+c*dim*sizeof(float),
                    get_noc_addr(worker*count+c, sums, dim_first*sizeof(float)), dim*sizeof(float));
    if (dim_first == 0) noc_async_write(cnt_base+c*64, get_noc_addr(worker*count+c, counts), 64);
}
noc_async_write_barrier();
"""

FINALIZE = r"""
const uint32_t count=get_compile_time_arg_val(BUILD_CT_COUNT),cfirst=get_compile_time_arg_val(BUILD_CT_CFIRST);
const uint32_t workers=get_compile_time_arg_val(BUILD_CT_WORKERS),base=get_write_ptr(BUILD_SCRATCH);
auto sum=reinterpret_cast<volatile tt_l1_ptr float*>(base);
constexpr uint32_t batch = 8;
const uint32_t inputs = base + 1024, counts_in = inputs + batch*1024;
const uint32_t output_row = counts_in + batch*64;
auto input = reinterpret_cast<volatile tt_l1_ptr float*>(inputs);
auto cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts_in);
auto row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(output_row);
for(uint32_t c=get_arg_val<uint32_t>(BUILD_RT_FIRST);c<get_arg_val<uint32_t>(BUILD_RT_LAST);++c) {
    for(uint32_t d=0;d<256;++d) sum[d]=0;
    uint32_t n=0;
    for (uint32_t w = 0; w < workers; w += batch) {
        const uint32_t len = workers-w < batch ? workers-w : batch;
        for (uint32_t j = 0; j < len; ++j) {
            const uint32_t page = (w+j)*count+c;
            noc_async_read(get_noc_addr(page, sums), inputs+j*1024, 1024);
            noc_async_read(get_noc_addr(page, counts), counts_in+j*64, 64);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < len; ++j) {
            n += cnt[j*16];
            for (uint32_t d = 0; d < 256; ++d) sum[d] += input[j*256+d];
        }
    }
    if(!n) {
        noc_async_read(get_noc_addr(cfirst+c,previous),output_row,512);noc_async_read_barrier();
    } else {
        float norm=0;
        for(uint32_t d=0;d<256;++d) {sum[d]/=float(n);norm+=sum[d]*sum[d];}
        FloatWord epsilon; epsilon.u=get_compile_time_arg_val(BUILD_CT_EPSILON_BITS);
        float inv=invnorm(norm,epsilon.f);
        for(uint32_t d=0;d<256;++d) row[d]=to_bf16(sum[d]*inv);
    }
    noc_async_write(output_row,get_noc_addr(cfirst+c,output),512);noc_async_write_barrier();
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
    out = allocate(tt, device, int(previous.shape[-2]), 256, tt.bfloat16)
    updates = _update_programs(tt, device, x, labels, previous, out, epsilon)
    repeat_rounds(tt, device, updates, 1)
    return out


def _update_programs(tt, device, x, labels, previous, out, epsilon):
    """Bind partial and final reductions to a shared, per-call scratch allocation."""
    padded = int(previous.shape[-2])
    work = jobs(device, int(x.shape[-2]))
    workers = len(work)
    grid = device.compute_with_storage_grid_size()
    scratch_rows = workers * min(128, padded)
    sums = allocate(tt, device, scratch_rows, 256, tt.float32)
    counts = allocate(tt, device, scratch_rows, 16, tt.uint32)
    partial_io = dict(keys=x, labels=labels, sums=sums, counts=counts)
    final_io = dict(sums=sums, counts=counts, previous=previous, output=out)
    programs = []
    for start in range(0, padded, 128):
        count = min(128, padded - start)
        partial = dataflow_program(
            tt,
            device,
            PARTIAL_UPDATE,
            partial_io,
            pages=dict(keys=512, labels=64, sums=1024, counts=64),
            scalars=dict(count=count, cfirst=start),
            # Preserve the exact row reduction on each shard while the two
            # RISCs accumulate disjoint 128-coordinate halves in parallel.
            jobs=[dict(j, worker=w, dim_first=0) for w, j in enumerate(work)],
            writer_jobs=[dict(j, worker=w, dim_first=128) for w, j in enumerate(work)],
            scratch=16 * (256 + 64) + count * (512 + 64),
        )
        finalize = dataflow_program(
            tt,
            device,
            FINALIZE,
            final_io,
            pages=dict(sums=1024, counts=64, previous=512, output=512),
            scalars=dict(
                count=count,
                cfirst=start,
                workers=workers,
                epsilon_bits=struct.unpack("<I", struct.pack("<f", epsilon))[0],
            ),
            jobs=jobs(device, count, workers=grid.x * grid.y),
        )
        programs.append(partial)
        programs.append(finalize)
    return programs


def spherical(
    tt,
    device,
    x,
    nc,
    *,
    iterations,
    seed,
    initial_ids=None,
    id_offset=0,
    epsilon=1e-9,
    partition_only=False,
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
    center_tiles = tt.to_layout(c, tt.TILE_LAYOUT, pad_value=0)
    group = leaf_scoring.ScoreGroup(key_tiles, center_tiles, labels, n, nc)
    if iterations == 0:
        leaf_scoring.score(tt, device, [group], ranges, top_one=partition_only)
        return c, labels

    assignment = leaf_scoring.score_program(tt, device, [group], ranges, top_one=True)
    # The previous row is only read for an empty centroid, by its sole writer.
    # Other centroids depend exclusively on sums from the finished assignment.
    updates = _update_programs(tt, device, x, labels, c, c, epsilon)
    padded = int(c.shape[-2])
    operands = dict(rows=c, tiles=center_tiles)
    tile_args = dict(
        src=c.buffer_address(), dst=center_tiles.buffer_address(), rows_count=padded
    )
    retile = dataflow_program(
        tt,
        device,
        TILE_OPERANDS,
        operands,
        pages=dict(rows=512, tiles=2048),
        scalars={},
        jobs=jobs(
            device, padded // 32, workers=grid.x * grid.y, extra=lambda _: tile_args
        ),
        scratch=64,
        compute=tiling.COMPUTE,
        compute_cbs=tiling.buffers(tt),
        compute_uses_jobs=True,
    )
    final_assignment = (
        assignment
        if partition_only
        else leaf_scoring.score_program(tt, device, [group], ranges)
    )
    repeat_rounds(
        tt,
        device,
        [assignment, *updates, retile],
        iterations,
        last_program=final_assignment,
    )
    return c, labels
