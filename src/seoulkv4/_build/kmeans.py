"""Device spherical Lloyd: tensor-FPU scores and owner-reduced centroid updates."""


from . import coarse_fold, coarse_reduce, coarse_scatter, leaf_scoring
from .initialization import make_ids
from .dm import allocate, dataflow_program, launch, repeat_rounds
from . import tiling
from .tiling import TILE_OPERANDS

GATHER_BATCH = 32


def gather_scratch(dim):
    # An unaligned group of 32 IDs may touch three 64-byte pages.
    return (GATHER_BATCH // 16 + 1) * 64 + GATHER_BATCH * 2 * dim


GATHER_ROWS = f"constexpr uint32_t batch = {GATHER_BATCH};\n" + r"""
constexpr uint32_t bytes = 2*SKV4_DIM, pages = batch/16 + 1;
static_assert(MEM_ZEROS_SIZE >= bytes);
const uint32_t base = get_write_ptr(BUILD_SCRATCH), data = base + pages*64;
const auto ids = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(base);
const uint32_t live=LEAF_ARG(BUILD_RT_LIVE);
const uint32_t first=LEAF_ARG(BUILD_RT_FIRST),last=LEAF_ARG(BUILD_RT_LAST);
#ifdef BUILD_RT_KEY_ROW
const uint32_t key_row = LEAF_ARG(BUILD_RT_KEY_ROW);
const uint32_t center_row = LEAF_ARG(BUILD_RT_CENTER_ROW);
#else
constexpr uint32_t key_row = 0, center_row = 0;
#endif
const uint32_t offset = LEAF_ARG(BUILD_RT_ID_OFFSET);
for (uint32_t r = first; r < last; r += batch) {
    const uint32_t size = last - r < batch ? last - r : batch;
    const uint32_t count = r >= live ? 0 : (live - r < size ? live - r : size);
    const uint32_t pos = offset + r, skip = pos % 16;
    if (count) {
        for (uint32_t p = 0; p*16 < skip + count; ++p)
            noc_async_read(indices.get_noc_addr(pos/16+p), base+64*p, 64);
        noc_async_read_barrier();
    }
    for (uint32_t i = 0; i < size; ++i) {
        const auto addr = i < count ? source.get_noc_addr(key_row+ids[skip+i])
                                    : get_noc_addr(MEM_ZEROS_BASE);
        noc_async_read(addr, data+bytes*i, bytes);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < size; ++i)
        noc_async_write<bytes>(data+bytes*i, dest.get_noc_addr(center_row+r+i), bytes);
    noc_async_write_barrier();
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
    noc_async_read(scores.get_noc_addr(r),base,width*4);noc_async_read_barrier();
    uint32_t a=0,b=0,ai=0,bi=0;
    for(uint32_t c=0;c<live;++c) {
        uint32_t bits=values[c];
        uint32_t v=(bits&0x80000000u)?~bits:(bits^0x80000000u);
        if(v>a) {b=a;bi=ai;a=v;ai=c;} else if(v>b) {b=v;bi=c;}
    }
    labels[0]=ai;labels[1]=bi;
    noc_async_write(out,output.get_noc_addr(get_arg_val<uint32_t>(BUILD_RT_OFFSET)+r),64);noc_async_write_barrier();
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


def gather(tt, device, x, indices, nc, *, offset=0, queue=None):
    padded = (nc + 31) // 32 * 32
    dim = int(x.shape[-1])
    centroids = allocate(tt, device, padded, dim, tt.bfloat16)
    launch(
        tt,
        device,
        GATHER,
        dict(keys=x, indices=indices, centroids=centroids),
        queue=queue,
        head_dim=dim,
        pages=dict(keys=2 * dim, indices=64, centroids=2 * dim),
        scalars={},
        scratch=gather_scratch(dim),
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
        xx = tt.slice(x, (start, 0), (end, int(x.shape[-1])))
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
    out = allocate(tt, device, int(previous.shape[-2]), int(previous.shape[-1]), tt.bfloat16)
    tiles = tt.to_layout(x, tt.TILE_LAYOUT, pad_value=0)
    updates = _update_programs(tt, device, tiles, labels, previous, out, epsilon)
    repeat_rounds(tt, device, updates, 1)
    return out


def _update_programs(
    tt, device, x, labels, previous, out, epsilon, *,
    packed_ids=False, rows=None, queue=None,
):
    """Bind partial and final reductions to a shared, per-call scratch allocation."""
    padded, dim = tuple(previous.shape)[-2:]
    # Reusable tiled allocations include the padded tail. Never gather it.
    source = rows if rows is not None else x
    work = jobs(device, int(source.shape[-2]))
    workers = len(work)
    # Shard ends need not be tile aligned. Each tile has one label page
    # and four private pass counts shared across the full coordinate width.
    tiles = max((j["last"] + 31) // 32 - j["first"] // 32 for j in work)
    if packed_ids and (padded > 128 or tiles > 64):
        raise ValueError("Packed Coarse assignment exceeds the worker route capacity")
    # A 128K partition spans at most 39 key blocks per worker. Retain
    # these through every 32-center group within the existing L1 budget.
    cached_blocks = tiles if packed_ids and padded > 32 and tiles <= 40 else 0
    cache = f"#define COARSE_RETAIN_KEYS {int(bool(cached_blocks))}\n"
    route_bytes = tiles * (64 + 4 * 4) if packed_ids else 32 * 64
    grid = device.compute_with_storage_grid_size()
    scratch_rows = workers * min(128, padded)
    if packed_ids and queue is not None:
        sums, counts = queue.coarse_buffers(scratch_rows, dim)
    else:
        sums = allocate(tt, device, scratch_rows, dim, tt.float32)
        counts = allocate(tt, device, scratch_rows, 16, tt.uint32)
    partial_io = dict(keys=x, labels=labels, sums=sums, counts=counts)
    final_io = dict(sums=sums, counts=counts, previous=previous, output=out)
    programs = []
    for start in range(0, padded, 128):
        count = min(128, padded - start)
        if packed_ids and rows is not None:
            partial = coarse_scatter.program(
                tt, device, rows, labels, sums, counts, count, work, tiles
            )
        else:
            partial = dataflow_program(
                tt,
                device,
                coarse_reduce.DATAFLOW,
                partial_io,
                head_dim=dim,
                pages=dict(keys=2048, labels=64, sums=4 * dim, counts=64),
                scalars=dict(count=count, cfirst=start),
                jobs=[dict(j, worker=w, groups=count // 32) for w, j in enumerate(work)],
                scratch=count * 64 + route_bytes,
                preamble=cache + f"#define COARSE_PACKED_IDS {int(packed_ids)}\n",
                compute=cache + coarse_reduce.COMPUTE,
                compute_cbs=coarse_reduce.buffers(tt, dim, cached_blocks),
                dst_full_sync=dim > 128,
                compute_uses_jobs=True,
            )
        fold_work = jobs(
            device, count, workers=grid.x * grid.y, extra=lambda _: dict(parts=workers)
        )
        finalize = dataflow_program(
            tt,
            device,
            coarse_fold.DATAFLOW,
            final_io,
            head_dim=dim,
            pages=dict(sums=4 * dim, counts=64, previous=2 * dim, output=2 * dim),
            scalars=dict(
                count=count,
                cfirst=start,
                workers=workers,
            ),
            jobs=fold_work,
            writer_jobs=fold_work,
            scratch=workers * 64 + 512,
            compute=coarse_fold.compute(epsilon),
            compute_cbs=coarse_fold.buffers(tt),
            compute_uses_jobs=True,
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
    compact_output=False,
    head_dim=256,
    queue=None,
):
    if initial_ids is None:
        initial_ids = make_ids(tt, device, keys=int(x.shape[-2]), leaves=nc, seed=seed)
    c = gather(tt, device, x, initial_ids, nc, offset=id_offset, queue=queue)
    n = int(x.shape[-2])
    key_tiles = (
        queue.tiles(x) if queue else tt.to_layout(x, tt.TILE_LAYOUT, pad_value=0)
    )
    grid = device.compute_with_storage_grid_size()
    blocks = (n + 31) // 32
    # At most 64 label pages per worker, including a partial first page.
    packed_ids = partition_only and nc <= 128 and blocks <= grid.x * grid.y * 63
    retain_ids = packed_ids and compact_output and iterations > 0
    # Only the compact Coarse case keeps both the small codebook and
    # its page of IDs per 32 keys in L1 across the Lloyd iterations.
    labels = allocate(
        tt, device, blocks if retain_ids else n, 16, tt.uint32, l1=retain_ids
    )
    work = jobs(device, blocks, workers=grid.x * grid.y)
    ranges = [(0, job["first"], job["last"]) for job in work]
    center_tiles = (
        queue.tiles(c, l1=retain_ids)
        if queue
        else tt.to_layout(
            c, tt.TILE_LAYOUT, pad_value=0,
            memory_config=tt.L1_MEMORY_CONFIG if retain_ids else tt.DRAM_MEMORY_CONFIG,
        )
    )
    group = leaf_scoring.ScoreGroup(key_tiles, center_tiles, labels, n, nc, head_dim=head_dim)
    if iterations == 0:
        leaf_scoring.score(tt, device, [group], ranges, top_one=partition_only)
        return c, labels

    assignment = leaf_scoring.score_program(
        tt, device, [group], ranges, top_one=True, packed_ids=packed_ids
    )
    # The previous row is only read for an empty centroid, by its sole writer.
    # Other centroids depend exclusively on sums from the finished assignment.
    updates = _update_programs(
        tt, device, key_tiles, labels, c, c, epsilon,
        packed_ids=packed_ids, rows=x, queue=queue,
    )
    padded = int(c.shape[-2])
    operands = dict(rows=c, tiles=center_tiles)
    tile_args = dict(
        src=c.buffer_address(), dst=center_tiles.buffer_address(), rows_count=padded
    )
    tile_work = jobs(
        device, padded // 32, workers=grid.x * grid.y, extra=lambda _: tile_args
    )
    retile = dataflow_program(
        tt,
        device,
        TILE_OPERANDS,
        operands,
        head_dim=head_dim,
        pages=dict(rows=2 * head_dim, tiles=2048),
        scalars={},
        jobs=tile_work,
        writer_jobs=tile_work,
        scratch=64,
        compute=tiling.COMPUTE,
        compute_cbs=tiling.buffers(tt, head_dim),
        compute_uses_jobs=True,
    )
    final_assignment = (
        assignment
        if partition_only and (retain_ids or not packed_ids)
        else leaf_scoring.score_program(tt, device, [group], ranges, top_one=partition_only)
    )
    repeat_rounds(
        tt,
        device,
        [assignment, *updates, retile],
        iterations,
        last_program=final_assignment,
        queue=queue,
    )
    return c, labels
