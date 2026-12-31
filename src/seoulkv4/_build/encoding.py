"""TT dataflow primitives for exact key planes, FP8 records and scale tiles."""

from math import prod

from seoulkv4._spec import dense_pages, middle_page_bytes, page_bytes
from seoulkv4._build import vector_codec
from seoulkv4._kernels.common.seoulkv4_cluster_blocks import PREFIX_BLOCK_ROWS
from seoulkv4._build.coordinate_max import partial_maxima as _coordinate_max
from seoulkv4._build.dm import allocate, launch, read_control
from seoulkv4._build.kmeans import jobs as parallel_jobs
from seoulkv4._kernels.query_prepare import abi as query_abi

UNTILE = r"""
constexpr uint32_t dim = get_compile_time_arg_val(BUILD_CT_DIM);
constexpr uint32_t context = get_compile_time_arg_val(BUILD_CT_CONTEXT);
constexpr uint32_t height = get_compile_time_arg_val(BUILD_CT_TILE_H);
constexpr uint32_t width = get_compile_time_arg_val(BUILD_CT_TILE_W);
constexpr uint32_t fh = get_compile_time_arg_val(BUILD_CT_FACE_H);
constexpr uint32_t fw = get_compile_time_arg_val(BUILD_CT_FACE_W);
constexpr uint32_t pitch = get_compile_time_arg_val(BUILD_CT_TILES_PER_ROW);
constexpr uint32_t stride = get_compile_time_arg_val(BUILD_CT_TILES_PER_HEAD);
constexpr uint32_t rows_per_page = get_compile_time_arg_val(BUILD_CT_ROWS_PER_PAGE);
constexpr bool swap_faces = get_compile_time_arg_val(BUILD_CT_SWAP_FACES);
constexpr bool transpose = get_compile_time_arg_val(BUILD_CT_TRANSPOSE);
constexpr uint32_t blocks = (context + height - 1) / height;
constexpr uint32_t bytes = 2 * height * width;
// Even a 1x16 BF16 DRAM tile starts on its own aligned line.
constexpr uint32_t slot = bytes < 64 ? 64 : bytes;
static_assert((dim % width) == 0 && dim / width * slot <= 16384 && height <= 32);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
auto tiles = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
auto rows = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + 16384);
for (uint32_t b = get_arg_val<uint32_t>(BUILD_RT_FIRST); b < get_arg_val<uint32_t>(BUILD_RT_LAST); ++b) {
    const uint32_t head = b / blocks, block = b % blocks;
    const uint32_t first_tile = head * stride + block * pitch;
    for (uint32_t t = 0; t < dim / width; ++t)
        noc_async_read(source.get_noc_addr(first_tile + t), base + t * slot, bytes);
    noc_async_read_barrier();
    const uint32_t first = block * height;
    for (uint32_t r = 0; r < height && first + r < context; ++r) {
        for (uint32_t d = 0; d < dim; ++d) {
            const uint32_t y = r / fh, x = (d % width) / fw;
            const uint32_t face = swap_faces ? x * (height / fh) + y : y * (width / fw) + x;
            const uint32_t pos = transpose ? (d % fw) * fh + r % fh : (r % fh) * fw + d % fw;
            rows[r * 256 + d] = tiles[(d / width) * (slot / 2) + face * fh * fw + pos];
        }
        const uint32_t row = head * context + first + r;
        const auto dst = output.get_noc_addr(row / rows_per_page) + (row % rows_per_page) * dim * 2;
        noc_async_write(base + 16384 + r * 512, dst, dim * 2);
    }
    noc_async_write_barrier();
}
"""


_TILED_QUERY = r"""
// Read both faces at the actual logical row, including lower faces and
// later tiles. Cover whole aligned pairs even for one live BF16 row.
constexpr uint32_t dim = get_compile_time_arg_val(BUILD_CT_DIM);
constexpr uint32_t pitch = get_compile_time_arg_val(BUILD_CT_TILES_PER_ROW);
constexpr uint32_t rows = get_compile_time_arg_val(BUILD_CT_ROWS_PER_PAGE);
constexpr uint32_t gather = ((rows + 1) / 2) * 64;
const uint32_t page = get_arg_val<uint32_t>(BUILD_RT_GROUP);
const uint32_t first = page * rows;
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t dst = base + dim / 16 * gather;
const uint32_t face_offset = ((first / 16) % 2) * 1024 + (first % 16) / 2 * 64;
for (uint32_t t = 0; t < dim / 32; ++t) {
    const auto addr = source.get_noc_addr((first/32) * pitch + t) + face_offset;
    noc_async_read(addr,       base + 2*t*gather,     gather);
    noc_async_read(addr + 512, base + (2*t+1)*gather, gather);
}
noc_async_read_barrier();
const auto src = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(base) + (first % 2) * 8;
auto packed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
for (uint32_t face = 0; face < dim / 16; ++face) {
    for (uint32_t r = 0; r < rows; ++r) {
        #pragma GCC unroll 8
        for (uint32_t pair = 0; pair < 8; ++pair)
            packed[r * (dim / 2) + 8 * face + pair] = src[gather/4 * face + 8 * r + pair];
    }
}
noc_async_write(dst, output.get_noc_addr(page), 2 * rows * dim);
noc_async_write_barrier();
"""


def untilize_into(tt, device, source, out, *, defer_sync=False):
    """Copy BF16 tile words into K/V rows or persistent Q pages."""
    context, dim = tuple(source.shape)[-2:]
    matrices = prod(tuple(source.shape)[:-2])
    page_words = int(out.shape[-1])
    if page_words % dim or prod(tuple(out.shape)) != matrices * context * dim:
        raise ValueError("destination must hold whole BF16 input rows")
    tile = source.tile
    height, width = tile.tile_shape
    rows_per_page = page_words // dim
    padded_rows, padded_cols = tuple(source.padded_shape)[-2:]
    pitch = padded_cols // width
    if (
        len(out.shape) == 4
        and matrices == 1  # one [H,D] query matrix, independent of H
        and 16 % rows_per_page == 0
        and (height, width) == (32, 32)
        and not tile.transpose_of_faces
        and not tile.transpose_within_face
    ):
        launch(
            tt,
            device,
            _TILED_QUERY,
            dict(source=source, output=out),
            pages=dict(source=2048, output=2 * page_words),
            scalars=dict(dim=dim, rows_per_page=rows_per_page, tiles_per_row=pitch),
            jobs=[dict(group=i) for i in range(context // rows_per_page)],
            scratch=4 * dim * max(2, rows_per_page),
            defer_sync=defer_sync,
        )
        return
    face_h, face_w = tile.face_shape
    launch(
        tt,
        device,
        UNTILE,
        dict(source=source, output=out),
        pages=dict(source=2 * height * width, output=page_words * 2),
        scalars=dict(
            context=context,
            dim=dim,
            tile_h=height,
            tile_w=width,
            face_h=face_h,
            face_w=face_w,
            tiles_per_row=pitch,
            tiles_per_head=pitch * (padded_rows // height),
            rows_per_page=page_words // dim,
            swap_faces=int(tile.transpose_of_faces),
            transpose=int(tile.transpose_within_face),
        ),
        jobs=parallel_jobs(device, matrices * ((context + height - 1) // height)),
        defer_sync=defer_sync,
    )


_COMPACT_ROWS = r"""
constexpr uint32_t context = get_compile_time_arg_val(BUILD_CT_CONTEXT);
constexpr uint32_t stride = get_compile_time_arg_val(BUILD_CT_STRIDE);
constexpr uint32_t bytes = get_compile_time_arg_val(BUILD_CT_DIM) * 2;
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t end = get_arg_val<uint32_t>(BUILD_RT_LAST);
for (uint32_t i = get_arg_val<uint32_t>(BUILD_RT_FIRST); i < end; ) {
    // A batch must stop before the padding between two KV heads.
    const uint32_t head = i / context, offset = i % context;
    const uint32_t left = context - offset < end - i ? context - offset : end - i;
    const uint32_t n = left < 16 ? left : 16;
    for (uint32_t j = 0; j < n; ++j)
        noc_async_read(source.get_noc_addr(head * stride + offset + j), base + j * bytes, bytes);
    noc_async_read_barrier();
    for (uint32_t j = 0; j < n; ++j)
        noc_async_write(base + j * bytes, output.get_noc_addr(i + j), bytes);
    noc_async_write_barrier();
    i += n;
}
"""


def row_storage(tt, device, source):
    """Reorder BF16 words without PACK's signed-zero canonicalization."""
    n_kv, context, dim = tuple(source.shape)
    row_major = source.layout == tt.ROW_MAJOR_LAYOUT
    if row_major and tuple(source.padded_shape)[-2:] == (context, dim):
        return tt.reshape(source, (n_kv * context, dim))
    out = allocate(tt, device, n_kv * context, dim, tt.bfloat16)
    if row_major:
        # Reshaping a padded view flattens the physical rows, including gaps.
        stride, pitch = tuple(source.padded_shape)[-2:]
        launch(
            tt,
            device,
            _COMPACT_ROWS,
            dict(source=source, output=out),
            pages=dict(source=2 * pitch, output=2 * dim),
            scalars=dict(context=context, stride=stride, dim=dim),
            jobs=parallel_jobs(device, n_kv * context),
            scratch=16 * dim * 2,
        )
    else:
        untilize_into(tt, device, source, out)
    return out


SCALE = r"""
constexpr uint32_t dim = get_compile_time_arg_val(BUILD_CT_DIM);
constexpr uint32_t shards = get_compile_time_arg_val(BUILD_CT_SHARDS);
constexpr uint32_t faces = get_compile_time_arg_val(BUILD_CT_SCALE_FACES);
constexpr uint32_t page_bytes = get_compile_time_arg_val(BUILD_CT_SCALE_PAGE_BYTES);
static_assert(faces == 16 && page_bytes == 4 * 16 * sizeof(float));
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t dst = base + shards*64;
auto packet = reinterpret_cast<volatile tt_l1_ptr float*>(dst);
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
for (uint32_t i = get_arg_val<uint32_t>(BUILD_RT_FIRST); i < last; ++i) {
    const uint32_t head = i/faces, face = i%faces;
    const uint32_t col = face*16;
    // Each job owns exactly one line of FP32 scales and one four-row
    // query page. Match both endpoints modulo 64 for the BF16 reads.
    const uint32_t start = base + (col*2)%64;
    auto values = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(start);
    if (col < dim) {
        for (uint32_t s = 0; s < shards; ++s)
            noc_async_read<32>(partials.get_noc_addr(head*shards+s)+col*2, start+s*64, 32);
        noc_async_read_barrier();
    }
    for (uint32_t j = 0; j < 16; ++j) {
        uint32_t peak = 0;
        if (col < dim) {
            // The sign is already clear. As with an FP32 comparison,
            // a NaN must never replace the incumbent maximum.
            for (uint32_t s = 0; s < shards; ++s) {
                const uint32_t x = values[s*32+j];
                if (x > peak && x <= 0x7f80u) peak = x;
            }
        }
        const float value = from_bf16(peak);
        const float scale = value < 1e-9f ? 1e-9f : value;
        for (uint32_t row = 0; row < 4; ++row) packet[row*16+j] = scale;
    }
    noc_async_write<64>(dst, scales.get_noc_addr(head)+face*64, 64);
    noc_async_write<page_bytes>(dst, query_scales.get_noc_addr(i), page_bytes);
    noc_async_write_barrier();
}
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


def prepare(tt, device, k, v, *, r0, r1, queue=None, companion=None):
    """Device-only encoding. Original K/V remain caller-owned."""
    n_kv, context, dim = tuple(k.shape)
    k = row_storage(tt, device, k)
    v = row_storage(tt, device, v)
    grid = device.compute_with_storage_grid_size()
    available = grid.x * grid.y - int(companion is not None)
    shards = min(context, available // n_kv)
    packets = n_kv * shards
    status = allocate(tt, device, packets, 16, tt.uint32)

    work = [
        dict(
            head=h,
            shard=s,
            first=context * s // shards,
            last=context * (s + 1) // shards,
        )
        for h in range(n_kv)
        for s in range(shards)
    ]

    partials = _coordinate_max(tt, device, k, context, shards, work, queue=queue)
    scales = allocate(tt, device, n_kv, 256, tt.float32)
    query_scales = allocate(tt, device, *query_abi.scale_shape(n_kv), tt.uint8, l1=True)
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
            shards=shards,
            dim=dim,
            scale_faces=query_abi.SCALE_FACES_PER_GROUP,
            scale_page_bytes=query_abi.SCALE_PAGE_BYTES,
        ),
        scratch=64 * shards + query_abi.SCALE_PAGE_BYTES,
        jobs=parallel_jobs(
            device, n_kv * query_abi.SCALE_FACES_PER_GROUP, workers=grid.x * grid.y
        ),
    )
    # Write the final token-major pages directly, including the two
    # partial edges of a retrieval interval not aligned to a page.
    blocks = (r1 + PREFIX_BLOCK_ROWS - 1) // PREFIX_BLOCK_ROWS - r0 // PREFIX_BLOCK_ROWS
    block_bytes = PREFIX_BLOCK_ROWS * (dim // 4)
    prefix = tuple(allocate(tt, device, blocks, block_bytes, tt.uint8) for _ in range(n_kv))
    prefix_tables = {f"prefix{h}": rows for h, rows in enumerate(prefix)}
    p2, p4 = middle_page_bytes(dim // 4), page_bytes(dim // 2)
    residual2 = allocate(tt, device, n_kv * context * (dim // 4) // p2, p2, tt.uint8)
    residual4 = allocate(tt, device, n_kv * context * (dim // 2) // p4, p4, tt.uint8)
    pairs = dense_pages(context - r1 + r0)
    kv8 = allocate(tt, device, n_kv * (context // 2), 2 * dim, tt.fp8_e4m3)
    dense_k = allocate(tt, device, n_kv * pairs, 2 * dim, tt.fp8_e4m3)
    # Lloyd uses one head at a time. Keep each destination as a first-
    # class operands so the trace owns them without a full-layer slice.
    normalized = tuple(
        allocate(tt, device, r1 - r0, dim, tt.bfloat16) for _ in range(n_kv)
    )
    heads = {f"normalized{h}": rows for h, rows in enumerate(normalized)}
    tensors = dict(
        keys=k,
        values=v,
        scales=scales,
        **prefix_tables,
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
        companion=companion,
        pages=dict(
            keys=2 * dim,
            values=2 * dim,
            scales=1024,
            **{name: block_bytes for name in prefix_tables},
            residual2=p2,
            residual4=p4,
            kv8=2 * dim,
            dense_k=2 * dim,
            **{name: 2 * dim for name in heads},
            status=64,
        ),
        scalars=dict(
            context=context, r0=r0, r1=r1, shards=shards, dim=dim, p2=p2, p4=p4,
            block_rows=PREFIX_BLOCK_ROWS, n_kv=n_kv,
        ),
        jobs=work,
        writer_jobs=work,
        compute=(
            f"#define CODEC_R0 {int(r0)}u\n#define CODEC_R1 {int(r1)}u\n"
            + vector_codec.COMPUTE
        ),
        head_dim=dim,
        compute_cbs=vector_codec.buffers(tt),
        compute_uses_jobs=True,
        # A one-page input alone still lost a V stripe on repeated whole-layer
        # trace replay. Protect both Dst halves until the quartet is packed.
        dst_full_sync=True,
        scratch=4 * vector_codec.STAGING_BYTES,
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
        kv8=tt.reshape(kv8, (n_kv, 1, context // 2, 2 * dim)),
        dense_k=tt.reshape(dense_k, (n_kv, 1, pairs, 2 * dim)),
        normalized=normalized,
    )
