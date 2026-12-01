"""Advance independent leaf buckets together, with ordered FP32 reductions per centroid."""

from dataclasses import dataclass

from . import kmeans, leaf_scoring
from .dm import allocate, launch

UPDATE = r"""
// Each worker owns up to 32 consecutive centroids from one bucket. Tensor
// accessors share their DRAM layout across the batch; the bases are per worker.
constexpr uint32_t dim = 256, width = 32, batch_rows = 16;
const auto x = TensorAccessor(keys_args, get_arg_val<uint32_t>(BUILD_RT_KEY_BASE), 512);
const auto ids = TensorAccessor(labels_args, get_arg_val<uint32_t>(BUILD_RT_LABEL_BASE), 64);
const auto prev = TensorAccessor(previous_args, get_arg_val<uint32_t>(BUILD_RT_PREV_BASE), 512);
const auto dst = TensorAccessor(output_args, get_arg_val<uint32_t>(BUILD_RT_OUT_BASE), 512);
const uint32_t n = get_arg_val<uint32_t>(BUILD_RT_ROWS);
const uint32_t shards = get_arg_val<uint32_t>(BUILD_RT_SHARDS);
const uint32_t first = get_arg_val<uint32_t>(BUILD_RT_CFIRST);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
auto total = reinterpret_cast<tt_l1_ptr float*>(base);
auto partial = total + width * dim;
auto counts = reinterpret_cast<tt_l1_ptr uint32_t*>(partial + width * dim);
const uint32_t id_addr = base + 2 * width * dim * 4 + width * 4;
const uint32_t row_addr = id_addr + batch_rows * 64;
auto label = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(id_addr);
auto row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row_addr);
const bool track = get_arg_val<uint32_t>(BUILD_RT_TRACK);
auto owners = reinterpret_cast<tt_l1_ptr uint16_t*>(row_addr + batch_rows * 512);
uint32_t dirty = ~0u;
if (track) {
    dirty = 0;
    for (uint32_t r = 0; r < n; r += batch_rows) {
        const uint32_t size = n-r < batch_rows ? n-r : batch_rows;
        for (uint32_t i = 0; i < size; ++i)
            noc_async_read(get_noc_addr(r+i, ids), id_addr+i*64, 64);
        noc_async_read_barrier();
        for (uint32_t i = 0; i < size; ++i) {
            const uint32_t next = label[i*16], old = label[i*16+2];
            owners[r+i] = next;
            if (next == old) continue;
            if (next-first < width) dirty |= 1u << (next-first);
            if (old-first < width) dirty |= 1u << (old-first);
        }
    }
    // Identical membership and identical reduction order yield the same BF16 row.
    if (!dirty) return;
}
for (uint32_t c = 0; c < width; ++c) counts[c] = 0;
for (uint32_t d = 0; d < width * dim; ++d) total[d] = 0;
for (uint32_t w = 0; w < shards; ++w) {
    // Match the production FP32 summation order, including shard boundaries.
    const uint32_t end = n * (w + 1) / shards;
    uint32_t touched = 0;
    for (uint32_t r = n * w / shards; r < end; r += batch_rows) {
        const uint32_t size = end - r < batch_rows ? end - r : batch_rows;
        if (!track) {
            for (uint32_t i = 0; i < size; ++i)
                noc_async_read(get_noc_addr(r + i, ids), id_addr + i * 64, 64);
            noc_async_read_barrier();
        }
        for (uint32_t i = 0; i < size; ++i) {
            const uint32_t c = (track ? owners[r+i] : label[i*16]) - first;
            if (c < width && (dirty & (1u << c)))
                noc_async_read(get_noc_addr(r + i, x), row_addr + i * 512, 512);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < size; ++i) {
            const uint32_t c = (track ? owners[r+i] : label[i*16]) - first;
            if (c >= width || !(dirty & (1u << c))) continue;
            auto sum = partial + c * dim;
            const auto input = row + i * dim;
            const uint32_t bit = 1u << c;
            if (touched & bit) {
                for (uint32_t d = 0; d < dim; ++d) sum[d] += from_bf16(input[d]);
            } else {
                for (uint32_t d = 0; d < dim; ++d) sum[d] = 0.f + from_bf16(input[d]);
                touched |= bit;
            }
            ++counts[c];
        }
    }
    for (uint32_t c = 0; c < width; ++c) {
        if (!(touched & (1u << c))) continue;
        for (uint32_t d = c * dim; d < (c + 1) * dim; ++d) total[d] += partial[d];
    }
}
for (uint32_t c = 0; c < width; ++c) {
    if (!(dirty & (1u << c))) continue;
    const uint32_t members = counts[c];
    if (members == 0) {
        if (track) continue;  // Empty clusters retain the old centroid in place.
        noc_async_read(get_noc_addr(first + c, prev), row_addr, 512);
        noc_async_read_barrier();
    } else {
        float norm = 0;
        for (uint32_t d = 0; d < dim; ++d) {
            total[c * dim + d] /= float(members);
            norm += total[c * dim + d] * total[c * dim + d];
        }
        const float inv = invnorm(norm, 1e-12f);
        for (uint32_t d = 0; d < dim; ++d)
            row[d] = to_bf16(total[c * dim + d] * inv);
    }
    noc_async_write(row_addr, get_noc_addr(first + c, dst), 512);
    noc_async_write_barrier();
}
"""


@dataclass
class Bucket:
    offset: int
    leaf: int
    size: int
    leaves: int
    keys: object
    centers: object
    labels: object = None
    key_tiles: object = None
    track_changes: bool = False


def update_batch(tt, device, buckets):
    grid = device.compute_with_storage_grid_size()
    capacity = grid.x * grid.y
    work = []
    outputs = []
    for bucket in buckets:
        padded = int(bucket.centers.shape[-2])
        assert padded % 32 == 0
        out = (
            bucket.centers
            if bucket.track_changes
            else allocate(tt, device, padded, 256, tt.bfloat16)
        )
        outputs.append(out)
        shards = min(capacity, (bucket.size + 255) // 256)
        for first in range(0, padded, 32):
            work.append(
                dict(
                    key_base=bucket.keys.buffer_address(),
                    label_base=bucket.labels.buffer_address(),
                    prev_base=bucket.centers.buffer_address(),
                    out_base=out.buffer_address(),
                    rows=bucket.size,
                    shards=shards,
                    cfirst=first,
                    track=int(bucket.track_changes),
                )
            )
    first = buckets[0]
    # All tensors have identical interleaved page layouts for a given operand.
    # The per-worker addresses select the actual bucket. Keep ALL owners alive
    # until every wave finishes, including outputs from earlier waves.
    witnesses = dict(
        keys=first.keys, labels=first.labels, previous=first.centers, output=outputs[0]
    )
    for start in range(0, len(work), capacity):
        wave = work[start : start + capacity]
        launch(
            tt,
            device,
            UPDATE,
            witnesses,
            pages=dict(keys=512, labels=64, previous=512, output=512),
            scalars={},
            jobs=wave,
            scratch=81920
            + 64 * max(((j["rows"] + 31) // 32 for j in wave if j["track"]), default=0),
        )
    for bucket, out in zip(buckets, outputs, strict=True):
        bucket.centers = out


COPY_ROWS = r"""
constexpr uint32_t row_bytes = 512, depth = 16;
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t offset = get_arg_val<uint32_t>(BUILD_RT_OFFSET);
const auto dst = TensorAccessor(output_args, get_arg_val<uint32_t>(BUILD_RT_DEST), row_bytes);
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
for (uint32_t row = get_arg_val<uint32_t>(BUILD_RT_FIRST); row < last; row += depth) {
    const uint32_t count = last-row < depth ? last-row : depth;
    for (uint32_t i = 0; i < count; ++i)
        noc_async_read(get_noc_addr(offset+row+i, keys), base+i*row_bytes, row_bytes);
    noc_async_read_barrier();
    for (uint32_t i = 0; i < count; ++i)
        noc_async_write(base+i*row_bytes, get_noc_addr(row+i, dst), row_bytes);
    noc_async_write_barrier();
}
"""


def row_ranges(device, sizes):
    """Partition nonempty buckets into contiguous ranges that fit one worker grid."""
    grid = device.compute_with_storage_grid_size()
    slots = max(1, grid.x * grid.y - len(sizes) + 1)
    chunk = (sum(sizes) + slots - 1) // slots
    for bucket, size in enumerate(sizes):
        for first in range(0, size, chunk):
            yield bucket, first, min(first + chunk, size)


def extract_keys(tt, device, bucketed, slices):
    sizes = [size for _, _, size, _ in slices]
    outputs = [allocate(tt, device, size, 256, tt.bfloat16) for size in sizes]
    work = [
        dict(
            first=first,
            last=last,
            offset=slices[i][0],
            dest=outputs[i].buffer_address(),
        )
        for i, first, last in row_ranges(device, sizes)
    ]
    launch(
        tt,
        device,
        COPY_ROWS,
        dict(keys=bucketed, output=outputs[0]),
        pages=dict(keys=512, output=512),
        scalars={},
        jobs=work,
        scratch=16 * 512,
    )
    return outputs


def assign_batch(tt, device, buckets, *, refining=False):
    """Score independent leaf buckets and select labels in worker-local SRAM."""
    native = []
    for bucket in buckets:
        if bucket.size > 8192:
            # Keep the tiled key workspace bounded for an unusually skewed bucket.
            bucket.labels = kmeans.assign(
                tt, device, bucket.keys, bucket.centers, live=bucket.leaves
            )
        else:
            native.append(bucket)
    if not native:
        return
    groups = []
    for bucket in native:
        bucket.track_changes = refining and bucket.labels is not None
        if bucket.key_tiles is None:
            bucket.key_tiles = tt.to_layout(bucket.keys, tt.TILE_LAYOUT, pad_value=0)
        if bucket.labels is None:
            bucket.labels = allocate(tt, device, bucket.size, 16, tt.uint32)
        groups.append(
            leaf_scoring.ScoreGroup(
                bucket.key_tiles,
                tt.to_layout(bucket.centers, tt.TILE_LAYOUT, pad_value=0),
                bucket.labels,
                bucket.size,
                bucket.leaves,
                bucket.track_changes,
            )
        )
    ranges = row_ranges(device, [(b.size + 31) // 32 for b in native])
    leaf_scoring.score(tt, device, groups, ranges)


def fit(tt, device, bucketed, initial, slices, *, iterations):
    buckets = []
    for (offset, leaf, size, leaves), keys in zip(
        slices, extract_keys(tt, device, bucketed, slices), strict=True
    ):
        centers = kmeans.gather(tt, device, keys, initial, leaves, offset=leaf)
        buckets.append(Bucket(offset, leaf, size, leaves, keys, centers))
    active = [b for b in buckets if b.size >= b.leaves]
    if active:
        for _ in range(iterations):
            assign_batch(tt, device, active, refining=True)
            update_batch(tt, device, active)
    assign_batch(tt, device, buckets)
    return buckets
