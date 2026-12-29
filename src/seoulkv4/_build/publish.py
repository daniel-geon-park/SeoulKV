"""Bit-preserving device copies between a layer workspace and independent storage."""

from math import prod

from . import dm

# Interleaved TensorAccessor encodes the same mapping for all pairs of the
# same memory type. Supply the actual page strides and addresses at runtime.
# The copy must also preserve signed zeros and raw FP8 payloads.
_COPY = r"""
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t worker = get_arg_val<uint32_t>(BUILD_RT_WORKER);
const uint32_t workers = get_compile_time_arg_val(BUILD_CT_WORKERS);
constexpr uint32_t fields = BUILD_RT_BYTES0 - BUILD_RT_SRC0 + 1;
for (uint32_t j = 0; j < get_compile_time_arg_val(BUILD_CT_COUNT); ++j) {
    const uint32_t offset = j * fields;
    const uint32_t rows = get_arg_val<uint32_t>(BUILD_RT_ROWS0 + offset);
    const uint32_t bytes = get_arg_val<uint32_t>(BUILD_RT_BYTES0 + offset);
    const auto in = TensorAccessor(source_args, get_arg_val<uint32_t>(BUILD_RT_SRC0 + offset), bytes);
    const auto out = TensorAccessor(target_args, get_arg_val<uint32_t>(BUILD_RT_DST0 + offset), bytes);
    const uint32_t end = rows * (worker + 1) / workers;
    const uint32_t capacity = get_compile_time_arg_val(BUILD_CT_CAPACITY) / bytes;
    for (uint32_t i = rows * worker / workers; i < end; ) {
        const uint32_t n = end - i < capacity ? end - i : capacity;
        for (uint32_t k = 0; k < n; ++k)
            noc_async_read(in.get_noc_addr(i+k), base+k*bytes, bytes);
        noc_async_read_barrier();
        for (uint32_t k = 0; k < n; ++k)
            noc_async_write(base+k*bytes, out.get_noc_addr(i+k), bytes);
        noc_async_write_barrier();
        i += n;
    }
}
"""


def copy_pairs(tt, device, pairs):
    """Copy whole logical rows. A destination can trim trailing capacity."""
    grid = device.compute_with_storage_grid_size()
    workers = grid.x * grid.y
    capacity = 32768
    sizes = {tt.uint32: 4, tt.bfloat16: 2, tt.uint8: 1, tt.fp8_e4m3: 1}
    groups = {}
    for src, dst in pairs:
        if (
            src.dtype != dst.dtype
            or src.layout != tt.ROW_MAJOR_LAYOUT
            or dst.layout != tt.ROW_MAJOR_LAYOUT
            or src.shape[-1] != dst.shape[-1]
            or prod(dst.shape) > prod(src.shape)
            or tt.is_sharded(src)
            or tt.is_sharded(dst)
        ):
            raise ValueError("expected matching interleaved row buffers")
        size = int(dst.shape[-1]) * sizes[dst.dtype]
        if not 0 < size <= capacity or size % 64:
            raise ValueError("invalid page size for raw layer copy")
        key = tuple(tt.get_memory_config(x).buffer_type for x in (src, dst))
        groups.setdefault(key, []).append((src, dst, size))

    # Keep even the address-only pairs alive until the queue drains.
    try:
        for group in groups.values():
            source, target, _ = group[0]
            args = {}
            for i, (src, dst, size) in enumerate(group):
                args[f"src{i}"] = src.buffer_address()
                args[f"dst{i}"] = dst.buffer_address()
                args[f"rows{i}"] = prod(tuple(dst.shape)[:-1])
                args[f"bytes{i}"] = size
            dm.launch(
                tt,
                device,
                _COPY,
                dict(source=source, target=target),
                pages=dict(source=64, target=64),
                scalars=dict(workers=workers, count=len(group), capacity=capacity),
                jobs=[dict(worker=i, **args) for i in range(workers)],
                scratch=capacity,
                defer_sync=True,
            )
    finally:
        tt.synchronize_device(device)


def snapshot(tt, device, buffers, spec):
    """Publish only the live posting pages, preserving the original memory tiers."""
    pairs = []

    def allocate(src, *, pages=None):
        shape = list(src.shape)
        if pages is not None:
            shape[0] = pages
        dst = tt.allocate_tensor_on_device(
            tt.Shape(tuple(shape)),
            src.dtype,
            tt.ROW_MAJOR_LAYOUT,
            device,
            tt.get_memory_config(src),
        )
        pairs.append((src, dst))
        return dst

    outputs = {
        key: [
            {name: allocate(src) for name, src in cell.items()} for cell in buffers[key]
        ]
        for key in ("coarse", "fine")
    }
    outputs["postings"] = [
        dict(
            descriptors=allocate(block["descriptors"]),
            pages=allocate(block["pages"], pages=stats["pages"]),
            token_rows=allocate(block["token_rows"]),
        )
        for block, stats in zip(buffers["postings"], spec.postings, strict=True)
    ]
    outputs["posting_bounds"] = [allocate(b) for b in buffers["posting_bounds"]]
    for name in ("query_scales", "residual2", "residual4", "kv8", "dense_k"):
        outputs[name] = allocate(buffers[name])
    copy_pairs(tt, device, pairs)
    return outputs
