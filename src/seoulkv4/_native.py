"""Native byte transport and explicit reference inspection, outside decode kernels."""

import torch

from seoulkv4._codecs.index import pack2, unpack2
from seoulkv4._kernels.stage1_coarse.coarse_native_codec import layout


def _copy_record_storage(tt, device, value, out):
    from math import prod
    from seoulkv4._build.dm import launch
    from seoulkv4._build.kmeans import jobs

    rows = prod(value.shape) // 512
    launch(
        tt,
        device,
        r"""
const uint32_t base=get_write_ptr(BUILD_SCRATCH);
for(uint32_t row=get_arg_val<uint32_t>(BUILD_RT_FIRST);row<get_arg_val<uint32_t>(BUILD_RT_LAST);++row) {
    noc_async_read(get_noc_addr(row,source),base,512);noc_async_read_barrier();
    noc_async_write(base,get_noc_addr(row,output),512);noc_async_write_barrier();
}
""",
        dict(source=value, output=out),
        pages=dict(source=512, output=512),
        scalars={},
        jobs=jobs(device, rows),
    )


def fp8_storage_bytes(tt, device, value):
    """Read exact E4M3 bits, including signed zero, without a float cast."""
    from math import prod
    from seoulkv4._build.dm import allocate

    out = allocate(tt, device, prod(value.shape) // 512, 512, tt.uint8)
    _copy_record_storage(tt, device, value, out)
    return tt.to_torch(out).reshape(tuple(value.shape)).contiguous()


def fp8_from_bytes(tt, device, value):
    """Upload exact record bits; TTNN float conversion can lose negative zero."""
    source = tt.from_torch(
        value,
        device=device,
        dtype=tt.uint8,
        layout=tt.ROW_MAJOR_LAYOUT,
        memory_config=tt.DRAM_MEMORY_CONFIG,
    )
    out = tt.allocate_tensor_on_device(
        tt.Shape(tuple(value.shape)),
        tt.fp8_e4m3,
        tt.ROW_MAJOR_LAYOUT,
        device,
        tt.DRAM_MEMORY_CONFIG,
    )
    _copy_record_storage(tt, device, source, out)
    return out


def snapshot(tt, device, buffers, spec):
    tt.synchronize_device(device)

    def read(value):
        if isinstance(value, (list, tuple)):
            return [read(v) for v in value]
        if isinstance(value, dict):
            return {k: read(v) for k, v in value.items()}
        if isinstance(value, (int, str)):
            return value
        if value.dtype == tt.fp8_e4m3:
            return fp8_storage_bytes(tt, device, value)
        result = tt.to_torch(value).contiguous()
        return result.view(torch.int32) if result.dtype == torch.uint32 else result

    out = read(buffers)
    if "routing" in out:
        for row in out["routing"]:
            row["coarse_centroids"] = row["coarse_centroids"].float()
            row["fine_centroids"] = row["fine_centroids"].float()
    out["residual2"] = out["residual2"].reshape(-1, 64)
    out["residual4"] = out["residual4"].reshape(-1, 128)
    for row, stats in zip(out["postings"], spec.postings, strict=True):
        row["stats"] = dict(stats)
    if "posting_bounds" not in out:
        out["posting_bounds"] = [posting_bounds(p) for p in out["postings"]]
    return out


def posting_bounds(pack):
    counts = pack["descriptors"].reshape(-1, 4)[:, 2].long()
    out = torch.zeros(33 * 16, dtype=torch.int32)
    limit = min(512, len(counts))
    out[1 : limit + 1] = counts.sort(descending=True).values[:limit].cumsum(0).int()
    if limit < 512:
        out[limit + 1 : 513] = out[limit]
    return out.reshape(33, 16)


def posting_entries(pack):
    """Expand native metadata in CSR encounter order, without per-list loops."""
    desc = pack["descriptors"].reshape(-1, 4).long()
    counts = desc[:, 2]
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))
    owners = torch.repeat_interleave(torch.arange(len(counts)), counts)
    rank = torch.arange(len(owners)) - offsets[owners]
    starts = desc[owners, 0] * pack["pages"].shape[1] + desc[owners, 1]
    words = pack["pages"].flatten().view(torch.int32)
    values = words[starts // 4 + 2 * rank].long()
    mates = words[starts // 4 + 2 * rank + 1].long()
    prefix_at = starts + ((counts[owners] * 8 + 63) // 64) * 64 + rank * 64
    return offsets, values, mates, owners, prefix_at


def inspect(spec, payload):
    """Recover actual stored operands, not pre-quantization centroids or K/V."""
    cells = []
    for info, co, fi, pack in zip(
        spec.cells, payload["coarse"], payload["fine"], payload["postings"], strict=True
    ):
        nc = info.ncentroids
        fields = unpack2(co["upper"]).reshape(-1, 8192)
        upper = torch.empty_like(fields)
        upper[:, layout()[0]] = fields
        upper = upper.reshape(-1, 256)[:nc]
        fields = unpack2(fi["lower"])
        lower = torch.empty_like(fields)
        lower[:, layout()[1]] = fields
        code = (upper << 2) | lower
        odd = (2 * code.float() - 15).bfloat16()
        group_scale = (
            co["scales"].view(torch.float32).reshape(-1, 16)[: nc // 32, 0] * 4
        )
        fine = fi["tables"].view(torch.float32).flatten()[: nc // 32].half()
        scale = group_scale.repeat_interleave(32)
        fine_scale = fine.repeat_interleave(32)
        coarse_odd = (2 * upper.float() - 3).bfloat16()
        decoded = (fine_scale[:, None].float() * odd.float()).bfloat16()
        offsets, values, _, _, _ = posting_entries(pack)
        cells.append(
            dict(
                **info.runtime(),
                key_hash=info.key_hash,
                spill=2,
                centroids=decoded,
                decoded=decoded,
                upper=pack2(upper),
                lower=pack2(lower),
                scale=scale,
                fine_scale=fine_scale,
                group_fine_scale=fine,
                levels=(
                    fine_scale[:, None].float() * (2 * torch.arange(16) - 15)
                ).half(),
                coarse_odd=coarse_odd,
                coarse2=(scale[:, None] * coarse_odd.float() / 4).half(),
                coarse_residual_norm=co["residual"]
                .view(torch.bfloat16)
                .flatten()[:nc]
                .half(),
                offsets=offsets.int(),
                values=values.int(),
            )
        )
    if "routing" in payload:
        for cell, row in zip(cells, payload["routing"], strict=True):
            physical_fine = torch.empty_like(row["fine_centroids"])
            physical_fine[row["fine_inverse"].flatten().long()] = row["fine_centroids"]
            cell.update(
                routing_codec=row["codec"],
                routing_coarse_centroids=row["coarse_centroids"],
                routing_fine_centroids=physical_fine,
                routing_coarse_offsets=torch.tensor(
                    row["coarse_offsets"], dtype=torch.int32
                ),
                routing_fine_ids=row["fine_inverse"].flatten(),
            )
    # Inverse of query_prepare.prepack_scale_tiles, not a new quantization.
    payload = dict(
        payload,
        scales=payload["query_scales"]
        .view(torch.float32)
        .reshape(4, 8, 4, 16, 16)[:, :, :2, 0, :]
        .reshape(4, 256)
        .contiguous(),
    )
    return cells, payload
