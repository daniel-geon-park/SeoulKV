"""Complete, query-independent host payload and its shared device materialization."""

import torch

from seoulkv4._codecs.keys import _stage15_key_codec, encode_planes
from seoulkv4._kernels.common.seoulkv4_cluster_blocks import pack_cluster_blocks
from seoulkv4._kernels.stage1_coarse.coarse_native_codec import (
    prepack_fine_lower,
    prepack_upper,
)


def coarse_arrays(cell):
    nc = len(cell["upper"])
    padded = (nc + 63) // 64 * 64
    upper = torch.zeros(padded, 64, dtype=torch.uint8)
    upper[:nc] = cell["upper"]
    scale = torch.zeros(padded, dtype=torch.float32)
    scale[:nc] = cell["scale"].float() / 4
    rows = scale.reshape(-1, 32)
    if not torch.equal(rows, rows[:, :1].expand_as(rows)):
        raise ValueError("Coarse requires one shared scale per 32 centroids")
    scales = torch.zeros(len(rows), 16, dtype=torch.float32)
    scales[:, 0] = rows[:, 0]
    residual = torch.zeros(padded, dtype=torch.bfloat16)
    residual[:nc] = cell["coarse_residual_norm"].bfloat16()
    return {
        "upper": prepack_upper(upper).reshape(-1, 4096),
        "scales": scales.view(torch.uint8).reshape(-1, 64),
        "residual": residual.view(torch.uint8).reshape(-1, 64),
    }


def fine_arrays(cell):
    scales = cell["group_fine_scale"].float()
    scales = torch.nn.functional.pad(scales, (0, (-len(scales)) % 16))
    return {
        "lower": prepack_fine_lower(cell["lower"]),
        "tables": scales.contiguous().view(torch.uint8).reshape(-1, 64),
    }


def fp8_bytes(values):
    """TT-Metal E4M3 finite saturation, input-subnormal flush and nearest-even."""
    values = values.float().clamp(-448, 448)
    values = torch.where(
        values.abs() < 2**-6, torch.copysign(torch.zeros_like(values), values), values
    )
    return values.to(torch.float8_e4m3fn).view(torch.uint8)


def build(cells, k, v):
    from seoulkv4._kernels.query_prepare.host import prepack_scale_tiles

    codec = _stage15_key_codec(k)
    planes = encode_planes(codec, 1, 4)
    prefix = planes.pop("prefix2_token").reshape(4, k.shape[1], 64)
    packs = [
        pack_cluster_blocks(c, p, include_mates=True) for c, p in zip(cells, prefix)
    ]
    # Store canonical E4M3 bytes, without retaining original BF16 K/V. Clamp
    # explicitly to match TT-Metal's saturating finite float8 conversion.
    records = torch.empty((4, 1, k.shape[1], 512), dtype=torch.uint8)
    for h in range(4):
        for start in range(0, k.shape[1], 4096):
            stop = min(start + 4096, k.shape[1])
            values = torch.cat((v[h, start:stop], k[h, start:stop]), -1).float()
            records[h, 0, start:stop] = fp8_bytes(values)
    return dict(
        scales=codec["scales"],
        query_scales=prepack_scale_tiles(codec["scales"]),
        **planes,
        kv8=records,
        coarse=[coarse_arrays(c) for c in cells],
        fine=[fine_arrays(c) for c in cells],
        postings=packs,
    )


def upload(tt, device, payload):
    from seoulkv4._native import fp8_from_bytes

    def tensor(value, dtype, *, dram=False):
        return tt.from_torch(
            value,
            device=device,
            dtype=dtype,
            layout=tt.ROW_MAJOR_LAYOUT,
            memory_config=tt.DRAM_MEMORY_CONFIG if dram else tt.L1_MEMORY_CONFIG,
        )

    context = payload["kv8"].shape[2]
    buffers = {
        "query_scales": tensor(payload["query_scales"], tt.uint8),
        "residual2": tensor(
            payload["residual2"].reshape(1, 1, 4 * context, 64), tt.uint8, dram=True
        ),
        "residual4": tensor(
            payload["residual4"].reshape(1, 1, 4 * context, 128), tt.uint8, dram=True
        ),
        "kv8": fp8_from_bytes(tt, device, payload["kv8"]),
        "coarse": [
            {name: tensor(value, tt.uint8) for name, value in row.items()}
            for row in payload["coarse"]
        ],
        "fine": [
            {
                name: tensor(value, tt.uint8, dram=name == "lower")
                for name, value in row.items()
            }
            for row in payload["fine"]
        ],
        "postings": [
            {
                "descriptors": tensor(p["descriptors"], tt.uint32),
                "pages": tensor(p["pages"], tt.uint8, dram=True),
            }
            for p in payload["postings"]
        ],
    }
    if "posting_bounds" in payload:
        buffers["posting_bounds"] = [
            tensor(v, tt.uint32, dram=True) for v in payload["posting_bounds"]
        ]
    if "routing" in payload:
        buffers["routing"] = [
            dict(
                codec=row["codec"],
                coarse_centroids=tensor(row["coarse_centroids"], tt.bfloat16, dram=True),
                fine_centroids=tensor(row["fine_centroids"], tt.bfloat16, dram=True),
                coarse_offsets=row["coarse_offsets"],
                fine_inverse=tensor(
                    row["fine_inverse"].to(torch.int32), tt.uint32, dram=True
                ),
            )
            for row in payload["routing"]
        ]
    return buffers


def reference_prefix(cells, payload):
    """Explicit debug-only reconstruction from stored cluster blocks."""
    from seoulkv4._native import posting_entries

    out = torch.zeros(4, cells[0]["context"], 64, dtype=torch.uint8)
    for h, (cell, pack) in enumerate(zip(cells, payload["postings"])):
        _, ids, _, _, starts = posting_entries(pack)
        flat = pack["pages"].flatten()
        # Bound the expanded indexing workspace for 128K+ explicit inspection.
        for first in range(0, len(ids), 8192):
            stop = first + 8192
            at = starts[first:stop, None] + torch.arange(64)
            out[h, ids[first:stop]] = flat[at]
    return out
