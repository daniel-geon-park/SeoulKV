"""Complete, query-independent host payload and its shared device materialization."""

import torch

from seoulkv4._spec import fine_page_bytes, middle_page_bytes, page_bytes

from seoulkv4._codecs.keys import _stage15_key_codec, encode_planes
from seoulkv4._codecs.records import pack_dense
from seoulkv4._kernels.common.seoulkv4_cluster_blocks import pack_cluster_blocks
from seoulkv4._kernels.stage1_coarse.coarse_native_codec import (
    prepack_fine_lower,
    prepack_upper,
)


def coarse_arrays(cell):
    nc = len(cell["upper"])
    padded = (nc + 63) // 64 * 64
    width = cell["upper"].shape[-1]
    upper = torch.zeros(padded, width, dtype=torch.uint8)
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
        "upper": prepack_upper(upper).reshape(-1, 64 * width),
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


@torch.no_grad()
def build(cells, k, v):
    """Encode a static snapshot without retaining the input activation graph."""
    from seoulkv4._kernels.query_prepare.host import prepack_scale_tiles

    codec = _stage15_key_codec(k)
    heads = k.shape[0]
    planes = encode_planes(codec, 1, heads)
    prefix = planes.pop("prefix2_token").reshape(heads, k.shape[1], k.shape[-1] // 4)
    packs = [pack_cluster_blocks(c, p) for c, p in zip(cells, prefix, strict=True)]
    # Store canonical E4M3 bytes, without retaining original BF16 K/V. Clamp
    # explicitly to match TT-Metal's saturating finite float8 conversion.
    lo, hi = cells[0]["r0"], cells[0]["r1"]
    # CPU FP16 autocast rejects even a homogeneous BF16 concatenation.
    with torch.autocast("cpu", enabled=False):
        dense = pack_dense(fp8_bytes(torch.cat((k[:, :lo], k[:, hi:]), 1)))
    records = torch.empty_like(
        v, dtype=torch.uint8, memory_format=torch.contiguous_format
    )
    for h in range(heads):
        for start in range(0, k.shape[1], 4096):
            stop = min(start + 4096, k.shape[1])
            records[h, start:stop] = fp8_bytes(v[h, start:stop])
    return dict(
        scales=codec["scales"],
        query_scales=prepack_scale_tiles(codec["scales"]),
        **planes,
        kv8=records.view(heads, 1, k.shape[1] // 2, 2 * k.shape[-1]),
        dense_k=dense,
        coarse=[coarse_arrays(c) for c in cells],
        fine=[fine_arrays(c) for c in cells],
        postings=packs,
    )


def upload(tt, device, payload):
    from seoulkv4._native import fp8_from_bytes
    from seoulkv4._kernels.query_prepare.host import device_scale_pages

    def tensor(value, dtype, *, dram=False):
        return tt.from_torch(
            value,
            device=device,
            dtype=dtype,
            layout=tt.ROW_MAJOR_LAYOUT,
            memory_config=tt.DRAM_MEMORY_CONFIG if dram else tt.L1_MEMORY_CONFIG,
        )

    width = payload["kv8"].shape[-1] // 8
    buffers = {
        "query_scales": tensor(device_scale_pages(payload["query_scales"]), tt.uint8),
        "residual2": tensor(
            payload["residual2"].reshape(1, 1, -1, middle_page_bytes(width)),
            tt.uint8,
            dram=True,
        ),
        "residual4": tensor(
            payload["residual4"].reshape(1, 1, -1, page_bytes(2 * width)),
            tt.uint8,
            dram=True,
        ),
        "kv8": fp8_from_bytes(tt, device, payload["kv8"]),
        "dense_k": fp8_from_bytes(tt, device, payload["dense_k"]),
        "coarse": [
            {name: tensor(value, tt.uint8) for name, value in row.items()}
            for row in payload["coarse"]
        ],
        "fine": [
            {
                name: tensor(
                    value.reshape(-1, fine_page_bytes(width))
                    if name == "lower"
                    else value,
                    tt.uint8,
                    dram=name == "lower",
                )
                for name, value in row.items()
            }
            for row in payload["fine"]
        ],
        "postings": [
            {
                "descriptors": tensor(p["descriptors"], tt.uint32),
                "pages": tensor(p["pages"], tt.uint8, dram=True),
                "token_rows": tensor(p["token_rows"], tt.uint8, dram=True),
            }
            for p in payload["postings"]
        ],
    }
    if "posting_bounds" in payload:
        buffers["posting_bounds"] = [
            tensor(v, tt.uint32, dram=True) for v in payload["posting_bounds"]
        ]
    return buffers


def reference_prefix(cells, payload):
    """Expand the retrieval-only token table for a debug reference."""
    width = payload["kv8"].shape[-1] // 8
    out = torch.zeros(len(cells), cells[0]["context"], width, dtype=torch.uint8)
    for h, (cell, pack) in enumerate(zip(cells, payload["postings"], strict=True)):
        lo, hi = cell["r0"], cell["r1"]
        start = lo - pack["stats"]["first_token"]
        out[h, lo:hi] = pack["token_rows"].view(-1, width)[start : start + hi - lo]
    return out
