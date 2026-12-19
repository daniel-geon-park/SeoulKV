"""Complete distributed Stage1.5 input path, fused into scorer NCRISCs.

Fetch workers compact retained records in-place; page owners gather bulk spans
from those L1 buffers and write disjoint native pages. No central payload owner,
no per-token NoC, no second GDDR fetch. Two monotonic semaphore epochs implement
bitmap/count/output joins. No mailbox or standalone fallback remains.
"""

import math

import torch
from seoulkv4._kernels.stage15.abi import StandaloneIngestSemaphore as SEM

from seoulkv4._kernels.stage15.abi import (
    INGEST_CT,
    INGEST_INPUT,
    StandaloneIngestCB,
    ingest_runtime,
)
from seoulkv4._kernels.codegen import stage15 as source_codegen

from seoulkv4._kernels.common.seoulkv4_cluster_blocks import pack_cluster_blocks


def balanced_worker_ranges(unique, workers, capacity):
    """Kernel-exact 32-key tile balancing into fixed scorer segments."""
    if capacity % workers or capacity // workers % 32:
        raise ValueError("capacity must form 32-key-aligned worker segments")
    chunks = (unique + 31) // 32
    out = []
    for worker in range(workers):
        c0 = chunks * worker // workers
        c1 = chunks * (worker + 1) // workers
        lo = c0 * 32
        hi = min(c1 * 32, unique)
        out.append((lo, hi, worker * (capacity // workers)))
    return out


def compact_shard_layout(unique, shard, workers=6, group=4):
    """Kernel-exact live quarter lengths and compact offsets for one shard."""
    chunks = (unique + 31) // 32
    counts = []
    for quarter in range(group):
        worker = shard * group + quarter
        lo = chunks * worker // (workers * group) * 32
        hi = min(chunks * (worker + 1) // (workers * group) * 32, unique)
        counts.append(max(0, hi - lo))
    offsets = []
    total = 0
    for count in counts:
        offsets.append(total)
        total += count
    return counts, offsets, total


def posting_bound(offsets, selected_clusters):
    """Maximum raw postings in any selected_clusters distinct CSR rows."""
    counts = offsets.diff().long()
    if selected_clusters < 0 or bool((counts < 0).any()):
        raise ValueError("invalid CSR row/count bound")
    return int(counts.topk(min(selected_clusters, len(counts))).values.sum())


def layout(nc, fw, capacity, workers, block, *, posting_capacity=None):
    local = math.ceil((fw - 16) / workers)
    # A cluster block includes 8B of token/mate metadata per 64B prefix.
    # Even with aligned metadata, floor(block/72) bounds the posting count.
    idcap = (
        local * (block // (64 + 2 * 4))
        if posting_capacity is None
        else posting_capacity
    )
    idbytes = math.ceil(idcap * 4 / 64) * 64
    mw = math.ceil(math.ceil(nc / 32) / (workers * 16)) * 16
    own = math.ceil((capacity // 64) / workers) * 64
    itmp = math.ceil((own * 4 + 16) / 64) * 64
    scratch = (
        fw * 4
        + local * 64
        + local * block
        + idcap * 64
        + 2 * idbytes
        + mw * workers * 4
        + workers * 32
        + itmp
        + 64
    )
    return local, scratch


def build(
    tt,
    device,
    cells,
    cluster_ids,
    token_prefix,
    *,
    capacity,
    minimum=2048,
    groups,
    diagnostics=True,
    prepacked=None,
    device_blocks=None,
    posting_bound_fn=None,
    scratch_in_dram=False,
):
    from seoulkv4._kernels.topk.tt_topk_large_fixed import _ranges

    if capacity <= 0 or capacity % 64:
        raise ValueError("capacity must be a positive multiple of64")
    if len(cells) != len(groups) or len(cells) != len(cluster_ids):
        raise ValueError("cell/group mismatch")
    if not cells or any(not g or len(g) % 4 for g in groups):
        raise ValueError(
            "each ingestion group must have a positive multiple of four workers"
        )
    if any(capacity % len(g) or capacity // len(g) % 32 for g in groups):
        raise ValueError("capacity must form 32-key-aligned scorer segments")
    if len({p for g in groups for p in g}) != sum(map(len, groups)):
        raise ValueError("overlapping groups")
    host = (
        None
        if token_prefix is None
        else token_prefix.reshape(len(cells), cells[0]["context"], -1)
    )
    if prepacked is None:
        if host is None or host.device.type != "cpu":
            raise ValueError("prefill prefixes must be CPU tensors")
        packs = [
            pack_cluster_blocks(c, p, include_mates=True) for c, p in zip(cells, host)
        ]
    else:
        packs = prepacked
        if (
            len(packs) != len(cells)
            or device_blocks is None
            or len(device_blocks) != len(cells)
        ):
            raise ValueError("precomputed posting blocks must match the index cells")
    specs = []
    for slot, (c, h, g, pack) in enumerate(zip(cells, cluster_ids, groups, packs)):
        if not g:
            raise ValueError("empty ingestion group")
        fw = math.prod(h.shape)
        block = max(64, pack["stats"]["max_block_bytes"])
        local = math.ceil((fw - 16) / len(g))
        # Any worker owns at most LOCAL distinct selected clusters. Their raw
        # postings cannot exceed the sum of the LOCAL largest lists globally.
        # Deduplication only decreases this count; no runtime truncation occurs.
        posting_capacity = (
            posting_bound(c["offsets"], local)
            if posting_bound_fn is None
            else posting_bound_fn(slot, local)
        )
        local, scratch = layout(
            (c["ncentroids"] if "ncentroids" in c else len(c["offsets"]) - 1),
            fw,
            capacity,
            len(g),
            block,
            posting_capacity=posting_capacity,
        )
        if scratch > 750000:
            raise ValueError(
                f"distributed ingestion requires {scratch}B/core; "
                "the supported limit is 750000B/core"
            )
        specs.append((fw, block, local, scratch, posting_capacity))
    slots = len(cells)

    def alloc(rows, cols, dtype):
        return tt.allocate_tensor_on_device(
            tt.Shape((1, 1, rows, cols)),
            dtype,
            tt.ROW_MAJOR_LAYOUT,
            device,
            tt.DRAM_MEMORY_CONFIG if scratch_in_dram else tt.L1_MEMORY_CONFIG,
        )

    ids = alloc(slots * capacity // 16, 16, tt.uint32)
    prefix = alloc(slots * capacity // 64, 4096, tt.uint8)
    status = tt.from_torch(
        torch.zeros(slots, 16, dtype=torch.int32),
        device=device,
        dtype=tt.uint32,
        layout=tt.ROW_MAJOR_LAYOUT,
        memory_config=tt.L1_MEMORY_CONFIG,
    )
    clusters = tt.from_torch(
        torch.arange(capacity // 4)
        .int()
        .expand(slots, -1)
        .contiguous()
        .reshape(-1, 16),
        device=device,
        dtype=tt.uint32,
        layout=tt.ROW_MAJOR_LAYOUT,
        memory_config=tt.L1_MEMORY_CONFIG,
    )
    storage = [ids, prefix, status, clusters]
    parts = []
    kernels = []
    cbs = []
    for slot, (c, h, g, pack, spec) in enumerate(
        zip(cells, cluster_ids, groups, packs, specs)
    ):
        fw, block, local, scratch, posting_capacity = spec
        st = pack["stats"]
        d = (
            device_blocks[slot]["descriptors"]
            if device_blocks is not None
            else tt.from_torch(
                pack["descriptors"],
                device=device,
                dtype=tt.uint32,
                layout=tt.ROW_MAJOR_LAYOUT,
                memory_config=tt.L1_MEMORY_CONFIG,
            )
        )
        b = (
            device_blocks[slot]["pages"]
            if device_blocks is not None
            else tt.from_torch(
                pack["pages"],
                device=device,
                dtype=tt.uint8,
                layout=tt.ROW_MAJOR_LAYOUT,
                memory_config=tt.DRAM_MEMORY_CONFIG,
            )
        )
        io = [h, d, b, ids, prefix, status]
        posting = dict(
            nc=(c["ncentroids"] if "ncentroids" in c else len(c["offsets"]) - 1),
            context=c["context"],
            pages=st["pages"],
            block_bytes=block,
            posting_capacity=posting_capacity,
        )
        scalar_fields = dict(
            capacity=capacity,
            fine_width=fw,
            slot=slot,
            minimum=minimum,
            page_bytes=st["page_bytes"],
            workers=len(g),
            local=local,
            diagnostics=int(diagnostics),
            direct_cb=1,
        )
        named_tensors = dict(zip(INGEST_CT.tensors, io))
        constants = INGEST_CT.scalars.pack(**scalar_fields)
        ct = INGEST_CT.pack(tt, tensors=named_tensors, **scalar_fields)
        input_fields = {
            name: tensor.buffer_address() for name, tensor in named_tensors.items()
        }
        input_fields.update(posting)
        parts.append(
            dict(
                io=io,
                constants=constants,
                compile=ct,
                tensors=named_tensors,
                input_args=INGEST_INPUT.pack(**input_fields),
                scratch=scratch,
            )
        )
        storage.extend([d, b])
        rt = tt.RuntimeArgs()
        physical = [device.worker_core_from_logical_core(tt.CoreCoord(*p)) for p in g]
        peers = [v for p in physical for v in (p.x, p.y)]
        runtime_abi = ingest_runtime(len(g))
        for w, (x, y) in enumerate(g):
            rt[x][y] = runtime_abi.pack(
                **input_fields,
                worker=w,
                peers=peers,
            )
        cores = _ranges(tt, g)
        kernels.append(
            tt.KernelDescriptor(
                kernel_source=source_codegen.ingest(
                    semaphore=SEM.INGEST_JOIN, prefix_bytes=st.get("prefix_bytes", 64)
                ),
                source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                config=tt.ReaderConfigDescriptor(),
            )
        )
        cbs.append(
            tt.CBDescriptor(
                total_size=scratch,
                core_ranges=cores,
                format_descriptors=[
                    tt.CBFormatDescriptor(
                        buffer_index=StandaloneIngestCB.INGEST_WORKSPACE,
                        data_format=tt.uint8,
                        page_size=scratch,
                    )
                ],
            )
        )
    allcores = _ranges(tt, [p for g in groups for p in g])
    desc = tt.ProgramDescriptor(
        kernels=kernels,
        cbs=cbs,
        semaphores=[
            tt.SemaphoreDescriptor(id=i, core_ranges=allcores, initial_value=0)
            for i in SEM
        ],
    )
    io = [t for p in parts for t in p["io"]]
    return dict(
        kind="distributed",
        run=lambda: tt.generic_op(io, desc),
        descriptor=desc,
        ids=ids,
        prefix=prefix,
        counts=status,
        clusters=clusters,
        storage=storage,
        input_clusters=cluster_ids,
        program_count=1,
        capacity=capacity,
        internal_l1_tensor_count=(
            2
            + sum(
                tt.get_memory_config(part["tensors"]["descriptors"]).buffer_type
                == tt.BufferType.L1
                for part in parts
            )
            if scratch_in_dram
            else 4 + slots
        ),
        layouts=[p["stats"] for p in packs],
        host_prefix=host,
        parts=parts,
        prefix_page_bytes=4096,
        workers_per_cell=[len(g) for g in groups],
        scorer_layout="fixed-worker-live-prefix-v1",
        prefix_layout="narrow-key-major-v1",
        diagnostics=diagnostics,
    )
