"""Fixed-shape leaf consumers. Only the active packet changes between batches."""

import os

from . import (
    dm,
    kmeans,
    leaf_batches,
    leaf_reduce,
    leaf_routes,
    leaf_scoring,
    partition,
    tiling,
)
from .leaf_work import FIELDS, WORDS, Op, Packet
from . import leaf_schedule as s


# Before consuming its own update job, each reader checks the writers
# that covered its previous score bucket. The two jobs need not correspond.
# All of those writes completed in the preceding assignment program.
_CONVERGENCE_HEADER = (
    leaf_scoring.ARGS.cpp_defines("LEAF")
    + f"""
#if BUILD_SCRATCH == {int(dm.BuildCB.SCRATCH)}
#define CHECK_SCORE_CONVERGENCE 1
constexpr uint32_t score_distance = {(Op.READER - Op.ONE) * WORDS};
constexpr uint32_t fresh_history = {leaf_scoring.FRESH_HISTORY};
constexpr uint32_t score_parts = {FIELDS[Op.ONE].index('parts')};
#endif
"""
)

_CONVERGENCE = r"""
#ifdef CHECK_SCORE_CONVERGENCE
{
    auto* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        get_arg_val<uint32_t>(LEAF_PACKET_JOB)) - score_distance;
    if (one[LEAF_TRACK_CHANGES] == fresh_history) {
        // The first assignment synthesized UINT32_MAX for every old ID.
        // It cannot be stable. The next pass must read the new IDs.
        one[LEAF_TRACK_CHANGES] = 1;
    } else if (one[LEAF_LAST]) {
        const uint32_t tasks = one[score_parts];
        const uint32_t blocks = (one[LEAF_ROWS]+31)/32;
        const uint32_t groups = (one[LEAF_LEAVES]+31)/32;
        const uint32_t first = one[LEAF_ROUTE_PAGE];
        const auto flags = TensorAccessor(routes_args, one[LEAF_ROUTES], 64);
        // One page per score worker fits in the route scratch allocation.
        // Finish the reads before UPDATE reuses this scratch for counts.
        const uint32_t base = get_write_ptr(BUILD_SCRATCH);
        auto pages = reinterpret_cast<const volatile tt_l1_ptr LeafRoute*>(base);
        for (uint32_t j = 1; j <= tasks; ++j) {
            const uint32_t tile = blocks*j/tasks - 1;
            noc_async_read(flags.get_noc_addr(first+tile*groups), base+(j-1)*64, 64);
        }
        noc_async_read_barrier();
        uint32_t changed = 0;
        for (uint32_t j = 0; j < tasks; ++j) changed |= pages[j].moved;
        // Keep zero-dirty routes for the update. ADVANCE restores both
        // bounds on every batch. The separate final top-two job is live.
        if (!changed) {
            one[LEAF_FIRST] = 0;
            one[LEAF_LAST] = 0;
        }
    }
}
#endif
"""


def body(tt, device, local, x, r0, iterations, *, head_dim=256):
    row_bytes = 2 * head_dim

    def flow(op, source, tensors, pages, scratch, **options):
        return dm.dataflow_program(
            tt,
            device,
            source,
            tensors,
            head_dim=head_dim,
            pages=dict(zip(tensors, pages, strict=True)),
            scalars={},
            scratch=scratch,
            jobs=None,
            packet=Packet(local, op),
            **options,
        )

    gather = flow(
        Op.GATHER,
        leaf_batches.GATHER_BUCKETS,
        dict(keys=x["source"], indices=x["seeds"], centroids=x["centers"]),
        (row_bytes, 64, row_bytes),
        kmeans.gather_scratch(head_dim),
    )
    tile = flow(
        Op.TILE,
        tiling.TILE_OPERANDS,
        dict(rows=x["source"], tiles=x["key_tiles"]),
        (row_bytes, 2048),
        64,
        compute=tiling.COMPUTE,
        compute_cbs=tiling.buffers(tt, head_dim),
        compute_uses_jobs=True,
    )

    def score(top_one):
        witness = leaf_scoring.ScoreGroup(
            x["key_tiles"],
            x["center_tiles"],
            x["labels"],
            0,
            0,
            routes=x["routes"] if top_one else None,
            head_dim=head_dim,
        )
        return leaf_scoring.score_program(
            tt,
            device,
            [witness],
            range(s.WORKERS),
            top_one=top_one,
            packet=Packet(local, Op.ONE if top_one else Op.TWO),
            sink=None if top_one else r0,
        )

    one, two = score(True), score(False)
    update = flow(
        Op.READER,
        _CONVERGENCE + leaf_batches.UPDATE,
        dict(
            keys=x["source"],
            routes=x["routes"],
            tiles=x["center_tiles"],
            output=x["centers"],
        ),
        (row_bytes, 64, 2048, row_bytes),
        max(
            64 * s.WORKERS,
            128 + 64 * ((s.MAX_ROWS + 15) // 16 + (s.MAX_ROWS + 31) // 32),
        ),
        preamble=leaf_routes.HEADER + _CONVERGENCE_HEADER,
        compute=leaf_reduce.compute(True),
        compute_cbs=leaf_reduce.buffers(tt, True, head_dim),
    )
    emit = flow(
        Op.EMIT,
        partition.EMIT_FIXED,
        dict(
            labels=x["labels"],
            tokens=x["tokens"],
            local_centroids=x["centers"],
            centroids=x["result"],
            memberships=x["memberships"],
        ),
        (64, 64, row_bytes, row_bytes, 64),
        partition.emit_scratch(head_dim),
    )
    return (gather, tile) + iterations * (one, update) + (two, emit)


def can_trace(tt, device):
    # The v0.77 allocator rounds the caller's trace region up per bank.
    # Require slack for this padding and for alignment of the captured body.
    view = tt.get_memory_view(device, tt.BufferType.TRACE)
    return (
        view.num_banks * view.largest_contiguous_bytes_free_per_bank >= 4 * 1024 * 1024
    )


def run(tt, device, programs, local, tables, *, capture):
    from .leaf_work import local_packets

    cursor = local_packets(tt, device, words=16)
    first = advance(tt, device, local, tables, cursor, True)
    rest = advance(tt, device, local, tables, cursor, False)
    trace = None
    try:
        tt.generic_op(*first)
        for program in programs:
            tt.generic_op(*program)
        remaining = len(tables) * s.BATCHES - 1
        repeated = (rest,) + programs
        if capture:
            trace = tt.begin_trace_capture(device, cq_id=0)
            try:
                for program in repeated:
                    tt.generic_op(*program)
            finally:
                tt.end_trace_capture(device, trace, cq_id=0)
            for _ in range(remaining):
                tt.execute_trace(device, trace, cq_id=0, blocking=False)
        else:
            for _ in range(remaining):
                for program in repeated:
                    tt.generic_op(*program)
    finally:
        try:
            tt.synchronize_device(device)
        finally:
            if trace is not None:
                tt.release_trace(device, trace)


def fit_layer(tt, device, parts, initial, nc, r0, *, queue=None):
    """Advance the same fixed set of programs across every batch and head."""
    from .leaf_work import local_packets, generate

    buffers = leaf_batches.arena(tt, device, parts[0].head_dim, direct=True)
    local = local_packets(tt, device)
    heads, tables = [], []
    for part, seeds in zip(parts, initial, strict=True):
        n = int(part.keys.shape[-2])
        out = dict(
            centroids=dm.allocate(tt, device, nc, parts[0].head_dim, tt.bfloat16),
            memberships=dm.allocate(tt, device, n, 16, tt.uint32),
        )
        heads.append(out)
        operands = dict(
            source=part.keys,
            seeds=seeds,
            tokens=part.tokens,
            result=out["centroids"],
            memberships=out["memberships"],
            **buffers,
        )
        tables.append(
            generate(
                tt,
                device,
                part.plan.placement,
                operands,
                **({"queue": queue} if queue else {}),
            )
        )
    programs = body(tt, device, local, operands, r0, 10, head_dim=parts[0].head_dim)
    if queue is not None:
        cursor = local_packets(tt, device, words=16)
        # These sharded L1 addresses appear only as runtime words.
        # Keep their storage live between preparation and the last replay.
        queue.retain(local, cursor)
        first = advance(tt, device, local, tables, cursor, True)
        rest = advance(tt, device, local, tables, cursor, False)
        for batch in range(len(tables) * s.BATCHES):
            queue.submit(first if batch == 0 else rest)
            for program in programs:
                queue.submit(program)
        return heads
    # Eager wins on wall time with one build per workspace. Capturing this
    # same body trades a small upload delay for fewer host submissions.
    capture = os.environ.get("SKV4_LEAF_TRACE") == "1" and can_trace(tt, device)
    run(tt, device, programs, local, tables, capture=capture)
    return heads


# One cursor per local shard. The eager batch resets all of them, even
# on workers with empty jobs. Capture records the subsequent increment.
ADVANCE = r"""
auto* cursor = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(BUILD_RT_CURSOR));
const uint32_t step = get_arg_val<uint32_t>(BUILD_RT_RESET) ? 0 : cursor[0];
constexpr uint32_t batches = get_compile_time_arg_val(BUILD_CT_BATCHES);
constexpr uint32_t workers = get_compile_time_arg_val(BUILD_CT_WORKERS);
constexpr uint32_t bytes = get_compile_time_arg_val(BUILD_CT_BYTES);
const uint32_t head = step / batches;
const uint32_t source = get_arg_val<uint32_t>(BUILD_RT_TABLE0 + head);
const auto table = TensorAccessor(work_args, source, bytes);
const uint32_t index = (step % batches)*workers + get_arg_val<uint32_t>(BUILD_RT_WORKER);
noc_async_read(table.get_noc_addr(index), get_arg_val<uint32_t>(BUILD_RT_LOCAL), bytes);
noc_async_read_barrier();
cursor[0] = step + 1;
"""


def advance(tt, device, local, tables, cursor, reset):
    from .leaf_work import PACKET

    addresses = {f"table{i}": t.buffer_address() for i, t in enumerate(tables)}
    return dm.dataflow_program(
        tt,
        device,
        ADVANCE,
        dict(work=tables[0]),
        pages=dict(work=4 * PACKET),
        scalars=dict(batches=s.BATCHES, workers=s.WORKERS, bytes=4 * PACKET),
        jobs=[
            dict(
                worker=i,
                local=local.buffer_address(),
                cursor=cursor.buffer_address(),
                reset=int(reset),
                **addresses,
            )
            for i in range(s.WORKERS)
        ],
        scratch=64,
    )
