"""Fixed-shape leaf consumers. Only the active packet changes between batches."""

from . import (
    dm,
    leaf_batches,
    leaf_reduce,
    leaf_routes,
    leaf_scoring,
    partition,
    tiling,
)
from .leaf_work import Op, Packet
from . import leaf_schedule as s


def body(tt, device, local, x, r0, iterations):
    def flow(op, source, tensors, pages, scratch, **options):
        return dm.dataflow_program(
            tt,
            device,
            source,
            tensors,
            pages=dict(zip(tensors, pages, strict=True)),
            scalars=dict(r0=r0) if op == Op.EMIT else {},
            scratch=scratch,
            jobs=None,
            packet=Packet(local, op),
            **options,
        )

    copy = flow(
        Op.COPY,
        leaf_batches.COPY_ROWS,
        dict(keys=x["source"], output=x["keys"], label_rows=x["labels"]),
        (512, 512, 64),
        16 * 512 + 64,
    )
    gather = flow(
        Op.GATHER,
        leaf_batches.GATHER_BUCKETS,
        dict(keys=x["keys"], indices=x["seeds"], centroids=x["centers"]),
        (512, 64, 512),
        576,
    )
    tile = flow(
        Op.TILE,
        tiling.TILE_OPERANDS,
        dict(rows=x["keys"], tiles=x["key_tiles"]),
        (512, 2048),
        64,
        compute=tiling.COMPUTE,
        compute_cbs=tiling.buffers(tt),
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
        )
        return leaf_scoring.score_program(
            tt,
            device,
            [witness],
            range(s.WORKERS),
            top_one=top_one,
            packet=Packet(local, Op.ONE if top_one else Op.TWO),
        )

    one, two = score(True), score(False)
    update = flow(
        Op.READER,
        leaf_batches.UPDATE,
        dict(
            keys=x["keys"],
            routes=x["routes"],
            tiles=x["center_tiles"],
            output=x["centers"],
        ),
        (512, 64, 2048, 512),
        128 + 64 * ((s.MAX_ROWS + 15) // 16 + (s.MAX_ROWS + 31) // 32),
        preamble=leaf_routes.HEADER,
        compute=leaf_reduce.compute(True),
        compute_cbs=leaf_reduce.buffers(tt, True),
    )
    emit = flow(
        Op.EMIT,
        partition.EMIT_BUCKETS,
        dict(
            labels=x["labels"],
            tokens=x["tokens"],
            local_centroids=x["centers"],
            centroids=x["result"],
            memberships=x["memberships"],
        ),
        (64, 64, 512, 512, 64),
        640,
    )
    return (copy, gather, tile) + iterations * (one, update) + (two, emit)
