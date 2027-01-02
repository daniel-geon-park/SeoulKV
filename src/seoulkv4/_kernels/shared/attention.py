"""Consume the final K512 packet on each Q head's own rank root."""

from dataclasses import dataclass

from seoulkv4._heads import TILE_ROWS
from seoulkv4._kernels.common.attention_zones import AttentionZones
from seoulkv4._kernels.common.cb_layout import direct_fp32_config
from seoulkv4._kernels.shared import fusion
from seoulkv4._kernels.stage16 import hybrid_attention as hybrid
from seoulkv4._kernels.stage16.seoulkv4_stage16_fused import attention_compute_ct


def outputs(tt, device, layout, dim):
    return [
        tt.allocate_tensor_on_device(
            tt.Shape((layout.blocks, 32, TILE_ROWS, dim)),
            tt.bfloat16,
            tt.ROW_MAJOR_LAYOUT,
            device,
            tt.DRAM_MEMORY_CONFIG,
        )
        for _ in range(layout.n_kv_heads)
    ]


@dataclass(frozen=True)
class Attention:
    dim: int
    zones: AttentionZones
    growing: bool
    live_mask: int = 15

    def sources(self, *, ct_base=0, rt_base=0):
        return hybrid.sources(
            self.dim,
            self.zones,
            growing=self.growing,
            packets_ready=True,
            live_mask=self.live_mask,
            local_packet=fusion.FusedCB.LOCAL_PACKET,
            ct_base=ct_base,
            rt_base=rt_base,
        )

    def compute_ct(self):
        return attention_compute_ct(self.dim, slots=hybrid.InlineCB)

    def compute_config(self, tt):
        if hybrid.wide_accumulation(self.zones):
            return direct_fp32_config(
                tt, tt.MathFidelity.HiFi2, hybrid.InlineCB.EXCHANGE_TILES
            )
        return tt.ComputeConfigDescriptor(
            math_fidelity=tt.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        )

    def buffers(self, tt, targets, scratch):
        return hybrid.circular_buffers(
            tt, targets, self.dim, self.zones, self.growing, scratch=scratch
        )

    def reuse(self, tt, targets, scratch, scoring):
        # TRISC completes the final sort before starting dense QK. These
        # local operands have no remote readers. Keep the score-row and
        # packet mailboxes disjoint even when another rank is still live.
        cb = hybrid.InlineCB
        pairs = {
            fusion.FusedCB.PACKED_PREFIX: cb.ATTENTION_OUT_A,
            fusion.FusedCB.DECODED_KEYS: cb.ATTENTION_OUT_B,
            fusion.FusedCB.ROW_SCRATCH: cb.ATTENTION_QK,
        }
        buffers = self.buffers(tt, targets, scratch)
        for storage in scoring:
            src = list(storage.format_descriptors)
            peer = pairs.pop(src[0].buffer_index, None)
            if peer is None:
                buffers.append(storage)
                continue
            i = next(
                i
                for i, b in enumerate(buffers)
                if b.format_descriptors[0].buffer_index == peer
            )
            old = buffers[i]
            if storage.total_size != old.total_size:
                raise ValueError("attention and score buffer sizes disagree")
            buffers[i] = tt.CBDescriptor(
                total_size=old.total_size,
                core_ranges=targets,
                format_descriptors=[*old.format_descriptors, *src],
            )
        if pairs:
            raise ValueError("missing score buffers for attention")
        return buffers

    def bind(self, tt, stages, static, packets, output, visible_end):
        queries = [stage["query_prepare"]["compact"] for stage in stages]
        reads = dict(
            query=queries[0],
            ids=packets,
            dense=static["dense_k"],
            values=static["kv8"],
        )
        rc, rr = (
            (hybrid.RC_GROW, hybrid.RR_GROW) if self.growing else (hybrid.RC, hybrid.RR)
        )
        if self.growing:
            reads["visible_end"] = visible_end
        rr = rr.then(hybrid.RESIDENT_SLOT)
        wr = hybrid.WR.then(hybrid.OUTPUT_BLOCK)
        addresses = {name: t.buffer_address() for name, t in reads.items()}
        rows = {}
        for query, stage in zip(queries, stages, strict=True):
            addresses["query"] = query.buffer_address()
            for slot, task in enumerate(stage["tasks"]):
                for lane in range(task.rows):
                    rows[task.first + lane] = (
                        rr.pack(
                            **addresses,
                            slot=task.kv,
                            head=lane,
                            query_slot=slot,
                            packet_slot=task.first // TILE_ROWS,
                        ),
                        wr.pack(
                            values=addresses["values"],
                            output=output[task.kv].buffer_address(),
                            slot=task.kv,
                            head=lane,
                            block=task.block,
                        ),
                    )
        writes = dict(values=static["kv8"], output=output[0])
        ct = (
            rc.pack(tt, tensors=reads, context=self.zones.context, handoff_bytes=768),
            hybrid.WC.pack(tt, tensors=writes, context=self.zones.context),
        )
        return Bindings(self, [*reads.values(), *queries[1:], *output], rows, ct)


@dataclass(frozen=True)
class Bindings:
    plan: Attention
    io: list
    rows: dict
    ct: tuple

    def roots(self, final):
        """Only active final-rank roots receive a tail invocation."""
        head, role = (final.rt.offset(v) for v in ("head", "helper"))
        by_worker = {i: row[head] for i, row in enumerate(final.rows) if row[role] == 0}
        if sorted(by_worker.values()) != sorted(self.rows):
            raise ValueError("each Q head needs exactly one attention root")
        return {i: self.rows[h] for i, h in by_worker.items()}
