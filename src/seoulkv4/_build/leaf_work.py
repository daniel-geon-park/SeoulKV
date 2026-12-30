"""Materialize a trace-independent packet of seven Leaf jobs on each worker."""

from dataclasses import dataclass
from enum import IntEnum

from seoulkv4._kernels.common.argument_abi import layout
from . import dm, leaf_schedule as s
from .leaf_scoring import ARGS as SCORE, SPILL, FRESH_HISTORY


class Op(IntEnum):
    GATHER = 0
    TILE = 1
    ONE = 2
    READER = 3
    WRITER = 4
    TWO = 5
    EMIT = 6


# The wire layout is also the named ABI of the eager kernel. The first
# words bind TensorAccessors. Page offsets select a range inside an arena.
GATHER = "keys indices centroids first last live id_offset key_base cent_base key_row center_row"
TILE = "rows tiles first last src dst rows_count row_base source_row"
UPDATE = (
    "keys routes tiles output key_base route_base tile_base out_base rows "
    "shards cfirst groups key_row center_row route_page"
)
EMIT = (
    "labels tokens local_centroids centroids memberships first last offset leaf "
    "cfirst clast label_base cent_base key_row center_row"
)
ASSIGN = " ".join(field.name for field in SCORE.fields)
FINAL = " ".join(field.name for field in SPILL.fields)
# Top-1 and top-2 share the scorer ABI. Only the update program reads
# the extra top-1 word, the number of writers in this bucket.
FIELDS = [
    x.split()
    for x in (GATHER, TILE, ASSIGN + " parts", UPDATE, UPDATE, FINAL, EMIT)
]
WORDS = 16
PACKET = len(Op) * WORDS
# One private uint16 ID per row. A score worker only handles a contiguous
# subset of a single bucket. ADVANCE replaces the seven records alone.
LOCAL_WORDS = PACKET + s.MAX_ROWS // 2
PAGES = dict(
    source=512,
    seeds=64,
    tokens=64,
    result=512,
    memberships=64,
    centers=512,
    labels=64,
    routes=64,
    key_tiles=2048,
    center_tiles=2048,
)


def _header():
    fields = []
    for op, names in zip(Op, FIELDS, strict=True):
        if len(names) > WORDS:
            raise ValueError("Leaf argument packet exceeds one record")
        fields.append(
            f"struct alignas(64) {op.name}Record {{ uint32_t {', '.join(names)}; }};"
        )
        fields.append(f"static_assert(sizeof({op.name}Record) == 64);")
        fields.append(f"constexpr uint32_t op_{op.name} = {int(op)};")
    return (
        s.HEADER
        + "\n".join(fields)
        + f"\nconstexpr uint32_t packet_bytes = {4 * PACKET};\n"
        + f"constexpr uint32_t fresh_history = {FRESH_HISTORY};\n"
    )


# One RISC for each (batch, operation). Each writes a disjoint 64-byte
# stripe of every packet. The write barrier precedes the next program.
GENERATE = r"""
const uint32_t stage = get_arg_val<uint32_t>(BUILD_RT_STAGE);
const uint32_t batch = get_arg_val<uint32_t>(BUILD_RT_BATCH);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
auto* slices = reinterpret_cast<BucketSlice*>(base);
noc_async_read(placement.get_noc_addr(batch), base, slots * sizeof(BucketSlice));
const uint32_t start = base + slots * sizeof(BucketSlice);
auto* data = reinterpret_cast<uint32_t*>(start);
for (uint32_t j = 0; j < worker_count*16; ++j) data[j] = 0;
noc_async_read_barrier();

// GATHER, TILE and UPDATE read the stable partition directly. The
// original row and the padded arena destination may differ.
const uint32_t x = get_arg_val<uint32_t>(BUILD_RT_SOURCE);
const uint32_t c = get_arg_val<uint32_t>(BUILD_RT_CENTERS);
const uint32_t lab = get_arg_val<uint32_t>(BUILD_RT_LABELS);
const uint32_t route = get_arg_val<uint32_t>(BUILD_RT_ROUTES);
const uint32_t xt = get_arg_val<uint32_t>(BUILD_RT_KEY_TILES);
const uint32_t ct = get_arg_val<uint32_t>(BUILD_RT_CENTER_TILES);
uint32_t count = 0;
while (count < slots && slices[count].rows) ++count;
uint32_t cursor = 0;
if (stage == op_READER || stage == op_WRITER) {
    const uint32_t shift = stage == op_WRITER ? worker_count : 0;
    // The writer and reader share the same wire layout.
    auto* out = reinterpret_cast<READERRecord*>(start);
    for (uint32_t i=0; i<count; ++i) {
        const auto& b = slices[i];
        if (b.rows < b.leaves) continue;
        for (uint32_t j=0; j<b.groups(); ++j, ++cursor) {
            if (cursor < shift || cursor >= shift+worker_count) continue;
            out[cursor-shift] = {x, route, ct, c, x, route, ct, c, b.rows, (b.rows+255)/256,
                                  j*32, b.groups(), b.offset, b.center_row, b.route_page};
        }
    }
} else if (stage == op_ONE || stage == op_TWO) {
    const bool top_one = stage == op_ONE;
    const uint32_t span = top_one ? 128 : 64, width = top_one ? 16 : 32;
    uint32_t low = 1, high = 1;
    for (uint32_t i=0; i<count; ++i) {
        auto& b = slices[i];
        if (top_one && b.rows < b.leaves) continue;
        const uint32_t tail = b.leaves % span;
        b.pad = width*(b.leaves/span) + (width < tail ? width : tail) + 10;
        if (b.pad > low) low = b.pad;
        if (b.keys()*b.pad > high) high = b.keys()*b.pad;
    }
    auto parts = [](const BucketSlice& b, uint32_t limit) -> uint32_t {
        return b.pad ? 1 + (b.keys()-1)/(limit/b.pad) : 0;
    };
    while (low < high) {
        const uint32_t mid = (low+high)/2;
        uint32_t required = 0;
        for (uint32_t i=0; i<count; ++i) required += parts(slices[i], mid);
        if (required <= worker_count) high = mid;
        else low = mid+1;
    }
    auto* one = reinterpret_cast<ONERecord*>(start);
    auto* two = reinterpret_cast<TWORecord*>(start);
    for (uint32_t i=0; i<count; ++i) {
        const auto& b = slices[i];
        const uint32_t tasks = parts(b, low);
        for (uint32_t j=0; j<tasks; ++j) {
            const uint32_t first = b.keys()*j/tasks, last = b.keys()*(j+1)/tasks;
            if (top_one) {
                one[cursor++] = {xt, ct, lab, first, last, b.rows, b.leaves,
                                 fresh_history, route, b.key_row, b.center_row, b.route_page, tasks};
            } else {
                two[cursor++] = {xt, ct, lab, first, last, b.rows, b.leaves, 0, 0,
                                 b.key_row, b.center_row, b.route_page,
                                 get_arg_val<uint32_t>(BUILD_RT_TOKENS),
                                 get_arg_val<uint32_t>(BUILD_RT_MEMBERSHIPS), b.offset, b.leaf};
            }
        }
    }
} else {
    const bool tile = stage == op_TILE;
    const uint32_t entries = tile ? 2*count : count;
    auto size = [&](uint32_t i) -> uint32_t {
        if (tile) return (i&1) ? slices[i/2].groups() : slices[i/2].keys();
        return stage == op_GATHER ? 32*slices[i].groups() : slices[i].rows;
    };
    uint32_t total = 0;
    for (uint32_t i=0; i<entries; ++i) total += size(i);
    const uint32_t available = worker_count - entries + 1;
    const uint32_t chunk = (total + available - 1) / available;
    for (uint32_t i=0; i<entries; ++i) {
        const auto& b = slices[tile ? i/2 : i];
        const uint32_t n = size(i);
        for (uint32_t first=0; first<n; first+=chunk, ++cursor) {
            const uint32_t last = first+chunk < n ? first+chunk : n;
            if (stage == op_GATHER) {
                reinterpret_cast<GATHERRecord*>(start)[cursor] = {
                    x, get_arg_val<uint32_t>(BUILD_RT_SEEDS), c, first, last, b.leaves,
                    b.leaf, x, c, b.offset, b.center_row};
            } else if (tile) {
                reinterpret_cast<TILERecord*>(start)[cursor] = {
                    x, xt, first, last, (i&1) ? c : x, (i&1) ? ct : xt,
                    (i&1) ? 32*b.groups() : b.rows, (i&1) ? b.center_row : b.key_row,
                    (i&1) ? b.center_row : b.offset};
            } else {
                reinterpret_cast<EMITRecord*>(start)[cursor] = {
                    lab, get_arg_val<uint32_t>(BUILD_RT_TOKENS), c,
                    get_arg_val<uint32_t>(BUILD_RT_RESULT), get_arg_val<uint32_t>(BUILD_RT_MEMBERSHIPS),
                    first, last, b.offset, b.leaf, b.leaves*first/b.rows, b.leaves*last/b.rows,
                    lab, c, b.key_row, b.center_row};
            }
        }
    }
}
for (uint32_t w=0; w<worker_count; ++w)
    noc_async_write(start + 64*w, work.get_noc_addr(batch*worker_count+w) + 64*stage, 64);
noc_async_write_barrier();
"""


def local_packets(tt, device, words=LOCAL_WORDS):
    grid = device.compute_with_storage_grid_size()
    _, cores = dm.worker_layout(tt, grid.x, grid.y, 0, s.WORKERS)
    spec = tt.ShardSpec(cores, [1, words], tt.ShardOrientation.ROW_MAJOR)
    config = tt.MemoryConfig(
        tt.TensorMemoryLayout.HEIGHT_SHARDED, tt.BufferType.L1, spec
    )
    return tt.allocate_tensor_on_device(
        tt.Shape((s.WORKERS, words)), tt.uint32, tt.ROW_MAJOR_LAYOUT, device, config
    )


def generate(tt, device, placement, operands, *, queue=None):
    row_bytes = 2 * int(operands["source"].shape[-1])
    pages = dict(PAGES, source=row_bytes, result=row_bytes, centers=row_bytes)
    work = dm.allocate(tt, device, s.BATCHES * s.WORKERS, PACKET, tt.uint32)
    dm.launch(
        tt,
        device,
        GENERATE,
        dict(placement=placement, work=work, **operands),
        queue=queue,
        pages=dict(placement=s.SLOTS * 32, work=4 * PACKET, **pages),
        scalars={},
        jobs=[dict(stage=int(op), batch=b) for b in range(s.BATCHES) for op in Op],
        scratch=s.SLOTS * 32 + s.WORKERS * 64,
        preamble=_header(),
    )
    return work


@dataclass(frozen=True)
class Packet:
    local: object
    op: Op
    workers = s.WORKERS
    route_capacity = s.MAX_CENTERS

    @property
    def names(self):
        return FIELDS[self.op]

    @property
    def paired(self):
        return self.op in (Op.TILE, Op.READER)

    @property
    def history_offset(self):
        if self.op != Op.ONE:
            return 0
        if int(self.local.shape[-1]) < LOCAL_WORDS:
            raise ValueError("Leaf score packet has no room for winner history")
        return (PACKET - self.op * WORDS) * 4

    @property
    def emit_header(self):
        if self.op != Op.TWO or int(self.local.shape[-1]) < LOCAL_WORDS:
            raise ValueError("Leaf center publication needs the full top-two shard")
        # The EMIT job is independent of this worker's score range.
        return (
            layout(*FIELDS[Op.EMIT]).cpp_defines(
                "EMIT", base=(Op.EMIT - self.op) * WORDS
            )
            + f"#define EMIT_SCRATCH {(PACKET - self.op * WORDS) * 4}\n"
            + f"#define EMIT_CAPACITY {(LOCAL_WORDS - PACKET) * 4}\n"
        )

    def address(self, writer=0):
        # TILE has one range shared by reader, TRISCs and writer. UPDATE
        # alone has an independent job in the following packet slot.
        op = Op.WRITER if self.op == Op.READER and writer else self.op
        return self.local.buffer_address() + op * WORDS * 4
