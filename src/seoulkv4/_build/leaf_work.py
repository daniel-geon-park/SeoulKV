"""Materialize a trace-independent packet of eight Leaf jobs on each worker."""

from dataclasses import dataclass
from enum import IntEnum

from . import dm, leaf_schedule as s
from .leaf_scoring import ARGS as SCORE


class Op(IntEnum):
    COPY = 0
    GATHER = 1
    TILE = 2
    ONE = 3
    READER = 4
    WRITER = 5
    TWO = 6
    EMIT = 7


# The wire layout is also the named ABI of the eager kernel. The first
# words bind TensorAccessors. Page offsets select a range inside an arena.
COPY = "keys output label_rows first last label_base offset dest key_row"
GATHER = "keys indices centroids first last live id_offset key_base cent_base key_row center_row"
TILE = "rows tiles first last src dst rows_count row_base"
UPDATE = (
    "keys routes tiles output key_base route_base tile_base out_base rows "
    "shards cfirst groups key_row center_row route_page"
)
EMIT = (
    "labels tokens local_centroids centroids memberships first last offset leaf "
    "cfirst clast label_base cent_base key_row center_row"
)
ASSIGN = " ".join(field.name for field in SCORE.fields)
FIELDS = [x.split() for x in (COPY, GATHER, TILE, ASSIGN, UPDATE, UPDATE, ASSIGN, EMIT)]
WORDS = 16
PACKET = len(Op) * WORDS
PAGES = dict(
    source=512,
    seeds=64,
    tokens=64,
    result=512,
    memberships=64,
    keys=512,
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
    )


# One RISC for each (batch, operation). Each writes a disjoint 64-byte
# stripe of every packet. The write barrier precedes the next program.
GENERATE = r"""
const uint32_t stage = get_arg_val<uint32_t>(BUILD_RT_STAGE);
const uint32_t batch = get_arg_val<uint32_t>(BUILD_RT_BATCH);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
auto* slices = reinterpret_cast<BucketSlice*>(base);
noc_async_read(get_noc_addr(batch, placement), base, slots * sizeof(BucketSlice));
const uint32_t start = base + slots * sizeof(BucketSlice);
auto* data = reinterpret_cast<uint32_t*>(start);
for (uint32_t j = 0; j < worker_count*16; ++j) data[j] = 0;
noc_async_read_barrier();

const uint32_t x = get_arg_val<uint32_t>(BUILD_RT_KEYS);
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
                                  j*32, b.groups(), b.key_row, b.center_row, b.route_page};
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
    auto* out = reinterpret_cast<ONERecord*>(start);
    for (uint32_t i=0; i<count; ++i) {
        const auto& b = slices[i];
        const uint32_t tasks = parts(b, low);
        for (uint32_t j=0; j<tasks; ++j) {
            out[cursor++] = {xt, ct, lab, b.keys()*j/tasks, b.keys()*(j+1)/tasks,
                             b.rows, b.leaves, uint32_t(top_one), top_one ? route : 0,
                             b.key_row, b.center_row, b.route_page};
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
            if (stage == op_COPY) {
                reinterpret_cast<COPYRecord*>(start)[cursor] = {
                    get_arg_val<uint32_t>(BUILD_RT_SOURCE), x, lab, first, last,
                    lab, b.offset, x, b.key_row};
            } else if (stage == op_GATHER) {
                reinterpret_cast<GATHERRecord*>(start)[cursor] = {
                    x, get_arg_val<uint32_t>(BUILD_RT_SEEDS), c, first, last, b.leaves,
                    b.leaf, x, c, b.key_row, b.center_row};
            } else if (tile) {
                reinterpret_cast<TILERecord*>(start)[cursor] = {
                    x, xt, first, last, (i&1) ? c : x, (i&1) ? ct : xt,
                    (i&1) ? 32*b.groups() : b.rows, (i&1) ? b.center_row : b.key_row};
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
    noc_async_write(start + 64*w, get_noc_addr(batch*worker_count+w, work) + 64*stage, 64);
noc_async_write_barrier();
"""

ACTIVATE = r"""
const uint32_t index = get_arg_val<uint32_t>(BUILD_RT_INDEX);
const uint32_t local = get_arg_val<uint32_t>(BUILD_RT_LOCAL);
noc_async_read(get_noc_addr(index, work), local, get_compile_time_arg_val(BUILD_CT_BYTES));
noc_async_read_barrier();
"""


def local_packets(tt, device, words=PACKET):
    grid = device.compute_with_storage_grid_size()
    _, cores = dm.worker_layout(tt, grid.x, grid.y, 0, s.WORKERS)
    spec = tt.ShardSpec(cores, [1, words], tt.ShardOrientation.ROW_MAJOR)
    config = tt.MemoryConfig(
        tt.TensorMemoryLayout.HEIGHT_SHARDED, tt.BufferType.L1, spec
    )
    return tt.allocate_tensor_on_device(
        tt.Shape((s.WORKERS, words)), tt.uint32, tt.ROW_MAJOR_LAYOUT, device, config
    )


def generate(tt, device, placement, operands):
    work = dm.allocate(tt, device, s.BATCHES * s.WORKERS, PACKET, tt.uint32)
    dm.launch(
        tt,
        device,
        GENERATE,
        dict(placement=placement, work=work, **operands),
        pages=dict(placement=s.SLOTS * 32, work=4 * PACKET, **PAGES),
        scalars={},
        jobs=[dict(stage=int(op), batch=b) for b in range(s.BATCHES) for op in Op],
        scratch=s.SLOTS * 32 + s.WORKERS * 64,
        preamble=_header(),
    )
    return work


def activate(tt, device, work, local, batch):
    dm.launch(
        tt,
        device,
        ACTIVATE,
        dict(work=work),
        pages=dict(work=4 * PACKET),
        scalars=dict(bytes=4 * PACKET),
        jobs=[
            dict(index=batch * s.WORKERS + i, local=local.buffer_address())
            for i in range(s.WORKERS)
        ],
        scratch=64,
        defer_sync=True,
    )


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
        return self.op == Op.READER

    def address(self, writer=0):
        return self.local.buffer_address() + (self.op + writer) * WORDS * 4
