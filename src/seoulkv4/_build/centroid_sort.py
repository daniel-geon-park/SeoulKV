"""Stable two-digit sort of the positive binary16 centroid magnitudes."""

from .centroid_sfpu import HEADER, INCLUDES, buffers
from .dm import allocate, dataflow_program

# A digit pass starts with one private 256-bin histogram per contiguous shard.
# Each token in the intermediate buffer carries the original UInt16 row ID.
READ = r"""
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t shard = get_arg_val<uint32_t>(BUILD_RT_SHARD);
const uint32_t first = get_arg_val<uint32_t>(BUILD_RT_FIRST);
const uint32_t n = get_arg_val<uint32_t>(BUILD_RT_LENGTH);
const bool high = get_arg_val<uint32_t>(BUILD_RT_HIGH);
auto keys = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
for (uint32_t j = 0; j < n; j += 64) {
    const uint32_t page = (first+j)/64;
    noc_async_read(high ? get_noc_addr(page, tagged) : get_noc_addr(page, ranges),
                   base + 4*j, 256);
}
"""

COUNT = (
    READ
    + r"""
const uint32_t bins = base + 4096;
auto counts = reinterpret_cast<tt_l1_ptr uint32_t*>(bins);
for (uint32_t i = 0; i < 256; ++i) counts[i] = 0;
noc_async_read_barrier();
for (uint32_t i = 0; i < n; ++i)
    ++counts[(keys[i] >> (high ? 24 : 0)) & 255u];
noc_async_write(bins, get_noc_addr(shard/4, hist) + 1024*(shard%4), 1024);
noc_async_write_barrier();
"""
)

SCATTER = (
    HEADER
    + READ
    + r"""
constexpr auto in = SKV4_CB_INPUT, out = SKV4_CB_OUTPUT;
const uint32_t shards = get_arg_val<uint32_t>(BUILD_RT_SHARDS);
for (uint32_t i = 0; i < shards; i += 4) {
    cb_reserve_back(in, 1);
    noc_async_read(get_noc_addr(i/4, hist), get_write_ptr(in), 4096);
    noc_async_read_barrier();
    cb_push_back(in, 1);
}
cb_wait_front(out, 1);
auto totals = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(out));
auto starts = reinterpret_cast<tt_l1_ptr uint32_t*>(base + 4096);
uint32_t offset = 0, invalid = 0;
for (uint32_t digit = 0; digit < 256; ++digit) {
    // Within a digit, the preceding shards have lower original positions.
    starts[digit] = offset + totals[256+digit];
    const uint32_t count = totals[digit];
    offset += count;
    if (digit >= 128) invalid |= count;
}
cb_pop_front(out, 1);
// Match both source and destination low bits for narrow NoC writes.
const uint32_t stage = base + 5120;
for (uint32_t j = 0; j < n; ++j) {
    const uint32_t value = keys[j];
    const uint32_t rank = starts[(value >> (high ? 24 : 0)) & 255u]++;
    const uint32_t addr = stage + 128*j;
    if (high) {
        const uint32_t id = value & 65535u;
        const uint32_t a = addr + 4*(rank%16), b = addr + 64 + 4*(id%16);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a) = id;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b) = rank;
        noc_async_write(a, get_noc_addr(rank/16, permutation)+4*(rank%16), 4);
        noc_async_write(b, get_noc_addr(id/16, inverse)+4*(id%16), 4);
    } else {
        const uint32_t a = addr + 4*(rank%16);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a) = (value << 16) | (first+j);
        noc_async_write(a, get_noc_addr(rank/64, tagged)+4*(rank%64), 4);
    }
}
if (high && !shard) {
    for (uint32_t i = 0; i < 16; ++i) keys[i] = i == 0 ? invalid : 0;
    noc_async_write(base, get_noc_addr(0, status), 64);
}
noc_async_write_barrier();
"""
)

PREFIX = (
    INCLUDES
    + r"""
inline void add_histograms(uint32_t first, uint32_t shard, uint32_t shards) {
    // Four contiguous histograms per input tile. Each 256-word strip
    // consists of eight Dst vectors. Ignore the final tile's unused strips.
    if (first == 0) {
        for (uint32_t j = 0; j < 8; ++j) store(32+j, vUInt(0u));
    }
    for (uint32_t k = 0; k < 4 && first+k < shards; ++k) {
        if (first+k == shard) {
            for (uint32_t j = 0; j < 8; ++j) store(40+j, word(32+j));
        }
        for (uint32_t j = 0; j < 8; ++j) store(32+j, word(32+j) + word(j+8*k));
    }
}
}
#endif

void kernel_main() {
    constexpr auto in = SKV4_CB_INPUT, out = SKV4_CB_OUTPUT;
    [[maybe_unused]] const uint32_t shard = get_arg_val<uint32_t>(BUILD_RT_SHARD);
    const uint32_t shards = get_arg_val<uint32_t>(BUILD_RT_SHARDS);
    compute_kernel_hw_startup(in, in, out);
    copy_tile_to_dst_init_short(in);
    MATH(SFPU_UNARY_INIT(unused));
    tile_regs_acquire();
    for (uint32_t i = 0; i < shards; i += 4) {
        cb_wait_front(in, 1);
        copy_tile(in, 0, 0);
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
            add_histograms, 0, VectorMode::None, i, shard, shards));
        cb_pop_front(in, 1);
    }
    tile_regs_commit();
    cb_reserve_back(out, 1);
    tile_regs_wait();
    pack_tile(1, out);
    tile_regs_release();
    cb_push_back(out, 1);
}
"""
)


def stable_order(tt, device, *, nc, ranges, inverse, permutation, status, queue=None):
    """Sort by low then high byte, keeping each worker's input order stable."""
    grid = device.compute_with_storage_grid_size()
    workers = grid.x * grid.y
    width = 512 if nc <= workers * 512 else 1024
    shards = (nc + width - 1) // width
    tagged = allocate(tt, device, (nc + 63) // 64, 64, tt.uint32)
    hist = allocate(tt, device, (shards + 3) // 4, 1024, tt.uint32)
    common = dict(ranges=ranges, tagged=tagged, hist=hist)
    pages = dict(ranges=256, tagged=256, hist=4096)
    programs = []
    for high in (0, 1):
        work = [
            dict(
                shard=i,
                shards=shards,
                first=i * width,
                length=min(nc - i * width, width),
                high=high,
            )
            for i in range(shards)
        ]
        programs.append(
            dataflow_program(
                tt,
                device,
                COUNT,
                common,
                pages=pages,
                scalars={},
                jobs=work,
                scratch=5120,
            )
        )
        programs.append(
            dataflow_program(
                tt,
                device,
                SCATTER,
                dict(common, inverse=inverse, permutation=permutation, status=status),
                pages=dict(pages, inverse=64, permutation=64, status=64),
                scalars={},
                jobs=work,
                scratch=5120 + 128 * width,
                compute=PREFIX,
                compute_cbs=buffers(tt),
                compute_uses_jobs=True,
            )
        )
    if queue is not None:
        for args in programs:
            queue.submit(args)
        queue.fence()
        return
    try:
        for args in programs:
            tt.generic_op(*args)
    finally:
        tt.synchronize_device(device)
