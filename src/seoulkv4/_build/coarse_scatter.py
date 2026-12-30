"""Ordered row-gather reduction for bounded Coarse Lloyd shards."""

from enum import IntEnum

from seoulkv4._kernels.common.cb_layout import cpp_defines
from . import dm


class CB(IntEnum):
    KEYS = 2
    TAGS = 3
    SUMS = 4
    PEER_KEYS = 5
    PEER_TAGS = 6
    PEER_SUMS = 7


HEADER = cpp_defines(CB) + """
constexpr uint32_t batch_tiles = 4;
constexpr uint32_t end_group = 1u << 31;
"""

DATAFLOW = HEADER + f"#define PARTIAL_READER {int(dm.BuildCB.SCRATCH)}\n" + r"""
constexpr uint32_t centers = get_compile_time_arg_val(BUILD_CT_CENTERS);
static_assert(centers <= 128 && centers % 32 == 0);
const uint32_t worker = get_arg_val<uint32_t>(BUILD_RT_WORKER);
const uint32_t start = worker * centers;
constexpr bool peer = BUILD_SCRATCH != PARTIAL_READER;
constexpr uint32_t in = peer ? SKV4_CB_PEER_KEYS : SKV4_CB_KEYS;
constexpr uint32_t tags_cb = peer ? SKV4_CB_PEER_TAGS : SKV4_CB_TAGS;
constexpr uint32_t out = peer ? SKV4_CB_PEER_SUMS : SKV4_CB_SUMS;
const uint32_t first = get_arg_val<uint32_t>(BUILD_RT_FIRST);
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
const uint32_t n = last - first;
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t labels_base = base + centers*64;
const auto ids = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(labels_base);
const uint32_t pages = (last+31)/32 - first/32;
for (uint32_t i = 0; i < pages; ++i)
    noc_async_read<64>(labels.get_noc_addr(first/32+i), labels_base+i*64, 64);
auto id = [&](uint32_t r) -> uint32_t {
    const uint32_t i = first%32 + r;
    return ids[(i/32)*64 + i%32];
};
// Each RISC owns alternating complete quartets. The two private
// queues can progress independently, including on an empty quartet.
auto cnt = reinterpret_cast<tt_l1_ptr uint32_t*>(base);
for (uint32_t c = 0; c < centers; ++c) cnt[16*c] = 0;
// At most 64 x 32 rows per worker. Pack the 11-bit local row and its
// nonzero four-bit tag together, leaving zero for the end of a list.
auto links = reinterpret_cast<tt_l1_ptr uint16_t*>(labels_base + pages*64);
uint32_t heads[centers/4]{};
noc_async_read_barrier();
// Prepend in reverse order to sum every centroid in token order.
for (uint32_t r = n; r > 0;) {
    const uint32_t c = id(--r);
    if (((c/4) & 1u) != uint32_t(peer)) continue;
    ++cnt[16*c];
    links[r] = heads[c/4];
    heads[c/4] = (r << 4) | 4u | (c & 3u);
}
for (uint32_t g = peer; g < centers/4; g += 2) {
    uint32_t link = heads[g];
    // Even an empty quartet emits one tag and an all-zero sum tile.
    do {
        cb_reserve_back(in, batch_tiles);
        cb_reserve_back(tags_cb, 1);
        const uint32_t data = get_write_ptr(in);
        auto tags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(tags_cb));
        for (uint32_t t = 0; t < batch_tiles; ++t) {
            uint32_t word = 0;
            for (uint32_t i = 0; i < 4 && link; ++i) {
                const uint32_t r = link >> 4;
                noc_async_read<2*SKV4_DIM>(keys.get_noc_addr(first+r), data+t*2048+i*512, 2*SKV4_DIM);
                word |= (link & 15u) << (4*i);
                link = links[r];
            }
            tags[t] = word | (!link ? end_group : 0);
            if (!link) break;
        }
        noc_async_read_barrier();
        cb_push_back(in, batch_tiles);
        cb_push_back(tags_cb, 1);
    } while (link);
}
// Keep all output groups in their CB so the readers cannot block the
// compute stream by waiting for input space before draining results.
for (uint32_t g = peer; g < centers/4; g += 2) {
    const uint32_t c = g*4;
    cb_wait_front(out, 1);
    const uint32_t data = get_read_ptr(out);
    for (uint32_t i = 0; i < 4; ++i) {
        noc_async_write<64>(base+(c+i)*64, counts.get_noc_addr(start+c+i), 64);
        noc_async_write<4*SKV4_DIM>(data+i*1024, sums.get_noc_addr(start+c+i), 4*SKV4_DIM);
    }
    noc_async_write_barrier();
    cb_pop_front(out, 1);
}
"""


COMPUTE = HEADER + r"""
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void add_members(uint32_t word, uint32_t reset) {
    if (reset) {
        #pragma GCC unroll 32
        for (uint32_t i = 0; i < 32; ++i) sfpi::dst_reg[32+i] = 0.f;
    }
    for (uint32_t src = 0; src < 4 && (word & 4u); ++src, word >>= 4) {
        const uint32_t offset = 32 + 8*(word & 3u);
        #pragma GCC unroll 8
        for (uint32_t k = 0; k < SKV4_TILES; ++k) {
            sfpi::vFloat x = sfpi::dst_reg[8*src+k];
            sfpi::vFloat acc = sfpi::dst_reg[offset+k];
            sfpi::dst_reg[offset+k] = acc + x;
        }
    }
}
}
#endif
void kernel_main() {
    compute_kernel_hw_startup(SKV4_CB_KEYS, SKV4_CB_KEYS, SKV4_CB_SUMS);
    copy_tile_to_dst_init_short(SKV4_CB_KEYS);
    MATH(SFPU_UNARY_INIT(unused));
    const uint32_t groups = get_arg_val<uint32_t>(BUILD_RT_GROUPS);
    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t in = (g & 1u) ? SKV4_CB_PEER_KEYS : SKV4_CB_KEYS;
        const uint32_t tags = (g & 1u) ? SKV4_CB_PEER_TAGS : SKV4_CB_TAGS;
        const uint32_t out = (g & 1u) ? SKV4_CB_PEER_SUMS : SKV4_CB_SUMS;
        tile_regs_acquire();
        [[maybe_unused]] uint32_t first = 1;
        bool done = false;
        do {
            cb_wait_front(tags, 1);
            cb_wait_front(in, batch_tiles);
            for (uint32_t t = 0; t < batch_tiles; ++t) {
                const uint32_t word = read_tile_value(tags, 0, t);
                copy_tile(in, t, 0);
                MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
                    add_members, 0, VectorMode::None, word, first));
                first = 0;
                done = (word & end_group) != 0;
                if (done) break;
            }
            cb_pop_front(in, batch_tiles);
            cb_pop_front(tags, 1);
        } while (!done);
        tile_regs_commit();
        cb_reserve_back(out, 1);
        tile_regs_wait();
        pack_tile(1, out);
        tile_regs_release();
        cb_push_back(out, 1);
    }
}
"""


def program(tt, device, rows, labels, sums, counts, centers, work, tiles):
    dim = int(rows.shape[-1])
    jobs = [dict(job, worker=w, groups=centers // 4) for w, job in enumerate(work)]
    if tiles > 64 or centers > 128 or centers % 32:
        raise ValueError("Coarse row gather exceeds the packed schedule")
    return dm.dataflow_program(
        tt,
        device,
        DATAFLOW,
        dict(keys=rows, labels=labels, sums=sums, counts=counts),
        pages=dict(keys=2 * dim, labels=64, sums=4 * dim, counts=64),
        scalars=dict(centers=centers),
        head_dim=dim,
        jobs=jobs,
        writer_jobs=jobs,
        # Per-center counts, label pages and one link per live row.
        scratch=centers * 64 + tiles * 128,
        compute=COMPUTE,
        compute_uses_jobs=True,
        compute_cbs=(
            (CB.KEYS, tt.bfloat16, 2048, 16),
            (CB.TAGS, tt.uint32, 4096, 4),
            (CB.SUMS, tt.float32, 4096, centers // 8),
            (CB.PEER_KEYS, tt.bfloat16, 2048, 16),
            (CB.PEER_TAGS, tt.uint32, 4096, 4),
            (CB.PEER_SUMS, tt.float32, 4096, centers // 8),
        ),
        dst_full_sync=True,
    )
