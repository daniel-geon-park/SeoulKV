"""Explicit Stage1.5 dataflow, matrix, TopK and tree phases. No rendered-source edits."""

from seoulkv4._spec import MIDDLE_BLOCK_ROWS, TilePlan, kernel_layout
from seoulkv4._kernels.codegen.compact_rows import GATHER, MIDDLE_PARTITION
from seoulkv4._kernels.codegen.plane_tiles import COMPACT_PLANE
from seoulkv4._kernels.stage15.abi import Stage15Semaphore as SEM
from seoulkv4._kernels.common.semaphore_layout import cpp_defines as semaphore_defines

from seoulkv4._kernels.stage15.abi import Stage15CB as CB
from seoulkv4._kernels.common.cb_layout import cpp_defines
from seoulkv4._kernels.common.seoulkv4_cluster_blocks import PREFIX_BLOCK_ROWS

from seoulkv4._kernels.codegen.preprocessor import profile_defines
from seoulkv4._kernels.stage15.abi import stage15_defines


# Each data mover compacts its own range of the same sorted list.
COPY_PREFIX_RUNS = r"""
inline void copy_prefix_runs(const volatile tt_l1_ptr uint32_t* selected,
                             uint32_t begin, uint32_t end,
                             uint32_t keys, uint32_t output) {
    constexpr uint32_t bytes_per_key = SKV4_DIM / 4;
    for (uint32_t next = begin; next < end;) {
        const uint32_t start = next++;
        const uint32_t first_key = selected[start];
        while (next < end && selected[next] == first_key + (next - start)) {
            ++next;
        }
        noc_async_read(get_noc_addr(keys + first_key * bytes_per_key),
                       output + start * bytes_per_key, (next - start) * bytes_per_key);
    }
    noc_async_read_barrier();
}
"""


ID_REQUESTS = r"""    // Borrow the empty prefix pages until both RISCs have their IDs.
    // At most 12 leading and 12 trailing bytes per source are unused.
    static_assert(32 * SKV4_PREFIX_BYTES >= 32 * 4 + 24 * NW);
    uint32_t tmp = direct_base, copies = 0, start_id = 0;
    for (uint32_t w = 0; w < NW && active && start_id < hi_out; ++w) {
        const uint32_t end_id = counts[w * 8 + 2];
        const uint32_t a = lo > start_id ? lo : start_id;
        const uint32_t b = hi_out < end_id ? hi_out : end_id;
        if (a < b) {
            const uint32_t off = split ? HALF_IDS - counts[w * 8 + 3] : 0;
            const uint32_t from = off + a - start_id;
            const uint32_t dest = a - lo, take = b - a;
            const uint64_t src = ip_peer(w, pool + from * 4);
            if (((from ^ dest) & 3) == 0) {
                noc_async_read(src, own_idp + dest * 4, take * 4);
            } else {
                const uint32_t out = tmp + (from * 4 & 15u);
                noc_async_read(src, out, take * 4);
                tmp = (out + take * 4 + 15) & ~15u;
                // Reuse consumed records. Diagnostic fields 4..7 stay live.
                counts[copies * 8] = out;
                counts[copies * 8 + 1] = dest;
                counts[copies * 8 + 2] = take;
                ++copies;
            }
        }
        start_id = end_id;
    }
"""


ID_COMPACTION = r"""    noc_async_read_barrier();
    for (uint32_t i = 0; i < copies; ++i) {
        const auto in = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(counts[i * 8]);
        const uint32_t dest = counts[i * 8 + 1], take = counts[i * 8 + 2];
        #pragma GCC unroll 8
        for (uint32_t j = 0; j < take; ++j)
            own_ids[dest + j] = in[j];
    }
"""


# Prefetch independent IDs, but update each bitmap word in order. Several
# consecutive IDs can set different bits in the same word.
BITMAP_FILL = r"""
inline void fill_bitmap(volatile tt_l1_ptr uint32_t* bitmap,
                        const volatile tt_l1_ptr uint32_t* ids,
                        uint32_t count, uint32_t domain) {
    uint32_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const uint32_t batch[4] = {ids[i], ids[i+1], ids[i+2], ids[i+3]};
        #pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t p = batch[j];
            if (p < domain) bitmap[p >> 5] |= 1u << (p & 31u);
        }
    }
    for (; i < count; ++i) {
        const uint32_t p = ids[i];
        if (p < domain) bitmap[p >> 5] |= 1u << (p & 31u);
    }
}

// In a compact pool each 6,144-bit bitmap fits inside one UInt32 face.
// Roots use the otherwise idle local input-ready word. Helpers use the
// otherwise idle parts-ready word. Neither word has remote writers here.
template<bool root>
inline auto bitmap_sync() {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(
        root ? SKV4_SEM_BITMAP_INPUT_READY : SKV4_SEM_BITMAP_PARTS_READY));
}
template<bool root>
inline void bitmap_second(uint32_t base, uint32_t ids, uint32_t count) {
    auto other = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 1024);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < 6 * 32; ++i) other[i] = 0;
    noc_semaphore_wait(bitmap_sync<root>(), 1);
    auto positions = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids);
    fill_bitmap(other, positions + count / 2, count - count / 2, 6 * 1024);
    __sync_synchronize();
    noc_semaphore_set(bitmap_sync<root>(), 2);
}
template<bool root>
inline void bitmap_finish() {
    noc_semaphore_wait(bitmap_sync<root>(), 2);
    noc_semaphore_set(bitmap_sync<root>(), 0);
}
"""


# The six bitmap pages are dead until after the ingest join and score routing.
POSTING_FILTER = r"""
constexpr uint32_t HALF_IDS = (6 * 4096 / sizeof(uint32_t)) / 2;
// Keep only the metadata through the spill-2 ownership test. In particular,
// no prefix read is issued for the larger of two selected cluster IDs.
template<bool reverse>
inline uint32_t select_ids(uint32_t first, uint32_t begin, uint32_t end, uint32_t block, uint32_t rp,
                           uint32_t nc, uint32_t base_token, uint32_t row_count,
                           const volatile tt_l1_ptr uint32_t *fine,
                           const volatile tt_l1_ptr uint32_t *desc,
                           const volatile tt_l1_ptr uint32_t *bitmap,
                           volatile tt_l1_ptr uint32_t *ids, uint32_t &error) {
    uint32_t live = 0;
    if (error) return 0;
    for (uint32_t u = begin; u < end; ++u) {
        const uint32_t i = reverse ? end - 1 - (u - begin) : u;
        const uint32_t cid = fine[16 + first + i];
        const uint32_t n = desc[i * 16 + cid % 16] & 255u;
        const auto tokens = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(rp + i * block);
        for (uint32_t v = 0; v < n; ++v) {
            const uint32_t j = reverse ? n - 1 - v : v;
            const uint32_t token = tokens[2 * j], mate = tokens[2 * j + 1];
            if constexpr (SKV4_CODEGEN_DEBUG) {
                if (token - base_token >= row_count || mate == cid ||
                    (mate != 0xffffffffu && mate >= nc)) {
                    error = 3;
                    return 0;
                }
            }
            if (mate > cid || !(bitmap[mate >> 5] & (1u << (mate & 31)))) {
                if constexpr (reverse) *--ids = token;
                else *ids++ = token;
                ++live;
            }
        }
    }
    return live;
}
"""


# Both RISCs read from the same worker's immutable token list. Only NCRISC
# reserves/publishes CB25. No tile wraps in this retained, single-pass CB.
DUAL_PREFIX = r"""
template<typename Table>
__attribute__((noinline)) uint32_t read_prefix_tile(
        const Table &table, uint32_t first_token, const volatile tt_l1_ptr uint32_t *ids,
        uint32_t active, uint32_t tile, uint32_t packed, uint32_t scratch) {
    constexpr uint32_t ROW = SKV4_DIM / 4;
    constexpr uint32_t PAGE = 4 * ROW;
    static_assert(ROW == 32 || ROW == 48 || ROW == 64);
    const uint32_t begin = tile * 32;
    const uint32_t end = begin + 32 < active ? begin + 32 : active;
    uint32_t first = begin;
    // The RISC reading the first row of a same-block run also copies any
    // continuation into the next page. A unique-ID run has at most four keys.
    if (begin) {
        const uint32_t preceding = (ids[begin-1] - first_token) / 4;
        while (first < end && (ids[first] - first_token) / 4 == preceding) ++first;
    }
    const uint32_t ring = (scratch + 63u) & ~63u;
    uint32_t src[32];
    uint32_t previous = 0xffffffffu, requests = 0, page = ring;
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_DUAL_READ_B", tile);
#endif
    for (uint32_t i = first; i < end; ++i) {
        const uint32_t token = ids[i] - first_token;
        const uint32_t block = token / 4;
        if (block != previous) {
            page = ring + requests++ * PAGE;
            noc_async_read(table.get_noc_addr(block), page, PAGE);
            previous = block;
        }
        src[i-begin] = page + (token % 4) * ROW;
    }
    for (uint32_t pos = end*ROW; pos < (begin+32)*ROW; pos += MEM_ZEROS_SIZE) {
        const uint32_t left = (begin+32)*ROW - pos;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), packed + pos,
                       left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_DUAL_READ_E", (tile << 8) | requests);
#endif
    noc_async_read_one_packet_set_state(get_noc_addr(ring), ROW);
    for (uint32_t i = first; i < end; ++i)
        noc_async_read_one_packet_with_state(src[i-begin], packed + i*ROW);
    for (uint32_t i = end; i < active; ++i) {
        const uint32_t token = ids[i] - first_token;
        if (token / 4 != previous) break;
        noc_async_read_one_packet_with_state(page + (token % 4)*ROW, packed + i*ROW);
    }
    noc_async_read_barrier();
    return requests;
}
"""


LOCAL_MIDDLE = r"""
#if SKV4_LOCAL_MIDDLE
constexpr auto residual_args = TensorAccessorArgs<SKV4_LOCAL_CT>();
constexpr auto saved_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
inline uint64_t peer(uint32_t worker, uint32_t addr);

// BRISC copies the leading prefix rows. On wider heads NCRISC can start
// gathering the counts and IDs immediately after the ID publication.
inline uint32_t early_prefix_split(uint32_t count) {
    return SKV4_DIM == 128 ? (2*count)/3 : count;
}

// All 24 producers publish immutable IDs before the root releases peer reads.
template <bool writer>
struct TileGather {
    static constexpr uint32_t ROW = SKV4_DIM / 4;
    static constexpr uint32_t FACE = 16 * ROW;
    static constexpr uint32_t CAP = get_compile_time_arg_val(SKV4_ARG_S15_CT_N);
    static constexpr uint32_t KEEP = get_compile_time_arg_val(SKV4_ARG_S15_CT_M);
    static constexpr uint32_t FACES = ((KEEP+31)/32)*2;
    const uint32_t ids = get_write_ptr(SKV4_CB_LOCAL_MIDDLE);
    const uint32_t staging = ids + CAP*4 + (writer ? 0 : 512);
    const uint32_t dst = ids + CAP*4 + 1024 + (writer ? 0 : 32*ROW);
    using Gather = PlaneGather<ROW, SKV4_MIDDLE_BLOCK_ROWS, ROW>;
    static_assert(Gather::block_bytes == SKV4_DIM && 16*PREFETCH_TILES == 2*24);
    Gather rows{writer ? dst + 64*ROW : get_write_ptr(SKV4_CB_TILE_LAYOUT_SCRATCH)};
    uint32_t page;
    bool active;
#if SKV4_PROFILE
    uint32_t requests = 0;
#endif

    __attribute__((noinline)) void compact_planes(
            const volatile tt_l1_ptr uint32_t* counts, uint32_t total) {
        const uint32_t worker = get_arg_val<uint32_t>(SKV4_ARG_S15_RT_WORKER);
        const uint32_t slot = get_arg_val<uint32_t>(SKV4_ARG_S15_RT_SLOT);
        const uint32_t ctx = get_arg_val<uint32_t>(SKV4_ARG_S15_RT_CONTEXT);
        const uint32_t lane = 2*worker + (writer ? 0 : 1);
        const uint32_t reader = lane/PREFETCH_TILES, shard = reader/4;
        const uint32_t ordinal = lane%PREFETCH_TILES;
        const uint32_t q = total/4, r = total%4;
        const uint32_t live = q + (shard<r);
        const MiddlePartition part(live, reader%4);
        const uint32_t tile = part.first + ordinal;
        active = ordinal < part.cached;
        page = (slot*4+shard)*FACES + tile*2;
#if SKV4_PROFILE
        DeviceTimestampedData("SKV_S15D_LOCAL_MID_PLAN", page);
#endif
        if (active) {
            uint32_t skip = shard*q + (shard<r ? shard : r) + tile*32;
            uint32_t loaded = 0;
            // At most 32 fragments, even for a chain of tiny/empty producers.
            // Match both L1 addresses mod 16 without reading any padding.
            for (uint32_t w=0; w<24 && loaded<32; ++w) {
                const uint32_t length = counts[w];
                if (skip>=length) { skip-=length; continue; }
                const uint32_t n = length-skip < 32-loaded ? length-skip : 32-loaded;
                const uint32_t off = loaded*16 + (skip*4 & 15u);
                noc_async_read(peer(w,ids+skip*4), staging+off, n*4);
                // Reuse source[] until the IDs are available. issue() replaces
                // the current fragment's descriptor, never a future one.
                rows.source[loaded] = (n<<16) | off;
                loaded += n;
                skip = 0;
            }
            if (loaded != 32) __builtin_trap();
            noc_async_read_barrier();
        }
#if SKV4_PROFILE
        DeviceTimestampedData("SKV_S15D_LOCAL_MID_B", (active?32:0)*128+slot*24+worker);
#endif
        if (!active) return;
        const auto r2 = TensorAccessor(residual_args, get_arg_val<uint32_t>(SKV4_LOCAL_RT_RESIDUAL2), Gather::block_bytes);
        for (uint32_t i=0; i<32;) {
            const uint32_t desc = rows.source[i], n = desc>>16;
            auto tokens = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(staging+(desc&65535u));
            for (uint32_t j=0; j<n; ++j) {
                const uint32_t key = slot*ctx + tokens[j];
#if SKV4_PROFILE
                requests += (key/SKV4_MIDDLE_BLOCK_ROWS != rows.previous);
#endif
                rows.issue(r2, key, i++);
            }
        }
    }

    // The caller fences the two face writes before leaving the program.
    inline void finish() {
        if (active) {
            noc_async_read_barrier();
#if SKV4_PROFILE
            DeviceTimestampedData("SKV_S15D_LOCAL_MID_READ", requests);
#endif
            noc_async_read_one_packet_set_state(get_noc_addr(rows.ring), ROW);
            for (uint32_t i=0; i<32; ++i)
                noc_async_read_one_packet_with_state(rows.source[i], dst+i*ROW);
            noc_async_read_barrier();
            const auto middle = TensorAccessor(saved_args,get_arg_val<uint32_t>(SKV4_LOCAL_RT_SAVED_MIDDLE),FACE);
            noc_async_write(dst, middle.get_noc_addr(page), FACE);
            noc_async_write(dst+FACE, middle.get_noc_addr(page+1), FACE);
        }
#if SKV4_PROFILE
        DeviceTimestampedData("SKV_S15D_LOCAL_MID_E", requests);
#endif
    }
};
#endif
"""


def local_middle(args):
    return (
        f"#define SKV4_LOCAL_MIDDLE {int(bool(args))}\n"
        + f"#define SKV4_MIDDLE_BLOCK_ROWS {MIDDLE_BLOCK_ROWS}\n"
        + args + GATHER + MIDDLE_PARTITION + LOCAL_MIDDLE
    )


def reader(*, profile, ct_offset, rt_offset, ingest_sem, debug=True, prefix_bytes=64, local_args="", live_mask=15):
    """Construct this kernel from explicit semantic layout/schedule arguments."""
    return (
        cpp_defines(CB)
        + semaphore_defines(SEM)
        + f"#define SKV4_CODEGEN_LIVE_MASK {live_mask}\n"
        + f"#define SKV4_PREFIX_BYTES {prefix_bytes}\n"
        + f"#define SKV4_BLOCK_ROWS {PREFIX_BLOCK_ROWS}\n"
        + kernel_layout(4 * prefix_bytes)
        + stage15_defines(
            "reader", ct_offset=ct_offset, rt_offset=rt_offset, debug=debug
        )
        + profile_defines(profile=profile, debug=bool(debug))
        + (
            r"""#if SKV4_PROFILE
#include "tools/profiler/kernel_profiler.hpp"
#endif
#include "api/dataflow/dataflow_api.h"
"""
            + COPY_PREFIX_RUNS
            + local_middle(local_args)
            + BITMAP_FILL
            + POSTING_FILTER
            + DUAL_PREFIX
            + r"""constexpr uint32_t N=get_compile_time_arg_val(SKV4_ARG_S15_CT_N),W=get_compile_time_arg_val(SKV4_ARG_S15_CT_WORKERS);
constexpr uint32_t PAD=get_compile_time_arg_val(SKV4_ARG_S15_CT_PAD),M=get_compile_time_arg_val(SKV4_ARG_S15_CT_M);
constexpr bool DEBUG=get_compile_time_arg_val(SKV4_ARG_S15_CT_DEBUG);
constexpr uint32_t CHUNKS=get_compile_time_arg_val(SKV4_ARG_S15_CT_CHUNKS),G=4,K=2048,SW=W*G;
constexpr uint32_t BITMAP_DOMAIN=get_compile_time_arg_val(SKV4_ARG_S15_CT_BITMAP_DOMAIN);
constexpr uint32_t N15=N*SW,BITMAP_BYTES=((BITMAP_DOMAIN+511)/512)*64;
constexpr uint32_t FAST_BITMAP_BYTES=((6*1024+511)/512)*64;
constexpr uint32_t BM_PARTS=W;
static_assert(W==6 && M>=16*W && M%16==0);
inline uint32_t bitmap_begin(uint32_t part) { return (M/16*part/W)*16; }
constexpr uint32_t WORDS=N/32,STRIDE=((WORDS*4+123)/64)*64;
constexpr uint32_t POS_OFF=G*STRIDE,COUNT_BYTES=((SW*4+63)/64)*64;
constexpr uint32_t ID_STRIDE=N*4+64,ID_OUT_OFF=N*(SKV4_DIM/4),OC_OFF=ID_OUT_OFF+G*ID_STRIDE;
constexpr uint32_t PEERS=SKV4_ARG_S15_RT_END,ADDR=PEERS+SW*2;
constexpr auto qa=TensorAccessorArgs<SKV4_ARG_S15_CT_ACCESSORS>();
constexpr auto oa=TensorAccessorArgs<qa.next_compile_time_args_offset()>();
constexpr auto pa=TensorAccessorArgs<oa.next_compile_time_args_offset()>();
constexpr auto cta=TensorAccessorArgs<pa.next_compile_time_args_offset()>();
#if SKV4_CODEGEN_DEBUG
constexpr auto drs=TensorAccessorArgs<cta.next_compile_time_args_offset()>();
constexpr auto dri=TensorAccessorArgs<drs.next_compile_time_args_offset()>();
constexpr auto dls=TensorAccessorArgs<dri.next_compile_time_args_offset()>();
constexpr auto dli=TensorAccessorArgs<dls.next_compile_time_args_offset()>();
constexpr auto dhs=TensorAccessorArgs<dli.next_compile_time_args_offset()>();
constexpr auto dhi=TensorAccessorArgs<dhs.next_compile_time_args_offset()>();
#endif
inline uint64_t peer(uint32_t worker,uint32_t addr) {
    return get_noc_addr(get_arg_val<uint32_t>(PEERS+2*worker),
                       get_arg_val<uint32_t>(PEERS+2*worker+1),addr);
}
inline void notify(uint32_t sem,uint32_t owner) {
    noc_semaphore_inc(peer(owner,get_semaphore(sem)),1);
    noc_async_atomic_barrier();
}
inline uint32_t stage15_source_position(uint32_t p,uint32_t unique) {
    if(unique>6*1024) return p;
    if(p>=6*1024) return 0xffffffffu;
    const uint32_t shard=p/1024,local=p%1024;
    const uint32_t global_chunks=(unique+31)/32;
    uint32_t compact=0;
    for(uint32_t q=0;q<G;++q) {
        const uint32_t worker=shard*G+q;
        const uint32_t lo=(global_chunks*worker/SW)*32;
        const uint32_t hi0=(global_chunks*(worker+1)/SW)*32;
        const uint32_t hi=hi0<unique?hi0:unique;
        const uint32_t live=hi>lo?hi-lo:0;
        if(local<compact+live) return worker*N+(local-compact);
        compact+=live;
    }
    return 0xffffffffu;
}
inline void release(uint32_t first,uint32_t count) {
    for(uint32_t w=first;w<first+count;++w)
        noc_semaphore_inc(peer(w,get_semaphore(SKV4_SEM_EPOCH_RELEASE)),1);
    noc_async_atomic_barrier();
}
inline void await_epoch(uint32_t epoch) {
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_EPOCH_RELEASE)),epoch);
}
inline void slot_barrier(uint32_t expected,uint32_t epoch) {
    if(get_arg_val<uint32_t>(SKV4_ARG_S15_RT_WORKER)==0) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_EPOCH_JOIN)),expected);
        release(0,SW);
    }
    await_epoch(epoch);
    // The four root bitmap contributions are followed by SW worker
    // counts. Only NCRISC consumes EPOCH_RELEASE, including on empty rows.
    if(expected==SW+G) {
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_SLOT_RESET_B", 0);
#endif
        if(get_arg_val<uint32_t>(SKV4_ARG_S15_RT_WORKER)==0)
            noc_semaphore_set(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_EPOCH_JOIN)),0);
        noc_semaphore_set(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_EPOCH_RELEASE)),0);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_SLOT_RESET_E", 0);
#endif
    }
}
namespace distributed_input {
constexpr uint32_t COMPACT_STRIDE = SKV4_PREFIX_BYTES;
constexpr uint32_t BLOCK_ROWS = SKV4_BLOCK_ROWS;
constexpr uint32_t PREFIX_PAGE = BLOCK_ROWS * COMPACT_STRIDE;
static_assert(PREFIX_PAGE % 64 == 0);
constexpr uint32_t CAP = get_compile_time_arg_val(SKV4_ARG_INGEST_CT_CAPACITY), FW = get_compile_time_arg_val(SKV4_ARG_INGEST_CT_FINE_WIDTH);
constexpr uint32_t SLOT = get_compile_time_arg_val(SKV4_ARG_INGEST_CT_SLOT), MINIMUM = get_compile_time_arg_val(SKV4_ARG_INGEST_CT_MINIMUM);
constexpr uint32_t PAGE = get_compile_time_arg_val(SKV4_ARG_INGEST_CT_PAGE_BYTES);
constexpr uint32_t NW = get_compile_time_arg_val(SKV4_ARG_INGEST_CT_WORKERS);
constexpr uint32_t LOCAL = get_compile_time_arg_val(SKV4_ARG_INGEST_CT_LOCAL), BATCH = 32;
constexpr bool DIAGNOSTICS = SKV4_CODEGEN_DEBUG;
constexpr uint32_t WORKER_CAP = CAP / NW;
static_assert(CAP % NW == 0 && WORKER_CAP % 32 == 0);
constexpr uint32_t COUNT_BYTES = NW * 32;
constexpr uint32_t OWNER_KEYS = ((CAP / 64 + NW - 1) / NW) * 64;
constexpr uint32_t ITMP = ((OWNER_KEYS * 4 + 16 + 63) / 64) * 64;
constexpr uint32_t JOIN = """
            + str(ingest_sem)
            + r""", RELEASE = """
            + str(ingest_sem)
            + r""" + 1;
constexpr auto fa = TensorAccessorArgs<SKV4_ARG_INGEST_CT_ACCESSORS>();
constexpr auto da = TensorAccessorArgs<fa.next_compile_time_args_offset()>();
constexpr auto ba = TensorAccessorArgs<da.next_compile_time_args_offset()>();
constexpr auto sa = TensorAccessorArgs<ba.next_compile_time_args_offset()>();
constexpr auto ta = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
#if SKV4_CODEGEN_DEBUG
constexpr auto ia = TensorAccessorArgs<ta.next_compile_time_args_offset()>();
constexpr auto pa = TensorAccessorArgs<ia.next_compile_time_args_offset()>();
#endif
inline uint64_t ip_peer(uint32_t w, uint32_t addr) {
    return peer(w, addr);
}
inline void arrive() {
    noc_semaphore_inc(ip_peer(0, get_semaphore(JOIN)), 1);
    noc_async_atomic_barrier();
}
inline void root_wait(uint32_t epoch) {
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(JOIN)),
                           epoch * NW);
}
inline void publish() {
    for (uint32_t w = 0; w < NW; ++w)
        noc_semaphore_inc(ip_peer(w, get_semaphore(RELEASE)), 1);
    noc_async_atomic_barrier();
}
inline void await_phase(uint32_t epoch) {
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(RELEASE)),
                           epoch);
}
inline void publish_peer_query(uint32_t worker) {
    if (worker == 0) return;
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_QUERY_JOIN_B", 0);
#endif
    auto valid = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(
        get_semaphore(SKV4_SEM_QUERY_DATA_READY));
    noc_semaphore_wait(valid, 1);
    noc_semaphore_set(valid, 0);
    cb_push_back(SKV4_CB_QUERY, SKV4_TILES);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_QUERY_JOIN_E", 0);
#endif
}
template<typename Table>
__attribute__((noinline)) uint32_t gather_prefixes(
        const Table &table, uint32_t first_token, const volatile tt_l1_ptr uint32_t *ids,
        uint32_t active, uint32_t chunks) {
    constexpr uint32_t ROW = SKV4_PREFIX_BYTES;
    constexpr uint32_t TILE_ROWS = 32;
    static_assert(ROW == 32 || ROW == 48 || ROW == 64);
    const uint32_t scratch = (get_write_ptr(SKV4_CB_TILE_LAYOUT_SCRATCH) + 63) & ~63u;
    // Keep the last block across 32-key boundaries, but never across workers
    // or queries. If row zero reuses it, at most 31 new slots are needed.
    uint32_t previous = 0xffffffffu;
    uint32_t slot = TILE_ROWS - 1;
    uint32_t requests = 0;
    for (uint32_t c = 0; c < chunks; ++c) {
        const uint32_t begin = c * TILE_ROWS;
        const uint32_t n = active - begin < TILE_ROWS ? active - begin : TILE_ROWS;
        const uint32_t out = get_write_ptr(SKV4_CB_PACKED_PREFIX);
        uint32_t row_addr[TILE_ROWS];
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t token = ids[begin + i] - first_token;
            const uint32_t block = token / BLOCK_ROWS;
            if (block != previous) {
                slot = (slot + 1) & (TILE_ROWS - 1);
                noc_async_read(table.get_noc_addr(block), scratch + slot * PREFIX_PAGE, PREFIX_PAGE);
                previous = block;
                if constexpr (DIAGNOSTICS) ++requests;
            }
            row_addr[i] = scratch + slot * PREFIX_PAGE + (token % BLOCK_ROWS) * ROW;
        }
        for (uint32_t offset = n * ROW; offset < TILE_ROWS * ROW; offset += MEM_ZEROS_SIZE) {
            const uint32_t left = TILE_ROWS * ROW - offset;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), out + offset,
                           left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        // Same-core L1 to L1. Only the requested rows enter the scorer CB.
        noc_async_read_one_packet_set_state(get_noc_addr(scratch), ROW);
        for (uint32_t i = 0; i < n; ++i)
            noc_async_read_one_packet_with_state(row_addr[i], out + i * ROW);
        noc_async_read_barrier();
        cb_push_back(SKV4_CB_PACKED_PREFIX, 1);
    }
    return requests;
}

// The high-CID tail in norm-sorted lists tends to be longer. Use a
// fixed linear cost ramp in Fine order to keep the read count unchanged.
// This concave prefix curve starts/ends at 0/n. Capping by w * LOCAL
// bounds every adjacent difference, including the crossover interval.
inline uint32_t posting_cut(uint32_t w, uint32_t n) {
    constexpr uint32_t slope = 8;
    const uint32_t cut = n * w * (slope * NW + NW - w) / (slope * NW * NW);
    return cut < w * LOCAL ? cut : w * LOCAL;
}
__attribute__((noinline)) void run() {
    uint64_t start = 0;
    if constexpr (DIAGNOSTICS)
        start = c_tensix_core::read_wall_clock();
    const uint32_t NC = get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_NC);
    const uint32_t CTX = get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_CONTEXT);
    const uint32_t PAGES = get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_PAGES);
    const uint32_t BLOCK = get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_BLOCK_BYTES);
    const uint32_t IDCAP = get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_POSTING_CAPACITY);
    const uint32_t IDBYTES = ((IDCAP * 4 + 63) / 64) * 64;
    const uint32_t MW = ((NC + 31) / 32 + NW * 16 - 1) / (NW * 16) * 16;
    const auto fine = TensorAccessor(fa, get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_FINE), 64);
    const auto descriptors = TensorAccessor(da, get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_DESCRIPTORS), 64);
    const auto blocks = TensorAccessor(ba, get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_BLOCKS), PAGE);
#if SKV4_CODEGEN_DEBUG
    const auto ids_out = TensorAccessor(ia, get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_IDS_OUT), 64);
    const auto prefix = TensorAccessor(pa, get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_PREFIX), 4096);
#endif
    const auto status = TensorAccessor(sa, get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_STATUS), 64);
    const auto token_rows = TensorAccessor(ta, get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_TOKEN_ROWS), PREFIX_PAGE);
    const uint32_t first_token = get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_FIRST_TOKEN);
    const uint32_t row_count = get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_ROW_COUNT);
    const uint32_t worker = get_arg_val<uint32_t>(SKV4_ARG_S15_RT_WORKER), base = get_write_ptr(SKV4_CB_INGEST_SCRATCH);
    const uint32_t dp = base + FW * 4, rp = dp + LOCAL * 64;
    const uint32_t ip = rp + LOCAL * BLOCK;
    const uint32_t bp = ip + IDBYTES, cp = bp + MW * NW * 4, gp = cp + COUNT_BYTES;
    const uint32_t tp = gp;
    const uint32_t sp = tp + ITMP;
    auto f = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(base);
    auto d = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(dp);
    auto bitmap = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(bp);
    auto counts = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(cp);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_DI_SETUP_B", 0);
#endif
    noc_async_read(fine.get_noc_addr(0), base, 64);
    noc_async_read_barrier();
    const uint32_t n = f[0];
    uint32_t error = f[1] ? 1 : 0;
    if (n > FW - 16)
        error = 2;
    if (!error)
        for (uint32_t t = 1; t < (16 + n + 15) / 16; ++t)
            noc_async_read(fine.get_noc_addr(t), base + t * 64, 64);
    noc_async_read_barrier();
    const uint32_t first = error ? 0 : posting_cut(worker, n);
    const uint32_t last = error ? 0 : posting_cut(worker + 1, n);
    if (!error)
        for (uint32_t i = first; i < last; ++i) {
            if (f[16 + i] >= NC)
                error = 3;
            if constexpr (DIAGNOSTICS)
                if (i && f[16 + i] <= f[15 + i])
                    error = 3;
        }
    const uint32_t count = error ? 0 : last - first;
    // BRISC builds the membership table while NCRISC reads descriptors
    // and postings. Both see the same immutable ordered Fine list.
    cb_reserve_back(SKV4_CB_QUERY_CONTROL, 1);
    auto membership = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        get_write_ptr(SKV4_CB_QUERY_CONTROL));
    membership[0] = base;
    membership[1] = bp;
    membership[2] = MW;
    membership[3] = error ? 0 : n;
    __sync_synchronize();
    cb_push_back(SKV4_CB_QUERY_CONTROL, 1);
    // Posting addresses depend on the Fine IDs only. Keep the first
    // batch of descriptor reads in flight through the bitmap fanout.
    const uint32_t prefetch = count < BATCH ? count : BATCH;
    for (uint32_t i = 0; i < prefetch; ++i)
        noc_async_read(descriptors.get_noc_addr(f[16 + first + i] / 16), dp + i * 64, 64);
#if SKV4_PROFILE
    // Keep SETUP_E off line 379 in v0.77 generated code (SDPA S_CORR_FUSED hash).
    DeviceTimestampedData("SKV_DI_SETUP_E", 0);
    DeviceTimestampedData("SKV_DI_FETCH_B", 0);
    DeviceTimestampedData("SKV_DI_DESCRIPTORS_B", 0);
#endif
    noc_async_read_barrier();
    for (uint32_t off = prefetch; off < count; off += BATCH) {
        const uint32_t end = off + BATCH < count ? off + BATCH : count;
        for (uint32_t i = off; i < end; ++i)
            noc_async_read(descriptors.get_noc_addr(f[16 + first + i] / 16), dp + i * 64, 64);
        noc_async_read_barrier();
    }
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_DI_DESCRIPTORS_E", 0);
    DeviceTimestampedData("SKV_DI_GDDR_BLOCKS_B", 0);
#endif
    uint32_t read_bytes = 0, requests = 0, postings = 0;
    for (uint32_t off = 0; off < count; off += BATCH) {
        const uint32_t end = off + BATCH < count ? off + BATCH : count;
        for (uint32_t i = off; i < end; ++i) {
            const uint32_t word = d[i * 16 + f[16 + first + i] % 16];
            const uint32_t nk = word & 255u;
            if (!nk)
                continue;
            const uint32_t address = (word >> 8) * 64;
            const uint32_t pg = address / PAGE, at = address % PAGE;
            const uint32_t size = ((nk + 7) / 8) * 64;
            if constexpr (DIAGNOSTICS)
                if (pg >= PAGES || at % 64 || at > PAGE || size > PAGE - at || size > BLOCK ||
                    nk > 64 || nk > CTX) {
                    error = 6;
                    continue;
                }
            noc_async_read(blocks.get_noc_addr(pg) + at, rp + i * BLOCK, size);
            if constexpr (DIAGNOSTICS) {
                read_bytes += size;
                ++requests;
                postings += nk;
            }
        }
        noc_async_read_barrier();
    }
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_DI_GDDR_BLOCKS_E", 0);
    DeviceTimestampedData("SKV_DI_FETCH_E", 0);
    DeviceTimestampedData("SKV_DI_COMPACT_B", 0);
#endif
    await_phase(1);
    // Start at the middle of CB22. The two halves grow away from each
    // other. Reverse both loops for the first half to keep Fine order.
    // A different index with a larger posting bound uses the original buffer.
    const bool split = IDCAP <= HALF_IDS;
    const uint32_t cut = split ? count / 2 : 0;
    const uint32_t pool = split ? get_write_ptr(SKV4_CB_BITMAP_EXCHANGE) : ip;
    const uint32_t pivot = pool + (split ? HALF_IDS * 4 : 0);
    cb_reserve_back(SKV4_CB_QUERY_CONTROL, 1);
    auto job = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_QUERY_CONTROL));
    job[0] = first; job[1] = error ? 0 : cut; job[2] = BLOCK; job[3] = rp;
    job[4] = NC; job[5] = first_token; job[6] = row_count;
    job[7] = base; job[8] = dp; job[9] = bp; job[10] = pivot;
    // The Fine header's unused status words are private until the peer join.
    f[4] = 0;
    __sync_synchronize();
    cb_push_back(SKV4_CB_QUERY_CONTROL, 1);
    auto right = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pivot);
    const uint32_t tail = select_ids<false>(first, cut, count, BLOCK, rp, NC, first_token,
                                            row_count, f, d, bitmap, right, error);
    noc_semaphore_wait(f + 4, 1);
    const uint32_t head = f[5];
    error |= f[6];
    const uint32_t live = head + tail;
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_DI_SPLIT_IDS", (head<<16) | tail);
#endif
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_DI_COMPACT_E", 0);
    DeviceTimestampedData("SKV_DI_COUNTS_B", 0);
#endif
    for (uint32_t i = 0; i < (DIAGNOSTICS ? 8u : 4u); ++i)
        counts[worker * 8 + i] = 0;
    counts[worker * 8] = live;
    counts[worker * 8 + 1] = error;
    counts[worker * 8 + 3] = head;
    if constexpr (DIAGNOSTICS) {
        counts[worker * 8 + 4] = postings;
        counts[worker * 8 + 5] = read_bytes;
        counts[worker * 8 + 6] = requests;
    }
    __sync_synchronize();
    if (worker)
        noc_async_write(cp + worker * 32, ip_peer(0, cp + worker * 32), 32);
    noc_async_write_barrier();
    arrive();
    if (!worker) {
        root_wait(2);
        uint32_t sum = 0, err = 0;
        for (uint32_t w = 0; w < NW; ++w) {
            sum += counts[w * 8];
            counts[w * 8 + 2] = sum;
            err |= counts[w * 8 + 1];
        }
        if (!err) {
            if (sum > CAP)
                err = 4;
            else if (sum < MINIMUM)
                err = 5;
        }
        // The final inclusive end is the global count. Share one status
        // word and keep all 24 local head offsets in their original lanes.
        counts[1] = err;
        __sync_synchronize();
        for (uint32_t w = 1; w < NW; ++w)
            noc_async_write(cp, ip_peer(w, cp), COUNT_BYTES);
        noc_async_write_barrier();
        publish();
    }
    await_phase(2);
    error = counts[1];
    const uint32_t unique = counts[(NW - 1) * 8 + 2];
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_DI_COUNTS_E", 0);
    DeviceTimestampedData("SKV_DI_GATHER_B", 0);
#endif
    const uint32_t live_chunks = error ? 0 : (unique + 31) / 32;
    const uint32_t ch0 = live_chunks * worker / NW,
                   ch1 = live_chunks * (worker + 1) / NW;
    const uint32_t lo = ch0 * 32,
                   hi_out = ch1 * 32 < unique ? ch1 * 32 : unique;
    const uint32_t active = error ? 0 : hi_out - lo;
    cb_reserve_back(SKV4_CB_TOKEN_IDS, 1);
    const uint32_t own_idp = get_write_ptr(SKV4_CB_TOKEN_IDS);
    auto own_ids = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(own_idp);
    // Only diagnostic dumps inspect slots beyond active. Every live ID is
    // overwritten below before enumeration can consume the gather.
    if constexpr (DIAGNOSTICS)
        for (uint32_t k = active; k < WORKER_CAP; ++k)
            own_ids[k] = 0xffffffffu;
    const uint32_t publish_chunks = active ? (active + 31) / 32 : 1;
    // Reserve the full live span before either RISC writes, including the
    // few rows that can cross from one RISC's page into the next.
    cb_reserve_back(SKV4_CB_PACKED_PREFIX, publish_chunks);
    const uint32_t direct_base = get_write_ptr(SKV4_CB_PACKED_PREFIX);
    // Each page is written once. The CB retains all rows for union delivery.
    static_assert(WORKER_CAP == N);
    f[2] = direct_base;

"""
            + ID_REQUESTS
            + r"""    publish_peer_query(worker);
    cb_reserve_back(SKV4_CB_COMPUTE_CONTROL, 1);
    cb_reserve_back(SKV4_CB_WRITER_CONTROL, 1);
    auto live_compute = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(
        get_write_ptr(SKV4_CB_COMPUTE_CONTROL));
    auto live_writer = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(
        get_write_ptr(SKV4_CB_WRITER_CONTROL));
    live_compute[0] = active;
    live_compute[1] = publish_chunks;
    live_compute[2] = unique;
    live_writer[0] = active;
    live_writer[1] = publish_chunks;
    live_writer[2] = unique;
    live_writer[3] = own_idp;
    live_writer[4] = direct_base;
    live_writer[5] = get_arg_val<uint32_t>(SKV4_ARG_INGEST_RT_TOKEN_ROWS);
    live_writer[6] = first_token;
    live_writer[7] = 0;  // last complete odd tile, reset before every CB6 push
    live_writer[8] = 0;  // BRISC request count in diagnostics
    __sync_synchronize();
    cb_push_back(SKV4_CB_COMPUTE_CONTROL, 1);
"""
            + ID_COMPACTION
            + r"""    __sync_synchronize();
    cb_push_back(SKV4_CB_TOKEN_IDS, 1);
    // CB6 is also the release for the immutable ID buffer and the reset.
    cb_push_back(SKV4_CB_WRITER_CONTROL, 1);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_DI_GATHER_E", 0);
    DeviceTimestampedData("SKV_DI_NATIVE_B", 0);
#endif
    static_assert(BLOCK_ROWS == 4 && SKV4_PREFIX_BYTES == SKV4_DIM / 4);
    uint32_t prefix_reads = 0;
    if (publish_chunks == 1) {
        prefix_reads = gather_prefixes(token_rows, first_token, own_ids, active, publish_chunks);
    } else {
        const uint32_t scratch = get_write_ptr(SKV4_CB_TILE_LAYOUT_SCRATCH);
        for (uint32_t c = 0; c < publish_chunks; c += 2) {
            prefix_reads += read_prefix_tile(token_rows, first_token, own_ids, active, c, direct_base, scratch);
            cb_push_back(SKV4_CB_PACKED_PREFIX, 1);
            if (c+1 < publish_chunks) {
                noc_semaphore_wait_min(live_writer + 7, c+1);
                cb_push_back(SKV4_CB_PACKED_PREFIX, 1);
            }
        }
        if constexpr (DIAGNOSTICS) prefix_reads += live_writer[8];
    }
    if constexpr (DIAGNOSTICS) {
        counts[worker * 8 + 7] = prefix_reads;
        __sync_synchronize();
        const uint32_t at = cp + (worker * 8 + 7) * 4;
        if (worker) noc_async_write(at, ip_peer(0, at), 4);
    }
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_DI_NATIVE_E", 0);
    DeviceTimestampedData("SKV_DI_OUTPUT_B", 0);
#endif
#if SKV4_CODEGEN_DEBUG
    {
        // Debug-only mirror for the untimed replay verifier.  Production
        // keeps the direct CB25/CB7 handoff and compiles these T1 writes out.
        const uint32_t scorer_first = SLOT * CAP + worker * WORKER_CAP;
        // Mirror into the diagnostic's independent 64B slots only.
        constexpr uint32_t step = COMPACT_STRIDE == 64 ? 32 : 1;
        for (uint32_t j = 0; j < active; j += step) {
            const uint32_t logical = (scorer_first + j) * 64;
            noc_async_write(direct_base + j * COMPACT_STRIDE,
                            prefix.get_noc_addr(logical / 4096) + logical % 4096,
                            step * COMPACT_STRIDE);
        }
        for (uint32_t copied = 0; copied < active * 4;) {
            const uint32_t logical = scorer_first * 4 + copied;
            const uint32_t bytes = active * 4 - copied < 64 - logical % 64
                ? active * 4 - copied : 64 - logical % 64;
            noc_async_write(
                own_idp + copied,
                ids_out.get_noc_addr(logical / 64) + logical % 64,
                bytes);
            copied += bytes;
        }
    }
#endif
    noc_async_write_barrier();
    arrive();
    if (!worker) {
        root_wait(3);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_INGEST_JOIN_RESET_B", 0);
#endif
        // JOIN is a three-phase per-dispatch epoch.  Its L1 semaphore is
        // persistent across generic_op calls, so clear it only after every
        // worker has reached the final phase.
        noc_semaphore_set(
            reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(JOIN)), 0);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_INGEST_JOIN_RESET_E", 0);
#endif
        noc_async_read(status.get_noc_addr(SLOT), sp, 64);
        noc_async_read_barrier();
        auto s = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sp);
        const uint32_t previous_error = s[1];
        for (uint32_t i = 0; i < (DIAGNOSTICS ? 16u : 2u); ++i)
            s[i] = 0;
        s[0] = unique;
        s[1] = previous_error | error;
        if constexpr (DIAGNOSTICS) {
            s[3] = n;
            for (uint32_t w = 0; w < NW; ++w) {
                s[2] += counts[w * 8 + 4];
                s[5] += counts[w * 8 + 5];
                s[6] += counts[w * 8 + 6];
                s[11] += counts[w * 8 + 7];
            }
            s[4] = s[11] * PREFIX_PAGE;
            const uint64_t end = c_tensix_core::read_wall_clock();
            s[7] = uint32_t(start);
            s[8] = uint32_t(start >> 32);
            s[9] = uint32_t(end);
            s[10] = uint32_t(end >> 32);
        }
        noc_async_write(sp, status.get_noc_addr(SLOT), 64);
        noc_async_write_barrier();
        publish();
    }
    await_phase(3);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_INGEST_RELEASE_RESET_B", 0);
#endif
    // The final publish proves that this worker observed all three releases.
    // Reset its local per-dispatch epoch before returning from the kernel.
    noc_semaphore_set(
        reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(RELEASE)), 0);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_INGEST_RELEASE_RESET_E", 0);
#endif
    // Same NCRISC immediately enters the scorer reader.  Reuse the no-longer
    // needed Fine header as a private scalar handoff; no NoC or host work.
    f[0] = active;
    f[1] = error;
    // f[2] remains the direct-CB prefix base published above.  CP4 also
    // needs the exact global unique count to select pair versus fallback, so
    // keep it in a distinct word instead of corrupting the retained prefix
    // pointer before the source-owned union delivery.
    f[3] = unique;
    __sync_synchronize();
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_DI_OUTPUT_E", 0);
#endif
}
}
void kernel_main() {
    // Query has no candidate dependency. Reserve every destination and
    // publish the representative before ingestion so its writer can multicast
    // while NCRISC fetches and compacts cluster records.
    const uint32_t query_worker=get_arg_val<uint32_t>(SKV4_ARG_S15_RT_WORKER);
    const uint32_t query_slot=get_arg_val<uint32_t>(SKV4_ARG_S15_RT_SLOT);
    const auto query_early=TensorAccessor(
        qa,get_arg_val<uint32_t>(ADDR),2048);
    cb_reserve_back(SKV4_CB_QUERY,SKV4_TILES);
    const uint32_t query_ptr=get_write_ptr(SKV4_CB_QUERY);
    if(query_worker) notify(SKV4_SEM_QUERY_DESTINATIONS_READY,0);
    if(query_worker==0) {
        for(uint32_t t=0;t<SKV4_TILES;++t) {
            const uint64_t src=query_early.get_noc_addr(query_slot*8+t);
            const uint32_t dst=query_ptr+t*256;
            noc_async_read(src,dst,128);
            noc_async_read(src+512,dst+128,128);
        }
        noc_async_read_barrier();
        cb_push_back(SKV4_CB_QUERY,SKV4_TILES);
    }
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_DI_TOTAL_B", 0);
#endif
    distributed_input::run();
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_DI_TOTAL_E", 0);
#endif
    const uint32_t LIVE_KEYS=
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_INGEST_SCRATCH))[0];
    const uint32_t UNIQUE=
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_INGEST_SCRATCH))[3];
    const uint32_t LIVE_CHUNKS=LIVE_KEYS?(LIVE_KEYS+31)/32:1;
    const uint32_t worker=get_arg_val<uint32_t>(SKV4_ARG_S15_RT_WORKER),slot=get_arg_val<uint32_t>(SKV4_ARG_S15_RT_SLOT);
    const uint32_t ctx=get_arg_val<uint32_t>(SKV4_ARG_S15_RT_CONTEXT);
    const auto ids_out=TensorAccessor(oa,get_arg_val<uint32_t>(ADDR+SKV4_ARG_S15_IO_IDS),G*M*4);
    constexpr uint32_t PAGES=(M+1023)/1024;
    const auto prefix_out=TensorAccessor(pa,get_arg_val<uint32_t>(ADDR+SKV4_ARG_S15_IO_PREFIX),1024*(SKV4_DIM/4));
    const auto counts_out=TensorAccessor(cta,get_arg_val<uint32_t>(ADDR+SKV4_ARG_S15_IO_COUNTS),G*4);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_QUERY_IDS_B", 0);
#endif
    const uint32_t cp3_chunks=(UNIQUE+31)/32;
    // The reader already computes every aligned quarter while reserving
    // the score input. Publish those offsets before waiting on the writers.
    cb_reserve_back(SKV4_CB_QUERY_READY,1);
    auto control = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        get_write_ptr(SKV4_CB_QUERY_READY));
    uint32_t cp3_live=0;
    #pragma GCC unroll 4
    for(uint32_t cp3_q=0;cp3_q<G;++cp3_q) {
        const uint32_t cp3_w=(worker/G)*G+cp3_q;
        const uint32_t cp3_lo=(cp3_chunks*cp3_w/(W*G))*32;
        const uint32_t cp3_hi0=(cp3_chunks*(cp3_w+1)/(W*G))*32;
        const uint32_t cp3_hi=cp3_hi0<UNIQUE?cp3_hi0:UNIQUE;
        const uint32_t take = cp3_hi>cp3_lo ? cp3_hi-cp3_lo : 0;
        control[1+cp3_q] = take;
        control[5+cp3_q] = cp3_live;
        cp3_live += take;
    }
    control[0] = cp3_live;
    control[9] = cp3_live;
    control[10] = UNIQUE;
    __sync_synchronize();
    cb_push_back(SKV4_CB_QUERY_READY,1);
    const bool cp3_pair=UNIQUE<=6*1024;
    const uint32_t cp3_pages=cp3_pair?1:((cp3_live+2047)/2048)*2;
    // Receive directly in the local TopK input, before any peer writes it.
    if(cp3_pages) {
        cb_reserve_back(SKV4_CB_LOCAL_SCORE_TILES,cp3_pages);
        if (!cp3_live)
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(SKV4_CB_LOCAL_SCORE_TILES))[0]=0xff80u;
    }
    const uint32_t qp=get_write_ptr(SKV4_CB_QUERY),
        kp=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_INGEST_SCRATCH))[2],
        ip=get_read_ptr(SKV4_CB_TOKEN_IDS);
    const uint32_t clusterp=get_write_ptr(SKV4_CB_QUERY_CONTROL),recv=get_write_ptr(SKV4_CB_LOCAL_SCORE_TILES);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_QUERY_IDS_E", 0);
    DeviceTimestampedData("SKV_S15D_GDDR_B", 0);
    DeviceTimestampedData("SKV_S15D_GDDR_E", 0);
#endif
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_SCORE_READY_B", 0);
#endif
    // Each shard first sorts its own four contributions.
    constexpr uint32_t team = G;
    {
        auto score_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            get_semaphore(SKV4_SEM_SHARD_SCORES_READY));
        noc_semaphore_wait(score_ready, team);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_SCORE_RESET_B", 0);
#endif
        noc_semaphore_set(score_ready, 0);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_SCORE_RESET_E", 0);
#endif
    }
    if(cp3_pages) cb_push_back(SKV4_CB_LOCAL_SCORE_TILES,cp3_pages);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_SCORE_READY_E", 0);
#endif
    if (cp3_pair && !(worker/G & 1u)) {
        cb_reserve_back(SKV4_CB_COMPACT_TOPK_INPUT, 1);
        auto incoming = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            get_semaphore(SKV4_SEM_PARTNER_READY));
        noc_semaphore_wait(incoming, 1);
        noc_semaphore_set(incoming, 0);
        cb_push_back(SKV4_CB_COMPACT_TOPK_INPUT, 1);
    }
    if(worker<G) {
        auto frontiers=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_FRONTIERS_READY));
        noc_semaphore_wait(frontiers,UNIQUE<=6*1024?3:W);
        noc_semaphore_set(frontiers,0);
        // Each head has six stable CB10/11 frontiers; unrelated heads need
        // not be ready. Retain all frontiers until the bitmap epoch below.
    }
    const uint32_t tree_shard=worker/G;
    const bool tree_compact_pair=UNIQUE<=6*1024;
    if(tree_compact_pair && tree_shard==0) {
        cb_reserve_back(SKV4_CB_PEER_INDICES,4);
        auto ready=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            get_semaphore(SKV4_SEM_TREE_FRONTIERS_READY));
        // Only the two completed peer pairs signal the root here.
        noc_semaphore_wait_min(ready,2);
        noc_semaphore_set(ready,0);
        cb_push_back(SKV4_CB_PEER_INDICES,4);
    } else if(!tree_compact_pair && (tree_shard&1u)==0) {
        const uint32_t receives=tree_shard==0?3:1;
        cb_reserve_back(SKV4_CB_PEER_VALUES,receives*2);
        cb_reserve_back(SKV4_CB_PEER_INDICES,receives*2);
        auto ready=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            get_semaphore(SKV4_SEM_TREE_FRONTIERS_READY));
        noc_semaphore_wait_min(ready,receives);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_TREE_RESET_B", 0);
#endif
        noc_semaphore_set(ready,0);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_TREE_RESET_E", 0);
#endif
        cb_push_back(SKV4_CB_PEER_VALUES,receives*2);
        cb_push_back(SKV4_CB_PEER_INDICES,receives*2);
    }
    if (worker < G && UNIQUE <= 6 * 1024) {
        bitmap_second<true>(get_write_ptr(SKV4_CB_BITMAP_EXCHANGE),
            get_read_ptr(SKV4_CB_MERGED_INDICES), bitmap_begin(1));
    }
    if(worker>=G && worker<G*BM_PARTS) {
        // Private helper bitmap has no dependency on the incoming IDs.
        const uint32_t active_bitmap_bytes=
            UNIQUE<=6*1024?FAST_BITMAP_BYTES:BITMAP_BYTES;
        {
            auto zero=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_UNION_BITMAP));
            for(uint32_t i=0;i<active_bitmap_bytes/4;++i) zero[i]=0;
        }
        // One bulk ID packet, one private bitmap, one bulk result packet.
        // Original source ownership below is unchanged by this temporary job.
        auto ready=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_BITMAP_INPUT_READY));
        noc_semaphore_wait(ready,1); noc_semaphore_set(ready,0);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_BM_HELP_FILL_B", 0);
#endif
        const uint32_t part=worker/G,head=worker%G,bp=get_write_ptr(SKV4_CB_UNION_BITMAP);
        auto bm=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bp);
        auto ids=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_BITMAP_EXCHANGE));
        const uint32_t count = bitmap_begin(part+1) - bitmap_begin(part);
        if (UNIQUE <= 6 * 1024) {
            __sync_synchronize();
            noc_semaphore_set(bitmap_sync<false>(), 1);
            fill_bitmap(bm, ids, count / 2, 6 * 1024);
            bitmap_finish<false>();
        } else {
            fill_bitmap(bm, ids, count, BITMAP_DOMAIN);
        }
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_BM_HELP_FILL_E", 0);
    DeviceTimestampedData("SKV_S15D_BM_HELP_SEND_B", 0);
#endif
        __sync_synchronize();
        noc_async_write(bp,peer(head,get_write_ptr(SKV4_CB_BITMAP_EXCHANGE)+part*4096),
                        active_bitmap_bytes + (UNIQUE <= 6 * 1024 ? 1024 : 0));
        noc_async_write_barrier(); notify(SKV4_SEM_BITMAP_PARTS_READY,head);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_BM_HELP_SEND_E", 0);
#endif
    }
    slot_barrier(G,1);  // all four head-owner bitmaps are ready
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_BITMAP_READ_B", 0);
#endif
    const uint32_t ub=get_write_ptr(SKV4_CB_UNION_LAYOUT),bitmap=get_write_ptr(SKV4_CB_UNION_BITMAP);
    const bool compact_bitmap=UNIQUE<=6*1024;
    uint32_t offset,live_words;
    if(compact_bitmap) {
        const uint32_t source_shard=worker/G;
        const uint32_t global_chunks=(UNIQUE+31)/32;
        const uint32_t source_lo=(global_chunks*worker/SW)*32;
        const uint32_t shard_lo=(global_chunks*(source_shard*G)/SW)*32;
        const uint32_t encoded_start=source_shard*1024+(source_lo-shard_lo);
        offset=(encoded_start/32)*4;
        live_words=(LIVE_KEYS+31)/32;
    } else {
        offset=worker*WORDS*4;
        live_words=WORDS;
    }
    const uint32_t aligned=offset&~63u,bskip=offset-aligned;
    const uint32_t take=((bskip+live_words*4+63)/64)*64;
    for(uint32_t h=0;h<G;++h)
        if(h!=worker && take)
            noc_async_read(peer(h,bitmap+aligned),ub+h*STRIDE,take);
    noc_async_read_barrier();
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_BITMAP_READ_E", 0);
    DeviceTimestampedData("SKV_S15D_UNION_ENUM_B", 0);
#endif
    auto selected=reinterpret_cast<tt_l1_ptr uint32_t*>(ub+POS_OFF);
    auto compact_sync=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        get_semaphore(SKV4_SEM_COMPACTION_READY));
#if SKV4_LOCAL_MIDDLE
    static_assert(SW==24 && (SW+1)*4<=COUNT_BYTES);
    auto packed_ids=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_LOCAL_MIDDLE));
#endif
    uint32_t count=0;
    for(uint32_t j=0;j<live_words;++j) {
        uint32_t word=0;
        for(uint32_t h=0;h<G;++h) {
#if SKV4_CODEGEN_LIVE_MASK != 15
            if (!(SKV4_CODEGEN_LIVE_MASK & (1u<<h))) continue;
#endif
            const uint32_t at=(h==worker?bitmap+offset:ub+h*STRIDE+bskip)+j*4;
            word |= *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
        }
        if (LIVE_KEYS <= j*32) break;
        if (LIVE_KEYS-j*32 < 32) word &= (1u << (LIVE_KEYS-j*32)) - 1;
        while (word) {
            const uint32_t pos = j*32 + __builtin_ctz(word);
            selected[count++] = pos;
            word &= word - 1;
        }
#if SKV4_LOCAL_MIDDLE
        // Up to N positions, cumulative. A slow BRISC can skip any updates.
        if(j+1<live_words) {
            __sync_synchronize();
            noc_semaphore_set(compact_sync,count);
        }
#endif
    }
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_UNION_ENUM_E", count*128+slot*SW+worker);
    DeviceTimestampedData("SKV_S15D_COUNT_PUBLISH_B", 0);
#endif
    const uint32_t countp=get_write_ptr(SKV4_CB_UNION_CONTROL);
    auto counts=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(countp);
    counts[worker]=count;
    __sync_synchronize();
#if SKV4_LOCAL_MIDDLE
    noc_semaphore_set(compact_sync,N+1);
#else
    noc_semaphore_set(compact_sync,1);
#endif
    if(worker) noc_async_write(countp+worker*4,peer(0,countp+worker*4),4);
    noc_async_write_barrier();
#if SKV4_LOCAL_MIDDLE
    // BRISC joins once both the count at root and the local IDs are ready.
    noc_semaphore_set(compact_sync,N+2);
#else
    notify(SKV4_SEM_EPOCH_JOIN,0);
#endif
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_COUNT_PUBLISH_E", 0);
#endif
    // Root publishes the complete count array before doing its own compact.
    // Other workers do independent local work while counts are in flight.
#if SKV4_PROFILE
    // Keep this site distinct from COMPACT_HELP_B in the v0.77 profiler.
    DeviceTimestampedData("SKV_S15D_COUNT_ROOT_WAIT_B", 0);
#endif
    if(worker==0) slot_barrier(SW+G,2);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_COUNT_ROOT_WAIT_E", 0);
    DeviceTimestampedData("SKV_S15D_COMPACT_B", 0);
#endif
    const uint32_t out=get_write_ptr(SKV4_CB_UNION_RECORDS);
    // Original gather tiles and IDs, not an exported/re-read compact cache.
#if SKV4_LOCAL_MIDDLE
    const uint32_t compact_split=early_prefix_split(count);
#else
    auto token_ids=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ip);
    const uint32_t compact_split=count/2;
#endif
    copy_prefix_runs(selected, compact_split, count, kp, out);
#if !SKV4_LOCAL_MIDDLE
    noc_semaphore_wait_min(compact_sync,2);
    noc_semaphore_set(compact_sync,0);
#endif
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_COMPACT_E", 0);
    DeviceTimestampedData("SKV_S15D_COUNT_PEER_READ_B", 0);
#endif
    if(worker) {
        slot_barrier(SW+G,2);
        noc_async_read(peer(0,countp),countp,COUNT_BYTES); noc_async_read_barrier();
    }
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_COUNT_PEER_READ_E", 0);
#endif
    uint32_t start=0,total=0;
    for(uint32_t w=0;w<SW;++w) { if(w<worker) start+=counts[w]; total+=counts[w]; }
    const uint32_t q=total/G,r=total%G;
#if SKV4_LOCAL_MIDDLE
    // Counts and CB28 IDs are stable after the slot barrier and peer read.
    // Start the middle read while BRISC may still be copying the prefix.
    counts[SW]=total;
    __sync_synchronize();
    noc_semaphore_set(compact_sync,N+3);
    TileGather<false> gather;
    gather.compact_planes(counts,total);
    // Only output delivery needs both halves. Consume the ACK before reset.
    noc_semaphore_wait_min(compact_sync,N+4);
    noc_semaphore_set(compact_sync,0);
#endif
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_DELIVER_B", 0);
#endif
    for(uint32_t owner=0;owner<G;++owner) {
        const uint32_t begin=owner*q+(owner<r?owner:r),live=q+(owner<r),end=begin+live;
        const uint32_t lo=start>begin?start:begin,hi=start+count<end?start+count:end;
        if(lo<hi) {
            const uint32_t src_begin=lo-start,out_begin=lo-begin,take=hi-lo;
            const uint32_t idp=out+ID_OUT_OFF+owner*ID_STRIDE+(out_begin*4&15u);
            auto oi=reinterpret_cast<tt_l1_ptr uint32_t*>(idp);
#if SKV4_LOCAL_MIDDLE
            for(uint32_t j=0;j<take;++j) oi[j]=packed_ids[src_begin+j];
#else
            for(uint32_t j=0;j<take;++j) oi[j]=token_ids[selected[src_begin+j]];
#endif
            __sync_synchronize();
            noc_async_write(idp,ids_out.get_noc_addr(slot)+(owner*M+out_begin)*4,take*4);
            for(uint32_t sent=0;sent<take;) {
                const uint32_t at=out_begin+sent,room=1024-at%1024;
                const uint32_t n=take-sent<room?take-sent:room;
                noc_async_write(out+(src_begin+sent)*(SKV4_DIM/4),
                    prefix_out.get_noc_addr((slot*G+owner)*PAGES+at/1024)+(at%1024)*(SKV4_DIM/4),n*(SKV4_DIM/4));
                sent+=n;
            }
        }
        if(worker==0) reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out+OC_OFF)[owner]=live;
    }
    if(worker==0) {
        __sync_synchronize(); noc_async_write(out+OC_OFF,counts_out.get_noc_addr(slot),G*4);
    }
#if SKV4_LOCAL_MIDDLE
    gather.finish();
#endif
    noc_async_write_barrier();
    cb_pop_front(SKV4_CB_TOKEN_IDS,1);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_DELIVER_E", 0);
#endif
}
"""
        )
    )


DENSE_PREFIX_UNPACK = r"""
// Blackhole UInt32 unpack-to-Dst. Keep copy_tile's normal context switch and
// destination semaphore. Only the row start and row length are nonstandard.
inline void copy_prefix_to_dst() {
#if SKV4_TILES < 8
#ifdef TRISC_UNPACK
    constexpr uint32_t words = SKV4_DIM / 16;
    // ch0.Y advances Tile_x_dim words in L1. ch1.Y advances a full 16-word
    // Dst row. compact_plane overwrites the inactive columns before use.
    constexpr uint32_t inc_y = (1u << 6) | (1u << 2);
    constexpr uint32_t row = TT_OP_UNPACR(SrcA, inc_y, 0, 0, 0, 1, 0,
                                          p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>(
        words | (words << 16));
    TTI_SETADCXX(p_setadc::UNP_A, words - 1, 0);
    ckernel::ckernel_template rows(2, 16, row);
    rows.program();
    TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b1010);
#endif
#endif
    copy_tile(SKV4_CB_PACKED_PREFIX, 0, 0);
#if SKV4_TILES < 8
#ifdef TRISC_UNPACK
    // The following matmul programs its own MOP, but uses the canonical
    // context widths and counters. Restore both input contexts first.
    TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b1010);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_unpack::FACE_DIM_16x16, p_cfg::WRCFG_32b,
              THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32);
    TTI_SETADCXX(p_setadc::UNP_A, 255, 0);
#endif
#endif
}
"""


PREFIX_EXPAND = r"""#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void clear_score() {
    #pragma GCC unroll 32
    for(uint32_t i=0;i<32;++i)
        sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>()=sfpi::vFloat(0.0f);
}
inline void expand_prefix_planes() {
    // The packed source occupies vectors 0..15 in Dst0. At D256 the
    // last output reuses that tile. Read vectors 8..15 first so writing
    // the top-right face can no longer overwrite an unread input.
    #pragma GCC unroll 2
    for(uint32_t face=0;face<2;++face) {
        const uint32_t face_row=1-face;
        #pragma GCC unroll 8
        for(uint32_t v=0;v<8;++v) {
            sfpi::vUInt packed=sfpi::dst_reg[face_row*8+v]
                .mode<sfpi::DataLayout::U32>();
            packed = compact_plane(packed);
            #pragma GCC unroll 8
            for(uint32_t plane=0;plane<SKV4_TILES;++plane) {
            #pragma GCC unroll 2
            for(uint32_t half=0;half<2;++half) {
                // 0x42000000 encodes 32. Bits 19 and 20 add 2*c,
                // giving the exact levels -3, -1, 1, 3 after subtracting 35.
#if SKV4_CODEGEN_CONSTANT_LEVELS
                const sfpi::vFloat val = shared_level(sfpi::shft(packed, 19-int(4*plane+2*half)));
#else
                const sfpi::vUInt bits =
                    sfpi::shft(packed, 19-int(4*plane+2*half)) & 0x00180000u;
                const sfpi::vFloat val = sfpi::as<sfpi::vFloat>(bits | 0x42000000u) - 35.0f;
#endif
                sfpi::dst_reg[((plane+1)&7u)*32+face_row*16+half*8+v]
                    .mode<sfpi::DataLayout::F32>()=val;
            }
            }
        }
    }
}
}
#endif
inline void expand_prefix() {
    constexpr uint32_t live = SKV4_TILES;
    cb_reserve_back(SKV4_CB_DECODED_KEYS,live);
    tile_regs_acquire();
    copy_prefix_to_dst();
    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,
        expand_prefix_planes,0,VectorMode::None));
    tile_regs_commit();
    tile_regs_wait();
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < live; ++i) pack_tile((1+i)&7u,SKV4_CB_DECODED_KEYS);
    tile_regs_release();
    cb_push_back(SKV4_CB_DECODED_KEYS,live);
}
"""


def compute(*, profile, n, head_dim=256, debug=False):
    """Construct this kernel from explicit semantic layout/schedule arguments."""
    return (
        cpp_defines(CB)
        + semaphore_defines(SEM)
        + TilePlan(head_dim).defines()
        + COMPACT_PLANE
        + stage15_defines("compute")
        + profile_defines(profile=profile, debug=debug)
        + (
            r"""#if SKV4_PROFILE
#include "tools/profiler/kernel_profiler.hpp"
#endif
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/experimental/topk_xl.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#include <cstdint>
#include "api/compute/pack_untilize.h"
"""
            + DENSE_PREFIX_UNPACK
            + r"""
template<typename T> inline T s15_compute_0_arg(uint32_t i) { return get_arg_val<T>(SKV4_ARG_S15_RT_CHUNKS+i); }
#define get_arg_val s15_compute_0_arg
"""
            + "#define SKV4_CODEGEN_CONSTANT_LEVELS 0\n"
            + PREFIX_EXPAND
            + r"""__attribute__((noinline)) void s15_compute_0() {
    constexpr uint32_t N=get_compile_time_arg_val(SKV4_ARG_S15_CT_N), PHASE=get_compile_time_arg_val(SKV4_ARG_S15_CT_PHASE);
    compute_kernel_hw_startup(SKV4_CB_PACKED_PREFIX,SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS);
    // Short codebooks leave some of these workers idle during Fine. Configure
    // FP32 DEST before the first write, including on non-merge workers.
    MATH((llk_math_reconfig_remap(true)));
    cb_wait_front(SKV4_CB_QUERY,SKV4_TILES);
    cb_wait_front(SKV4_CB_COMPUTE_CONTROL,1);
    const uint32_t LIVE_CHUNKS=read_tile_value(SKV4_CB_COMPUTE_CONTROL,0,1);
    if constexpr(PHASE>0) {
        // Unfused TopK-XL leaves SFPU index tracking enabled across programs.
        // Custom SFPI execute calls do not initialize this state themselves.
        MATH(SFPU_UNARY_INIT(unused));
        for(uint32_t chunk=0;chunk<LIVE_CHUNKS;++chunk) {
            cb_wait_front(SKV4_CB_PACKED_PREFIX,1);
            // A packed chunk is consumed immediately; the writer can drain
            // its scores while MATH starts decoding the next chunk.
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_C_DECODE_B", 0);
#endif
            copy_tile_to_dst_init_short_with_dt(SKV4_CB_DECODED_KEYS,SKV4_CB_PACKED_PREFIX);
            pack_reconfig_data_format(SKV4_CB_DECODED_KEYS);
            expand_prefix();
            cb_pop_front(SKV4_CB_PACKED_PREFIX,1);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_C_DECODE_E", 0);
    DeviceTimestampedData("SKV_S15D_C_MATMUL_B", 0);
#endif
            if constexpr(PHASE!=3) {
                if constexpr(PHASE==2) {
                    // Matrix maps Q -> SrcB, K -> SrcA, unlike tile-copy.
                    reconfig_data_format<SrcOrder::Reverse>(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS);
                    matmul_init(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS,1);
                    pack_reconfig_data_format(SKV4_CB_SCORE_TILES);
                }
                cb_wait_front(SKV4_CB_DECODED_KEYS,SKV4_TILES);
                if constexpr(PHASE==2) {
                    cb_reserve_back(SKV4_CB_SCORE_TILES,1);
                    tile_regs_acquire();
                    if(chunk==0) {
                        // A prior unfused TopK-XL leaves the first FPU output
                        // contaminated even after ZEROACC. Materialize zeros
                        // once; later chunks are cleared by the PACK release.
                        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,
                            DST_ACCUM_MODE,clear_score,0,VectorMode::None));
                        // SFPU execute preserves source zero flags; restore
                        // the normal floating-point matmul interpretation.
                        reconfig_data_format<SrcOrder::Reverse>(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS);
                    }
                    for(uint32_t kt=0;kt<SKV4_TILES;++kt) matmul_tiles(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS,kt,kt,0);
                    tile_regs_commit(); tile_regs_wait();
                    // The writer consumes only face-0 rows 0..3 and face-1
                    // rows 0..3.  Packing the first 20 face rows preserves
                    // those byte offsets while avoiding the unused 1,408 B.
                    pack_rows_init(20);
                    pack_rows(0,SKV4_CB_SCORE_TILES);
                    pack_rows_uninit();
                    // pack_rows replaces the default packer MOP.  The next
                    // chunk's decoded BF16 key tiles use ordinary pack_tile.
                    pack_init(SKV4_CB_DECODED_KEYS);
                    tile_regs_release(); cb_push_back(SKV4_CB_SCORE_TILES,1);
                }
                cb_pop_front(SKV4_CB_DECODED_KEYS,SKV4_TILES);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_C_MATMUL_E", 0);
#endif
            }
        }
    }
    cb_pop_front(SKV4_CB_COMPUTE_CONTROL,1);
    cb_pop_front(SKV4_CB_QUERY,SKV4_TILES);
}
#undef get_arg_val
template<typename T> inline T s15_compute_1_arg(uint32_t i) { return get_arg_val<T>(SKV4_ARG_S15_RT_CHUNKS+i); }
#define get_arg_val s15_compute_1_arg
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Concatenate two 16-column K1024 runs in the first transpose of
// the K2048 rebuild. Rank t*1024 + col*64 + row becomes
// (8*t + col/2)*128 + (col%2)*64 + row in the two output tiles.
template<int face, int row = 0, bool low = false>
inline __attribute__((always_inline)) void split_rows() {
    constexpr int target = (face%4)*16 + (face/4)*8 + row/2 + (row%2)*64;
    TTI_MOVB2D(low, 16+row, ADDR_MOD_7, p_movb2d::MOV_1_ROW, target);
    if constexpr (row<15) split_rows<face, row+1, low>();
}
template<int face, bool low>
inline __attribute__((always_inline)) void read_partner_face() {
    constexpr int off = 128 + 16*face;
    TTI_MOVD2B(low, 16, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, off);
    TTI_MOVD2B(low, 20, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, off+4);
    TTI_MOVD2B(low, 24, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, off+8);
    TTI_MOVD2B(low, 28, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, off+12);
    TTI_TRNSPSRCB;
}
template<int face>
inline void transpose_partner() {
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Tf32));
    read_partner_face<face,false>();
    split_rows<face>();
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Float16_b));
    read_partner_face<face,true>();
    cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(0);
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Float32));
    split_rows<face,0,true>();
    cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(1);
}
inline void join_pair_math(bool asc) {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
    enter_transpose_cfg_block();
    transpose_partner<0>(); transpose_partner<1>();
    transpose_partner<2>(); transpose_partner<3>();
    transpose_partner<4>(); transpose_partner<5>();
    transpose_partner<6>(); transpose_partner<7>();
    topk_rebuild_build2048_mop_config();
    load_replay_buf<Exec>(0, 16, [asc] {
        load16_rows_x2<2>();
        bitonic_sort_len_16_alt_swaps<true>(asc);
    });
    TTI_SFPTRANSP(0, 0, 0, 0);
    load_replay_buf<Exec>(16, 8, [asc] { bitonic_sort_len_16_alt_swaps<true>(asc); });
    TTI_SFPTRANSP(0, 0, 0, 0);
    load_replay_buf<Exec>(24, 8, [] { store16_rows_x2<2, 16>(); });
    ckernel_unpack_template::run(7);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    transpose_8_faces<true, 256, false>();
    leave_transpose_cfg_block();
    canonical_big_block_with_replay<4>(asc);
    set_dst_write_addr_offset(2);
    canonical_big_block_with_replay<4>(asc);
    set_dst_write_addr_offset(0);
    topk_mop_config<true>();
    TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_ABD);
}
}
#endif
inline void join_pair(bool asc) {
    topk_xl_init<2048,true>();
    UNPACK((llk_unpack_set_srcb_dummy_valid()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::join_pair_math, 0, VectorMode::RC_custom, asc)));
}
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void tag_second_tile(uint32_t unused) {
    #pragma GCC unroll 8
    for (uint32_t i=0; i<32; ++i) {
        sfpi::vUInt key = sfpi::dst_reg[64+i].mode<sfpi::DataLayout::U32>();
        sfpi::dst_reg[64+i].mode<sfpi::DataLayout::U32>() = key | 32u;
    }
}
// The raw TopK coordinate is [pair:5 | column:5 | tile:1 | row:5].
// Keep it in the score's low half until both peer reductions finish.
// In the compact path pairs 0..2 occupy bits 11..12. Convert the
// native tile coordinate to physical row order only once, on the root.
// BF16 ties may resolve differently than a separate UInt32 index tree.
inline void split_pair_frontier(uint32_t unused) {
    #pragma GCC unroll 2
    for (uint32_t i = 0; i < 64; ++i) {
        sfpi::vUInt bits = sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>();
        sfpi::vUInt pos = (bits & 0x1800u) |
            (sfpi::shft(bits, -6) & 15u) | sfpi::shft(bits & 15u, 4) |
            sfpi::shft(bits & 1024u, -2) | sfpi::shft(bits & 48u, 5);
        sfpi::dst_reg[64 + i].mode<sfpi::DataLayout::U32>() = pos;
#if SKV4_CODEGEN_DEBUG
        sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>() = bits & 0xffff0000u;
#endif
    }
}
inline void source_remap_large(
        uint32_t base,uint32_t q1,uint32_t q2,uint32_t q3,uint32_t live) {
    #pragma GCC unroll 4
    for(uint32_t i=0;i<64;++i) {
        sfpi::vUInt v=sfpi::dst_reg[64+i].mode<sfpi::DataLayout::U32>();
        sfpi::vUInt out=v+base;
        v_if(v>=q1) { out=v+base+"""
            + str(1 * n)
            + r"""u-q1; }
        v_endif;
        v_if(v>=q2) { out=v+base+"""
            + str(2 * n)
            + r"""u-q2; }
        v_endif;
        v_if(v>=q3) { out=v+base+"""
            + str(3 * n)
            + r"""u-q3; }
        v_endif;
        v_if(v>=live) { out=0xffffffffu; }
        v_endif;
        sfpi::dst_reg[64+i].mode<sfpi::DataLayout::U32>()=out;
    }
}
}
#endif
inline void chunk_large(CircularBuffer& in,uint32_t dst,uint32_t active,bool ascending) {
    in.wait_front(2);
    topk_xl_copy_tile_init(SKV4_CB_LOCAL_SCORE_TILES);
    topk_xl_copy_tile<2048>(SKV4_CB_LOCAL_SCORE_TILES,dst,0,active);
    in.pop_front(2);
    topk_xl_add_lsb_indices_init();
    topk_xl_add_lsb_indices<2048,0>(dst);
    topk_xl_init<2048,true>();
    topk_xl_local_sort<2048>(dst,ascending);
    topk_xl_separate_indices_row_major_reinit();
    topk_xl_separate_indices_row_major<2048>(dst);
    topk_xl_separate_indices_row_major_advance_chunk_base<2048>();
}
__attribute__((noinline)) void s15_compute_1() {
    cb_wait_front(SKV4_CB_QUERY_READY,1);
    const uint32_t live=ckernel::read_tile_value(SKV4_CB_QUERY_READY,0,9);
    const uint32_t unique=ckernel::read_tile_value(SKV4_CB_QUERY_READY,0,10);
    const bool compact_pair=unique<=6*1024;
    const uint32_t chunks=(live+2047)/2048;
    const uint32_t tail=live?(live-(chunks-1)*2048):1;
    const uint32_t shard=get_arg_val<uint32_t>(SKV4_ARG_S15_PHASE_RT_SHARD),local=get_arg_val<uint32_t>(SKV4_ARG_S15_PHASE_RT_LIVE);
    const uint32_t q1=ckernel::read_tile_value(SKV4_CB_QUERY_READY,0,6);
    const uint32_t q2=ckernel::read_tile_value(SKV4_CB_QUERY_READY,0,7);
    const uint32_t q3=ckernel::read_tile_value(SKV4_CB_QUERY_READY,0,8);
    reconfig_data_format(SKV4_CB_LOCAL_SCORE_TILES,SKV4_CB_LOCAL_SCORE_TILES);
    pack_reconfig_data_format(SKV4_CB_FRONTIER_VALUES);
    CircularBuffer in(SKV4_CB_LOCAL_SCORE_TILES),values(SKV4_CB_FRONTIER_VALUES),indices(SKV4_CB_FRONTIER_INDICES);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_C_LOCAL_B", 0);
#endif
    tile_regs_acquire();
    MATH(SFPU_UNARY_INIT(unused));
    if(compact_pair) {
        in.wait_front(1);
        topk_xl_copy_tile_init(SKV4_CB_LOCAL_SCORE_TILES);
        topk_xl_copy_tile<1024>(SKV4_CB_LOCAL_SCORE_TILES,2,0,live ? live : 1);
        in.pop_front(1);
        topk_xl_add_lsb_indices_init();
        if (shard<2) topk_xl_add_lsb_indices<1024,0>(2);
        else if (shard<4) topk_xl_add_lsb_indices<1024,1>(2);
        else topk_xl_add_lsb_indices<1024,2>(2);
        topk_xl_init<1024,true>();
        topk_xl_local_sort<1024>(2, shard&1u);
        if (shard&1u) {
            // Uniform bit 5 tags the second tile without changing its order.
            MATH(SFPU_UNARY_INIT(unused));
            MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,
                tag_second_tile,0,VectorMode::None,0));
            tile_regs_commit(); tile_regs_wait();
            pack_reconfig_data_format(SKV4_CB_FRONTIER_INDICES);
            indices.reserve_back(1);
            pack_tile(2,SKV4_CB_FRONTIER_INDICES);
            indices.push_back(1);
            tile_regs_release();
#if SKV4_PROFILE
            DeviceTimestampedData("SKV_S15D_C_LOCAL_E", 0);
#endif
            return;
        }
        cb_wait_front(SKV4_CB_COMPACT_TOPK_INPUT,1);
        topk_xl_copy_tile_init(SKV4_CB_COMPACT_TOPK_INPUT);
        topk_xl_copy_tile<1024>(SKV4_CB_COMPACT_TOPK_INPUT,3,0,1024);
        cb_pop_front(SKV4_CB_COMPACT_TOPK_INPUT,1);
        join_pair(shard!=0);
#if !SKV4_CODEGEN_DEBUG
        // The compact root carries Dst0:1 into s15_compute_2. Only the
        // two peer runs cross a core boundary. Debug exports every run.
#if SKV4_PROFILE
        if (shard == 0) {
            DeviceTimestampedData("SKV_S15D_C_LOCAL_E", 0);
        }
#endif
        if (shard == 0) return;
#endif
    } else {
        topk_xl_separate_indices_row_major_init_static<0,0>();
        chunk_large(in,0,chunks==1?tail:2048,false);
        if(chunks==1) {
            topk_xl_init<2048,false>();
            topk_xl_rebuild<2048,false>(0,shard!=0);
        }
        for(uint32_t c=1;c<chunks;++c) {
            chunk_large(in,4,c+1==chunks?tail:2048,true);
            topk_xl_init<2048,false>();
            topk_xl_merge<2048,false>(0);
            topk_xl_rebuild<2048,false>(0,c+1==chunks && shard!=0);
        }
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,
            source_remap_large,0,VectorMode::None,
            shard*"""
            + str(4 * n)
            + r"""u,q1,q2,q3,live));
    }
    tile_regs_commit(); tile_regs_wait();
    if (!compact_pair) {
        values.reserve_back(2);
        pack_tile(0,SKV4_CB_FRONTIER_VALUES); pack_tile(1,SKV4_CB_FRONTIER_VALUES);
        values.push_back(2);
    }
    pack_reconfig_data_format(SKV4_CB_FRONTIER_INDICES);
    indices.reserve_back(2);
    const uint32_t out_tile = compact_pair ? 0 : 2;
    pack_tile(out_tile,SKV4_CB_FRONTIER_INDICES);
    pack_tile(out_tile+1,SKV4_CB_FRONTIER_INDICES);
    indices.push_back(2);
    tile_regs_release();
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_C_LOCAL_E", 0);
#endif
}
#undef get_arg_val
template<typename T> inline T s15_compute_2_arg(uint32_t i) { return get_arg_val<T>(SKV4_ARG_S15_RT_CHUNKS+i); }
#define get_arg_val s15_compute_2_arg
__attribute__((noinline)) void s15_compute_2() {
    constexpr uint32_t K=get_compile_time_arg_val(SKV4_ARG_S15_CT_K);
    constexpr uint32_t W=get_compile_time_arg_val(SKV4_ARG_S15_CT_WORKERS);
    static_assert(K==2048 && W==6);
    constexpr uint32_t TILES=2,SURV_VALUES=0,SURV_IDS=2;
    constexpr uint32_t IN_VALUES=4,IN_IDS=6;
    const uint32_t shard=get_arg_val<uint32_t>(SKV4_ARG_S15_PHASE_RT_SHARD);
    CircularBuffer control(SKV4_CB_QUERY_READY);
    control.wait_front(1);
    const bool compact_pair=ckernel::read_tile_value(SKV4_CB_QUERY_READY,0,10)<=6*1024;
    const uint32_t incoming=compact_pair?2:(shard==0?3:1);
    reconfig_data_format(SKV4_CB_PEER_VALUES,SKV4_CB_PEER_VALUES);
    // A parent unpacks two face-ordered tiles. Only the bitmap consumer
    // at the root reads the physical lanes in row-major order.
    if (shard == 0) {
        pack_untilize_dest_init<TILES,TILES,false,32,false,false>(SKV4_CB_MERGED_VALUES);
    } else {
        pack_reconfig_data_format(SKV4_CB_MERGED_VALUES);
    }
    CircularBuffer own_score(SKV4_CB_FRONTIER_VALUES),own_id(SKV4_CB_FRONTIER_INDICES),local_ready(SKV4_CB_COMPACT_TOPK_INPUT);
    CircularBuffer score_cb(SKV4_CB_PEER_VALUES),id_cb(SKV4_CB_PEER_INDICES),out_score(SKV4_CB_MERGED_VALUES),out_id(SKV4_CB_MERGED_INDICES);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_C_MERGE_B", 0);
#endif
    if (compact_pair) {
#if SKV4_CODEGEN_DEBUG
        tile_regs_acquire();
        own_id.wait_front(TILES);
        topk_xl_copy_tile_init(SKV4_CB_FRONTIER_INDICES);
        topk_xl_copy_tile<K>(SKV4_CB_FRONTIER_INDICES, 0, 0, K);
#endif
        for (uint32_t edge = 0; edge < incoming; ++edge) {
            id_cb.wait_front(TILES);
            topk_xl_copy_tile_init(SKV4_CB_PEER_INDICES);
            topk_xl_copy_tile<K>(SKV4_CB_PEER_INDICES, 2, 0, K);
            id_cb.pop_front(TILES);
            topk_xl_init<K,true>();
            topk_xl_merge<K,true>(0);
            topk_xl_rebuild<K,true>(0, false);
        }
        MATH(SFPU_UNARY_INIT(unused));
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,
            split_pair_frontier,0,VectorMode::None,0));
    } else {
        tile_regs_acquire();
        local_ready.wait_front(1);
        own_score.wait_front(TILES);
        topk_xl_copy_tile_init(SKV4_CB_FRONTIER_VALUES);
        topk_xl_copy_tile<K>(SKV4_CB_FRONTIER_VALUES,SURV_VALUES,0,K);
        own_id.wait_front(TILES);
        topk_xl_copy_tile_init(SKV4_CB_FRONTIER_INDICES);
        topk_xl_copy_tile<K>(SKV4_CB_FRONTIER_INDICES,SURV_IDS,0,K);
        local_ready.pop_front(1);
        if(shard!=0) {
            topk_xl_init<K,false>();
            topk_xl_rebuild<K,false>(SURV_VALUES,false);
        }
        for(uint32_t edge=0;edge<incoming;++edge) {
            score_cb.wait_front(TILES);
            topk_xl_copy_tile_init(SKV4_CB_PEER_VALUES);
            topk_xl_copy_tile<K>(SKV4_CB_PEER_VALUES,IN_VALUES,0,K);
            score_cb.pop_front(TILES);
            id_cb.wait_front(TILES);
            topk_xl_copy_tile_init(SKV4_CB_PEER_INDICES);
            topk_xl_copy_tile<K>(SKV4_CB_PEER_INDICES,IN_IDS,0,K);
            id_cb.pop_front(TILES);
            topk_xl_init<K,false>();
            topk_xl_merge<K,false>(SURV_VALUES);
            const bool ascending=shard!=0 && edge+1==incoming;
            topk_xl_rebuild<K,false>(SURV_VALUES,ascending);
        }
    }
    tile_regs_commit(); tile_regs_wait();
    if (shard != 0) {
        out_score.reserve_back(TILES);
        pack_tile(SURV_VALUES, SKV4_CB_MERGED_VALUES);
        pack_tile(SURV_VALUES+1, SKV4_CB_MERGED_VALUES);
        out_score.push_back(TILES);
        pack_reconfig_data_format(SKV4_CB_MERGED_INDICES);
        out_id.reserve_back(TILES);
        pack_tile(SURV_IDS, SKV4_CB_MERGED_INDICES);
        pack_tile(SURV_IDS+1, SKV4_CB_MERGED_INDICES);
        out_id.push_back(TILES);
    } else {
        if (SKV4_CODEGEN_DEBUG) {
            out_score.reserve_back(TILES);
            pack_untilize_dest<TILES,TILES>(SKV4_CB_MERGED_VALUES,1,0,SURV_VALUES);
            out_score.push_back(TILES);
        }
        pack_untilize_dest_init<TILES,TILES,false,32,false,false>(SKV4_CB_MERGED_INDICES);
        out_id.reserve_back(TILES);
        pack_untilize_dest<TILES,TILES>(SKV4_CB_MERGED_INDICES,1,0,SURV_IDS);
        out_id.push_back(TILES);
    }
    tile_regs_release();
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_C_MERGE_E", 0);
#endif
}
#undef get_arg_val
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void bitmap_join(uint32_t vectors) {
    #pragma GCC unroll 2
    for (uint32_t i = 0; i < vectors; ++i) {
        sfpi::vUInt bits = sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>();
        #pragma GCC unroll 5
        for (uint32_t j = 1; j < 6; ++j) {
            sfpi::vUInt other = sfpi::dst_reg[j*32+i].mode<sfpi::DataLayout::U32>();
            bits = bits | other;
        }
        if (vectors == 8) {
            #pragma GCC unroll 6
            for (uint32_t j = 0; j < 6; ++j) {
                sfpi::vUInt other = sfpi::dst_reg[j*32+8+i].mode<sfpi::DataLayout::U32>();
                bits = bits | other;
            }
        }
        sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>() = bits;
    }
}
}
#endif
inline void merge_bitmap_tiles(uint32_t vectors) {
    // The preceding TopK wrote an untilized index pair. Reset PACK before
    // consuming the six raw UInt32 bitmaps or the union loses members.
    pack_untilize_uninit(SKV4_CB_MERGED_INDICES);
    pack_reconfig_data_format(SKV4_CB_UNION_BITMAP);
    pack_init(SKV4_CB_UNION_BITMAP);
    cb_wait_front(SKV4_CB_BITMAP_EXCHANGE, 6);
    cb_reserve_back(SKV4_CB_UNION_BITMAP, 1);
    copy_tile_to_dst_init_short_with_dt(SKV4_CB_PEER_INDICES, SKV4_CB_BITMAP_EXCHANGE);
    MATH(SFPU_UNARY_INIT(unused));
    tile_regs_acquire();
    for (uint32_t part = 0; part < 6; ++part)
        copy_tile(SKV4_CB_BITMAP_EXCHANGE, part, part);
    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
        bitmap_join, 0, VectorMode::None, vectors));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, SKV4_CB_UNION_BITMAP);
    tile_regs_release();
    cb_push_back(SKV4_CB_UNION_BITMAP, 1);
    cb_pop_front(SKV4_CB_BITMAP_EXCHANGE, 6);
}
void kernel_main() {
    s15_compute_0(); s15_compute_1();
    const uint32_t s15_worker=get_arg_val<uint32_t>(SKV4_ARG_S15_RT_WORKER);
    const uint32_t s15_shard=s15_worker/4;
    const bool s15_compact_pair=
        ckernel::read_tile_value(SKV4_CB_QUERY_READY,0,10)<=6*1024;
    if((s15_compact_pair && s15_shard==0) ||
       (!s15_compact_pair && (s15_shard&1u)==0)) s15_compute_2();
    cb_pop_front(SKV4_CB_QUERY_READY,1);
    // Compact pools use the first two faces of each tile. Fold
    // the two RISCs into face zero before publishing the union.
    if (s15_shard == 0) merge_bitmap_tiles(s15_compact_pair ? 8 : 32);
}"""
        )
    )


def writer(*, profile, debug=True, head_dim=256, local_args=""):
    """Construct this kernel from explicit semantic layout/schedule arguments."""
    return (
        cpp_defines(CB)
        + semaphore_defines(SEM)
        + TilePlan(head_dim).defines()
        + stage15_defines("writer")
        + profile_defines(profile=profile, debug=bool(debug))
        + (
            r"""#if SKV4_PROFILE
#include "tools/profiler/kernel_profiler.hpp"
#endif
#include "api/dataflow/dataflow_api.h"
"""
            + COPY_PREFIX_RUNS
            + local_middle(local_args)
            + BITMAP_FILL
            + POSTING_FILTER
            + DUAL_PREFIX
            + r"""constexpr uint32_t N=get_compile_time_arg_val(SKV4_ARG_S15_CT_N),W=get_compile_time_arg_val(SKV4_ARG_S15_CT_WORKERS);
constexpr uint32_t PAD=get_compile_time_arg_val(SKV4_ARG_S15_CT_PAD),M=get_compile_time_arg_val(SKV4_ARG_S15_CT_M);
constexpr bool DEBUG=get_compile_time_arg_val(SKV4_ARG_S15_CT_DEBUG);
constexpr uint32_t CHUNKS=get_compile_time_arg_val(SKV4_ARG_S15_CT_CHUNKS),G=4,K=2048,SW=W*G;
constexpr uint32_t BITMAP_DOMAIN=get_compile_time_arg_val(SKV4_ARG_S15_CT_BITMAP_DOMAIN);
constexpr uint32_t N15=N*SW,BITMAP_BYTES=((BITMAP_DOMAIN+511)/512)*64;
constexpr uint32_t FAST_BITMAP_BYTES=((6*1024+511)/512)*64;
constexpr uint32_t BM_PARTS=W;
static_assert(W==6 && M>=16*W && M%16==0);
inline uint32_t bitmap_begin(uint32_t part) { return (M/16*part/W)*16; }
constexpr uint32_t WORDS=N/32,STRIDE=((WORDS*4+123)/64)*64;
constexpr uint32_t POS_OFF=G*STRIDE,COUNT_BYTES=((SW*4+63)/64)*64;
constexpr uint32_t ID_STRIDE=N*4+64,ID_OUT_OFF=N*(SKV4_DIM/4),OC_OFF=ID_OUT_OFF+G*ID_STRIDE;
constexpr uint32_t PEERS=SKV4_ARG_S15_RT_END,ADDR=PEERS+SW*2;
constexpr auto qa=TensorAccessorArgs<SKV4_ARG_S15_CT_ACCESSORS>();
constexpr auto oa=TensorAccessorArgs<qa.next_compile_time_args_offset()>();
constexpr auto pa=TensorAccessorArgs<oa.next_compile_time_args_offset()>();
constexpr auto cta=TensorAccessorArgs<pa.next_compile_time_args_offset()>();
#if SKV4_CODEGEN_DEBUG
constexpr auto drs=TensorAccessorArgs<cta.next_compile_time_args_offset()>();
constexpr auto dri=TensorAccessorArgs<drs.next_compile_time_args_offset()>();
constexpr auto dls=TensorAccessorArgs<dri.next_compile_time_args_offset()>();
constexpr auto dli=TensorAccessorArgs<dls.next_compile_time_args_offset()>();
constexpr auto dhs=TensorAccessorArgs<dli.next_compile_time_args_offset()>();
constexpr auto dhi=TensorAccessorArgs<dhs.next_compile_time_args_offset()>();
#endif
inline uint64_t peer(uint32_t worker,uint32_t addr) {
    return get_noc_addr(get_arg_val<uint32_t>(PEERS+2*worker),
                       get_arg_val<uint32_t>(PEERS+2*worker+1),addr);
}
inline void notify(uint32_t sem,uint32_t owner) {
    noc_semaphore_inc(peer(owner,get_semaphore(sem)),1);
    noc_async_atomic_barrier();
}
inline uint32_t stage15_source_position(uint32_t p,uint32_t unique) {
    if(unique>6*1024) return p;
    if(p>=6*1024) return 0xffffffffu;
    const uint32_t shard=p/1024,local=p%1024;
    const uint32_t global_chunks=(unique+31)/32;
    uint32_t compact=0;
    for(uint32_t q=0;q<G;++q) {
        const uint32_t worker=shard*G+q;
        const uint32_t lo=(global_chunks*worker/SW)*32;
        const uint32_t hi0=(global_chunks*(worker+1)/SW)*32;
        const uint32_t hi=hi0<unique?hi0:unique;
        const uint32_t live=hi>lo?hi-lo:0;
        if(local<compact+live) return worker*N+(local-compact);
        compact+=live;
    }
    return 0xffffffffu;
}
inline void build_membership(uint32_t worker) {
    cb_wait_front(SKV4_CB_QUERY_CONTROL, 1);
    const auto job = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        get_read_ptr(SKV4_CB_QUERY_CONTROL));
    const auto f = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(job[0]);
    const uint32_t bp = job[1], words = job[2], n = job[3];
    cb_pop_front(SKV4_CB_QUERY_CONTROL, 1);
    const uint32_t offset = worker * words;
    auto bitmap = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bp);
    for (uint32_t off = 0; off < words * 4; off += MEM_ZEROS_SIZE) {
        const uint32_t left = words * 4 - off;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), bp + offset * 4 + off,
                       left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
    uint32_t cursor = 0, hi = n;
    while (cursor < hi) {
        const uint32_t mid = (cursor + hi) / 2;
        if ((f[16 + mid] >> 5) < offset) cursor = mid + 1;
        else hi = mid;
    }
    noc_async_read_barrier();
    while (cursor < n) {
        const uint32_t word = f[16 + cursor] >> 5;
        if (word - offset >= words) break;
        uint32_t bits = 0;
        do {
            bits |= 1u << (f[16 + cursor] & 31);
            ++cursor;
        } while (cursor < n && (f[16 + cursor] >> 5) == word);
        bitmap[word] = bits;
    }
    __sync_synchronize();
    if (worker) {
        noc_async_write(bp + offset * 4, peer(0, bp + offset * 4), words * 4);
        noc_async_write_barrier();
    }
    // No reader can enter phase 2 until this phase's writes have landed.
    notify(SKV4_SEM_INGEST_JOIN, 0);
    if (!worker) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            get_semaphore(SKV4_SEM_INGEST_JOIN)), SW);
        for (uint32_t w = 1; w < SW; ++w)
            noc_async_write(bp, peer(w, bp), words * SW * 4);
        noc_async_write_barrier();
        for (uint32_t w = 0; w < SW; ++w)
            noc_semaphore_inc(peer(w, get_semaphore(SKV4_SEM_INGEST_RELEASE)), 1);
        noc_async_atomic_barrier();
    }
}
void kernel_main() {
    const uint32_t worker=get_arg_val<uint32_t>(SKV4_ARG_S15_RT_WORKER),slot=get_arg_val<uint32_t>(SKV4_ARG_S15_RT_SLOT);
    const uint32_t shard=worker/G,quarter=worker%G;
#if SKV4_CODEGEN_DEBUG
    const uint32_t base=get_write_ptr(SKV4_CB_HEAD_SCORES);
#endif
    // The reader reserves Q and signals its destination before fetching
    // postings. Fan out Q while the readers work on the candidate pool.
    if(worker==0) {
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_QUERY_FANOUT_B", 0);
#endif
        cb_wait_front(SKV4_CB_QUERY,SKV4_TILES);
        auto ready=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_QUERY_DESTINATIONS_READY));
        noc_semaphore_wait(ready,SW-1); noc_semaphore_set(ready,0);
        const uint32_t qp=get_read_ptr(SKV4_CB_QUERY);
        // Each existing four-core group is a physically dense rectangle.
        for(uint32_t shard=0;shard<W;++shard) {
            uint32_t x0=255,y0=255,x1=0,y1=0;
            for(uint32_t h=0;h<G;++h) {
                const uint32_t x=get_arg_val<uint32_t>(PEERS+2*(shard*G+h));
                const uint32_t y=get_arg_val<uint32_t>(PEERS+2*(shard*G+h)+1);
                x0=x<x0?x:x0; x1=x>x1?x:x1; y0=y<y0?y:y0; y1=y>y1?y:y1;
            }
            // get_noc_multicast_addr maps coordinates but does NOT reorder
            // endpoints. NoC1 is mirrored, unlike the reader's NoC0.
            const uint64_t dst=noc_index==0?get_noc_multicast_addr(x0,y0,x1,y1,qp)
                                           :get_noc_multicast_addr(x1,y1,x0,y0,qp);
            noc_async_write_multicast(qp,dst,
                                      SKV4_TILES*256,G-(shard==0));
        }
        noc_async_write_barrier();
        // One notification per worker, never per tile/key. Destination CB
        // addresses and readiness were established before the bulk writes.
        for(uint32_t w=1;w<SW;++w)
            noc_semaphore_inc(peer(w,get_semaphore(SKV4_SEM_QUERY_DATA_READY)),1);
        noc_async_atomic_barrier();
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_QUERY_FANOUT_E", 0);
#endif
    }
    build_membership(worker);
    // The reader has fenced both the posting reads and the membership bitmap.
    cb_wait_front(SKV4_CB_QUERY_CONTROL, 1);
    auto job = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_QUERY_CONTROL));
    auto fine = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(job[7]);
    auto desc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(job[8]);
    auto bitmap_in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(job[9]);
    auto pivot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(job[10]);
    uint32_t failure = 0;
    const uint32_t head_ids = select_ids<true>(job[0], 0, job[1], job[2], job[3],
        job[4], job[5], job[6], fine, desc, bitmap_in, pivot, failure);
    cb_pop_front(SKV4_CB_QUERY_CONTROL, 1);
    fine[5] = head_ids;
    fine[6] = failure;
    __sync_synchronize();
    noc_semaphore_set(fine + 4, 1);
    // Only score assembly depends on the final per-worker candidate count.
    cb_wait_front(SKV4_CB_WRITER_CONTROL,1);
    const auto live=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_WRITER_CONTROL));
    const uint32_t LIVE_KEYS=live[0],LIVE_CHUNKS=live[1],UNIQUE=live[2];
    const auto inputs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(live[3]);
    const uint32_t packed_base = live[4], first_token = live[6];
    // token_rows is an interleaved DRAM tensor, one four-token page per row.
    const InterleavedAddrGen<true> tokens{.bank_base_address=live[5], .page_size=SKV4_DIM};
    // CB13 receives TopK indices only after all prefix gathers have joined.
    const uint32_t scratch = get_write_ptr(SKV4_CB_PEER_INDICES);
    const bool compact_pair = UNIQUE <= 6*1024;
    const uint32_t chunks = (UNIQUE+31)/32;
    const uint32_t first_tile = chunks*worker/SW - chunks*(worker-quarter)/SW;
    const uint32_t address = get_write_ptr(SKV4_CB_LOCAL_SCORE_TILES);
    uint64_t targets[G];
    #pragma GCC unroll 4
    for (uint32_t h=0; h<G; ++h)
        targets[h] = peer(shard*G+h, address+first_tile*64);
    uint32_t next_odd = 1, odd_reads = 0;
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_SCORE_ASSEMBLE_B", 0);
#endif
    for(uint32_t chunk=0;chunk<LIVE_CHUNKS;++chunk) {
        // Service the two-page score FIFO whenever it has work. Only wait
        // for a score after all pending reads that could unblock it are done.
        while (next_odd < LIVE_CHUNKS && !cb_pages_available_at_front(SKV4_CB_SCORE_TILES, 1)) {
            odd_reads += read_prefix_tile(tokens, first_token, inputs, LIVE_KEYS,
                                          next_odd, packed_base, scratch);
            if constexpr (SKV4_CODEGEN_DEBUG) live[8] = odd_reads;
            __sync_synchronize();
            noc_semaphore_set(live + 7, next_odd);
            next_odd += 2;
        }
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_SCORE_WAIT_B", 0);
#endif
        cb_wait_front(SKV4_CB_SCORE_TILES,1);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_SCORE_WAIT_E", 0);
    DeviceTimestampedData("SKV_S15D_SCORE_COPY_B", 0);
#endif
        // Both faces have the same row stride as a half score tile.
        // Each quarter owns a disjoint 32-key aligned slice of the shard.
        if (LIVE_KEYS) {
            const uint32_t src = get_read_ptr(SKV4_CB_SCORE_TILES);
            const uint32_t left = LIVE_KEYS - chunk*32;
            const uint32_t first = left >= 16 ? 32 : left*2;
            const uint32_t last = left >= 32 ? 32 : left>16 ? left*2-32 : 0;
            #pragma GCC unroll 4
            for (uint32_t h=0; h<G; ++h) {
                const uint64_t dst = targets[h] + chunk*64;
                noc_async_write_one_packet(src+h*32, dst, first);
                if (last) noc_async_write_one_packet(src+512+h*32, dst+32, last);
            }
        }
#if SKV4_CODEGEN_DEBUG
        // Only diagnostic snapshots need a contiguous score matrix at source.
        auto tile=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_SCORE_TILES));
        for(uint32_t h=0;h<G;++h) {
            auto row=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                base+h*N*2);
            #pragma GCC unroll 8
            for(uint32_t pair=0;pair<8;++pair) {
                row[chunk*16+pair]=tile[h*8+pair];
                row[chunk*16+8+pair]=tile[128+h*8+pair];
            }
        }
#endif
        // The scorer may overwrite this FIFO page as soon as we pop it.
        noc_async_writes_flushed();
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_SCORE_COPY_E", 0);
#endif
        cb_pop_front(SKV4_CB_SCORE_TILES,1);
    }
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_SCORE_ASSEMBLE_E", 0);
    DeviceTimestampedData("SKV_S15D_SCORE_ROUTE_B", 0);
#endif
    // Only the final ACK barrier can release the TopK owner.
    noc_async_write_barrier();
    cb_pop_front(SKV4_CB_WRITER_CONTROL,1);
    const uint32_t leader = shard * G;
    #pragma GCC unroll 4
    for (uint32_t h=0; h<G; ++h)
        noc_semaphore_inc(peer(leader+h,get_semaphore(SKV4_SEM_SHARD_SCORES_READY)),1);
    noc_async_atomic_barrier();
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_SCORE_ROUTE_E", 0);
#endif
#if SKV4_CODEGEN_DEBUG
    if constexpr(DEBUG) {
        // Optional snapshots are write-only diagnostics, never the transport.
        const auto ds=TensorAccessor(drs,get_arg_val<uint32_t>(ADDR+SKV4_ARG_S15_IO_SHARD_SCORES),PAD*2);
        const auto di=TensorAccessor(dri,get_arg_val<uint32_t>(ADDR+SKV4_ARG_S15_IO_SHARD_INDICES),PAD*4);
        const uint32_t tmp=get_write_ptr(SKV4_CB_DEBUG_SCRATCH),tail=PAD-G*N;
        auto ids=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp);
        for(uint32_t i=0;i<N;++i) ids[i]=worker*N+i;
        for(uint32_t i=N;i<N+tail;++i) ids[i]=0xffffffffu;
        auto pad=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tmp+(N+tail)*4);
        for(uint32_t i=0;i<tail;++i) pad[i]=0xff80u;
        for(uint32_t h=0;h<G;++h) {
            const uint32_t row=(slot*W+shard)*G+h;
            const uint32_t src=base+h*N*2;
            noc_async_write(src,ds.get_noc_addr(row)+quarter*N*2,N*2);
            noc_async_write(tmp,di.get_noc_addr(row)+quarter*N*4,(N+(quarter==3?tail:0))*4);
            if(quarter==3 && tail) noc_async_write(tmp+(N+tail)*4,ds.get_noc_addr(row)+G*N*2,tail*2);
        }
        noc_async_write_barrier();
    }
#endif
    if (compact_pair && (shard & 1u)) {
        cb_wait_front(SKV4_CB_FRONTIER_INDICES, 1);
        const uint32_t parent = worker - G;
        noc_async_write(get_read_ptr(SKV4_CB_FRONTIER_INDICES),
            peer(parent, get_write_ptr(SKV4_CB_COMPACT_TOPK_INPUT)), 4096);
        noc_async_write_barrier();
        cb_pop_front(SKV4_CB_FRONTIER_INDICES, 1);
        notify(SKV4_SEM_PARTNER_READY, parent);
    }
    const bool exports_indices = !compact_pair ||
        ((shard & 1u) == 0 && (shard != 0 || DEBUG));
    if(!compact_pair || (shard&1u)==0) {
        if (!compact_pair) cb_wait_front(SKV4_CB_FRONTIER_VALUES,2);
        if (exports_indices) cb_wait_front(SKV4_CB_FRONTIER_INDICES,2);
#if SKV4_PROFILE
        DeviceTimestampedData("SKV_S15D_K1024_EXPAND_B", 0);
#endif
        // The compact-pair path emits native K2048 rows directly. Above the
        // 6,144-entry threshold every fallback shard uses the native K2048
        // selector as well, so no scalar K1024-to-K2048 expansion remains.
        if(!compact_pair && (shard&1u)==0) {
            cb_reserve_back(SKV4_CB_COMPACT_TOPK_INPUT,1);
            cb_push_back(SKV4_CB_COMPACT_TOPK_INPUT,1);
        }
#if SKV4_PROFILE
        DeviceTimestampedData("SKV_S15D_K1024_EXPAND_E", 0);
#endif
        if(!compact_pair && (shard&1u)) {
            const uint32_t parent=(shard-1)*G+quarter;
            noc_async_write(get_read_ptr(SKV4_CB_FRONTIER_VALUES),
                peer(parent,get_write_ptr(SKV4_CB_PEER_VALUES)),K*2);
            noc_async_write(get_read_ptr(SKV4_CB_FRONTIER_INDICES),
                peer(parent,get_write_ptr(SKV4_CB_PEER_INDICES)),K*4);
            noc_async_write_barrier();
            notify(SKV4_SEM_TREE_FRONTIERS_READY,parent);
        }
#if SKV4_CODEGEN_DEBUG
        if constexpr(DEBUG) {
            const auto ds=TensorAccessor(dls,get_arg_val<uint32_t>(ADDR+SKV4_ARG_S15_IO_LOCAL_SCORES),W*K*2);
            const auto di=TensorAccessor(dli,get_arg_val<uint32_t>(ADDR+SKV4_ARG_S15_IO_LOCAL_INDICES),W*K*4);
            const uint32_t row=slot*G+quarter;
            uint32_t local_values = get_read_ptr(SKV4_CB_FRONTIER_VALUES);
            uint32_t local_ids = get_read_ptr(SKV4_CB_FRONTIER_INDICES);
            if (compact_pair) {
                // On compact trees the last two peer pages are free. Preserve
                // the debug ABI without touching the live packed peer packets.
                auto raw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local_ids);
                local_ids = get_write_ptr(SKV4_CB_PEER_INDICES) + 2*K*sizeof(uint32_t);
                auto decoded = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local_ids);
                auto bf = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(local_values);
                for (uint32_t i = 0; i < K; ++i) {
                    const uint32_t v = raw[i];
                    bf[i] = v >> 16;
                    decoded[i] = (v & 0x1800u) | ((v >> 6) & 15u) | ((v & 15u) << 4) |
                                 ((v & 1024u) >> 2) | ((v & 48u) << 5);
                }
            }
            noc_async_write(local_values,ds.get_noc_addr(row)+shard*K*2,K*2);
            noc_async_write(local_ids,di.get_noc_addr(row)+shard*K*4,K*4);
            noc_async_write_barrier();
        }
#endif
        notify(SKV4_SEM_FRONTIERS_READY,quarter);
        if(compact_pair && (shard==2 || shard==4)) {
            const uint32_t edge=shard==2?0:1;
            const uint32_t parent=quarter;
            noc_async_write(get_read_ptr(SKV4_CB_FRONTIER_INDICES),
                peer(parent,get_write_ptr(SKV4_CB_PEER_INDICES)+edge*K*4),K*4);
            noc_async_write_barrier();
            notify(SKV4_SEM_TREE_FRONTIERS_READY,parent);
        } else if(!compact_pair && (shard==2 || shard==4)) {
            cb_wait_front(SKV4_CB_MERGED_VALUES,2); cb_wait_front(SKV4_CB_MERGED_INDICES,2);
            const uint32_t edge=shard==2?1:2;
            const uint32_t parent=quarter;
            noc_async_write(get_read_ptr(SKV4_CB_MERGED_VALUES),
                peer(parent,get_write_ptr(SKV4_CB_PEER_VALUES)+edge*K*2),K*2);
            noc_async_write(get_read_ptr(SKV4_CB_MERGED_INDICES),
                peer(parent,get_write_ptr(SKV4_CB_PEER_INDICES)+edge*K*4),K*4);
            noc_async_write_barrier();
            notify(SKV4_SEM_TREE_FRONTIERS_READY,parent);
            cb_pop_front(SKV4_CB_MERGED_VALUES,2); cb_pop_front(SKV4_CB_MERGED_INDICES,2);
        }
    }
    if(worker<G) {
        cb_reserve_back(SKV4_CB_BITMAP_EXCHANGE, 6);
        // Global merge is still running on TRISC; clear only our own bitmap.
        const uint32_t active_bitmap_bytes=
            UNIQUE<=6*1024?FAST_BITMAP_BYTES:BITMAP_BYTES;
        {
            auto zero=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_BITMAP_EXCHANGE));
            for(uint32_t i=0;i<active_bitmap_bytes/4;++i) zero[i]=0;
        }
        cb_wait_front(SKV4_CB_MERGED_INDICES,2);
#if SKV4_CODEGEN_DEBUG
        cb_wait_front(SKV4_CB_MERGED_VALUES,2);
#endif
        // K2048 is untilized in native lane order. For an underfilled
        // frontier, holes are interspersed with live entries. Filter them
        // before taking the physical prefix or a short pool loses tokens.
        if (UNIQUE < K) {
            auto pos = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_MERGED_INDICES));
            auto val = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_read_ptr(SKV4_CB_MERGED_VALUES));
            uint32_t limit[W];
            for (uint32_t w=0; w<W; ++w) {
                const uint32_t lo = chunks*w/W*32;
                const uint32_t hi = chunks*(w+1)/W*32;
                limit[w] = (hi < UNIQUE ? hi : UNIQUE) - lo;
            }
            uint32_t dst = 0;
            for (uint32_t i=0; i<K; ++i) {
                const uint32_t p = pos[i];
                if (p/1024 >= W || p%1024 >= limit[p/1024]) continue;
                if constexpr (DEBUG) val[dst] = val[i];
                pos[dst++] = p;
            }
            for (; dst<K; ++dst) {
                if constexpr (DEBUG) val[dst] = 0xff80u;
                pos[dst] = 0xffffffffu;
            }
        }
        if (compact_pair) {
            __sync_synchronize();
            noc_semaphore_set(bitmap_sync<true>(), 1);
        }
#if SKV4_CODEGEN_DEBUG
        if constexpr(DEBUG) {
            const auto ds=TensorAccessor(dhs,get_arg_val<uint32_t>(ADDR+SKV4_ARG_S15_IO_HEAD_SCORES),K*2);
            const auto di=TensorAccessor(dhi,get_arg_val<uint32_t>(ADDR+SKV4_ARG_S15_IO_HEAD_INDICES),K*4);
            noc_async_write(get_read_ptr(SKV4_CB_MERGED_VALUES),ds.get_noc_addr(slot*G+worker),K*2);
            noc_async_write(get_read_ptr(SKV4_CB_MERGED_INDICES),di.get_noc_addr(slot*G+worker),K*4);
            noc_async_write_barrier();
        }
        cb_pop_front(SKV4_CB_MERGED_VALUES,2);
#endif
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_BITMAP_BUILD_B", 0);
    DeviceTimestampedData("SKV_S15D_BM_ID_BULK_B", 0);
#endif
        const uint32_t idp=get_read_ptr(SKV4_CB_MERGED_INDICES),scratch=get_write_ptr(SKV4_CB_BITMAP_EXCHANGE);
        for(uint32_t part=1;part<BM_PARTS;++part) {
            const uint32_t start=bitmap_begin(part);
            noc_async_write(idp+start*4,peer(part*G+worker,scratch),(bitmap_begin(part+1)-start)*4);
        }
        noc_async_write_barrier();
        for(uint32_t part=1;part<BM_PARTS;++part)
            noc_semaphore_inc(peer(part*G+worker,get_semaphore(SKV4_SEM_BITMAP_INPUT_READY)),1);
        noc_async_atomic_barrier();
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_BM_ID_BULK_E", 0);
    DeviceTimestampedData("SKV_S15D_BM_ROOT_BUILD_B", 0);
#endif
        const uint32_t bp=get_write_ptr(SKV4_CB_BITMAP_EXCHANGE);
        auto bitmap=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bp);
        auto ids=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idp);
        if (compact_pair) {
            fill_bitmap(bitmap, ids, bitmap_begin(1) / 2, 6 * 1024);
            bitmap_finish<true>();
        } else {
            fill_bitmap(bitmap, ids, bitmap_begin(1), BITMAP_DOMAIN);
        }
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_BM_ROOT_BUILD_E", 0);
    DeviceTimestampedData("SKV_S15D_BM_JOIN_B", 0);
#endif
        auto done=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_BITMAP_PARTS_READY));
        noc_semaphore_wait(done,BM_PARTS-1); noc_semaphore_set(done,0);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_BM_JOIN_E", 0);
    DeviceTimestampedData("SKV_S15D_BM_OR_B", 0);
#endif
        __sync_synchronize();
        cb_push_back(SKV4_CB_BITMAP_EXCHANGE, 6);
        cb_wait_front(SKV4_CB_UNION_BITMAP, 1);
        cb_pop_front(SKV4_CB_UNION_BITMAP, 1);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_BM_OR_E", 0);
#endif
        __sync_synchronize();
        cb_pop_front(SKV4_CB_MERGED_INDICES,2);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_BITMAP_BUILD_E", 0);
#endif
        notify(SKV4_SEM_EPOCH_JOIN,0);
    }
    if (worker >= G && worker < G * BM_PARTS && compact_pair) {
        const uint32_t part = worker / G;
        bitmap_second<false>(get_write_ptr(SKV4_CB_UNION_BITMAP),
            get_write_ptr(SKV4_CB_BITMAP_EXCHANGE), bitmap_begin(part+1)-bitmap_begin(part));
    }
    // NCRISC publishes even the first compact position only after all
    // four head bitmaps are stable. Its local word also handles empty rows.
    // Do not race NCRISC's final reset by polling its release semaphore.
    auto compact_sync=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        get_semaphore(SKV4_SEM_COMPACTION_READY));
    noc_semaphore_wait_min(compact_sync,1);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_COMPACT_HELP_B", 0);
#endif
    auto local_count=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_UNION_CONTROL))+worker;
    auto compact_selected=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        get_write_ptr(SKV4_CB_UNION_LAYOUT)+POS_OFF);
#if SKV4_LOCAL_MIDDLE
    auto source_ids=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_TOKEN_IDS));
    auto packed_ids=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_LOCAL_MIDDLE));
    uint32_t i=0;
    for(;;) {
        const uint32_t ready=*compact_sync;
        invalidate_l1_cache();
        const uint32_t limit=ready>N ? *local_count : ready;
        // Keep four address calculations independent, even with volatile L1.
        for(;i+4<=limit;i+=4) {
            const uint32_t a=compact_selected[i], b=compact_selected[i+1];
            const uint32_t c=compact_selected[i+2], d=compact_selected[i+3];
            const uint32_t x=source_ids[a], y=source_ids[b], z=source_ids[c], w=source_ids[d];
            packed_ids[i]=x; packed_ids[i+1]=y; packed_ids[i+2]=z; packed_ids[i+3]=w;
        }
        if(ready>N) {
            for(;i<limit;++i) packed_ids[i]=source_ids[compact_selected[i]];
            break;
        }
        // Leave up to three IDs for the next group. N+1 also covers empty input.
        noc_semaphore_wait_min(compact_sync,ready+1);
    }
    __sync_synchronize();
    noc_semaphore_wait_min(compact_sync,N+2);
    // A peer count read may overwrite the original count after notification.
    const uint32_t compact_count=i;
    const uint32_t compact_split=early_prefix_split(compact_count);
    notify(SKV4_SEM_EPOCH_JOIN,0);
#else
    const uint32_t compact_count=*local_count;
    const uint32_t compact_split=compact_count/2;
#endif
    const uint32_t compact_keys=get_write_ptr(SKV4_CB_PACKED_PREFIX),compact_out=get_write_ptr(SKV4_CB_UNION_RECORDS);
    copy_prefix_runs(compact_selected, 0, compact_split, compact_keys, compact_out);
    __sync_synchronize();
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_S15D_COMPACT_HELP_E", 0);
#endif
#if SKV4_LOCAL_MIDDLE
    // ACK the prefix only after seeing the immutable table. NCRISC may
    // consume this signal immediately, even if this DM has no live tile.
    noc_semaphore_wait_min(compact_sync,N+3);
    noc_semaphore_set(compact_sync,N+4);
    auto lengths=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_UNION_CONTROL));
    TileGather<true> gather;
    gather.compact_planes(lengths,lengths[SW]);
    gather.finish();
    noc_async_write_barrier();
#else
    noc_semaphore_set(compact_sync,2);
#endif
    if (!compact_pair) cb_pop_front(SKV4_CB_FRONTIER_VALUES,2);
    if (exports_indices) cb_pop_front(SKV4_CB_FRONTIER_INDICES,2);
}
"""
        )
    )
