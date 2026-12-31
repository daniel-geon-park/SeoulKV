"""Explicit fused S16/II phase bodies, never transformed rendered kernels."""

from seoulkv4._kernels.common.cb_layout import cpp_defines
from seoulkv4._kernels.common.semaphore_layout import cpp_defines as sem_defines
from seoulkv4._kernels.common.refinement_abi import refinement_defines, refinement_abi
from seoulkv4._kernels.stage16.fusion_abi import (
    FusionCB,
    FusionSemaphore,
    ATTENTION_DESTINATION,
    AttentionSemaphore,
    FRONTIER_PACKET_BYTES,
    STAGE2_TILES_PER_READER,
    STAGE2_UNION_MAX,
)
from seoulkv4._kernels.stage16.seoulkv4_stage16_matrix import native_helpers
from seoulkv4._kernels.codegen.compact_rows import GATHER, MIDDLE_PARTITION
from seoulkv4._kernels.codegen.refinement_planes import LOW_NIBBLE, RESIDUAL_ROWS
from seoulkv4._spec import MIDDLE_BLOCK_ROWS, TilePlan
from seoulkv4._kernels.codegen.plane_tiles import COMPACT_PLANE
from seoulkv4.config import STAGE16_PER_HEAD, STAGE16_PER_SHARD


def header(kind, *, local, id_bits, attention=False):
    writer_rt, _ = refinement_abi("writer", union=True, handoff=True)
    return (
        cpp_defines(FusionCB)
        + sem_defines(FusionSemaphore)
        + refinement_defines(kind, role="stage16", dynamic=True)
        + sem_defines(AttentionSemaphore)
        + ATTENTION_DESTINATION.cpp_defines("SKV4_ARG_FATT_RT", base=writer_rt.words)
        + f"#define SKV4_CODEGEN_FUSED_ATTENTION {int(attention)}\n"
        + f"#define SKV4_FUSED_LOCAL {local}\n#define SKV4_FUSED_ID_BITS {id_bits}\n"
        + f"#define SKV4_FUSED_LOCAL_M {STAGE16_PER_SHARD}\n"
        + f"#define SKV4_FUSED_M16 {STAGE16_PER_HEAD}\n"
        + f"#define SKV4_FUSED_LIST_BYTES {FRONTIER_PACKET_BYTES}\n"
        + f"#define SKV4_FUSED_UNION_MAX {STAGE2_UNION_MAX}\n"
        + f"#define SKV4_FUSED_STAGE2_SCORE_STRIDE {STAGE2_TILES_PER_READER * 32}\n"
    )


DATAFLOW = r"""
#include "api/dataflow/dataflow_api.h"
constexpr uint32_t LOCAL=SKV4_FUSED_LOCAL;
constexpr uint32_t PAD=(LOCAL+31)/32*32;
constexpr uint32_t QUARTER_CHUNKS=(PAD/32+3)/4;
constexpr uint32_t ID_BITS=SKV4_FUSED_ID_BITS;
constexpr uint32_t ID_MASK=(1u<<ID_BITS)-1;
constexpr uint32_t LIST_BYTES=SKV4_FUSED_LIST_BYTES;
constexpr uint32_t META_BYTES=(LOCAL+1)*4<=4096?4096:((LOCAL+1)*4+63)/64*64;
constexpr uint32_t PREFIX_KEYS=LOCAL<1024?LOCAL:1024;
constexpr uint32_t PREFIX_PAGES=(LOCAL+PREFIX_KEYS-1)/PREFIX_KEYS;
constexpr uint32_t MIDDLE_PAGES=PAD/16;
inline uint32_t sem(uint32_t id) { return get_semaphore(id); }
inline void await(uint32_t id, uint32_t count) {
    auto p=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem(id));
    noc_semaphore_wait(p,count); noc_semaphore_set(p,0);
}
"""

READER = r"""
// Only the source-shard owner consumes the four winning prefixes. Preserve
// first occurrence in (head, rank) order, including when notifications race.
inline uint32_t collect_union(
    uint32_t live, volatile tt_l1_ptr uint32_t* tokens, volatile tt_l1_ptr uint32_t* tags) {
    static_assert(LOCAL <= (1u << (32 - ID_BITS)));
    static_assert(LIST_BYTES >= SKV4_FUSED_LOCAL_M * sizeof(uint32_t));
    static_assert(SKV4_FUSED_UNION_MAX >= 4 * SKV4_FUSED_LOCAL_M);
    const uint32_t ranked_packet = get_write_ptr(SKV4_CB_WRITER_SCRATCH);
    // All middle-plane reads have finished. Borrow the high bit of this
    // private token-ID copy, reloaded from Stage 1.5 on every invocation.
    // The published word holds [shard-local position | token ID].
    constexpr uint32_t visited = 1u << 31;
    static_assert((ID_MASK & visited) == 0);
    uint32_t total = 0;
    for (uint32_t h = 0; h < 4; ++h) {
        auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem(SKV4_SEM_HEAD0_READY + h));
        noc_semaphore_wait_min(ready, 1);
        const uint32_t take = *ready - 1;  // Empty prefixes also signal.
        noc_semaphore_set(ready, 0);
#if SKV4_CODEGEN_LIVE_MASK != 15
        if (!(SKV4_CODEGEN_LIVE_MASK & (1u << h))) continue;
#endif
        if (!take) continue;
        const auto words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            ranked_packet + h * LIST_BYTES);
        // Fetch independent ranked positions before the dependent L1 loads.
        // A local TopK lists each position at most once within one head.
        uint32_t j = 0;
        for (; j + 4 <= take; j += 4) {
            uint32_t pos[4], ids[4];
            #pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) pos[k] = words[j + k] & 0xffffu;
            if (pos[0] >= live || pos[1] >= live || pos[2] >= live || pos[3] >= live) break;
            #pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) ids[k] = tokens[pos[k]];
            #pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t token = ids[k];
                if (token & visited) continue;
                tokens[pos[k]] = token | visited;
                tags[++total] = (pos[k] << ID_BITS) | token;
            }
        }
        // A short last group or a sentinel must not index beyond live.
        for (; j < take; ++j) {
            const uint32_t local = words[j] & 0xffffu;
            if (local >= live) continue;
            const uint32_t token = tokens[local];
            if (token & visited) continue;
            tokens[local] = token | visited;
            tags[++total] = (local << ID_BITS) | token;
        }
    }
    tags[0] = total;
    return total;
}

void kernel_main() {
    constexpr auto sq=TensorAccessorArgs<SKV4_ARG_RF_CT_ACCESSORS>();
    constexpr auto r2a=TensorAccessorArgs<sq.next_compile_time_args_offset()>();
    constexpr auto r4a=TensorAccessorArgs<r2a.next_compile_time_args_offset()>();
    constexpr auto cia=TensorAccessorArgs<r4a.next_compile_time_args_offset()>();
    constexpr auto s2=TensorAccessorArgs<cia.next_compile_time_args_offset()>();
    constexpr auto aq=TensorAccessorArgs<s2.next_compile_time_args_offset()>();
    constexpr auto kv=TensorAccessorArgs<aq.next_compile_time_args_offset()>();
    constexpr auto pa=TensorAccessorArgs<kv.next_compile_time_args_offset()>();
    constexpr auto ca=TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto ha=TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr auto ma=TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    constexpr uint32_t ROW = SKV4_PLANE;
    constexpr uint32_t FACE = 16 * ROW;
    constexpr uint32_t PAGE = 4 * FACE;
    using MiddleGather = PlaneGather<ROW, SKV4_MIDDLE_BLOCK_ROWS, ROW>;
    // Stage II only starts after the middle-cache join. Borrow its four
    // unused input pages without pushing any of them to the consumer.
    static_assert(MiddleGather::scratch_bytes <= 4 * PAGE);
    MiddleGather mid_rows(get_write_ptr(SKV4_CB_PACKED_CANDIDATES));
    ResidualRows<2 * SKV4_PLANE> low_rows;
    const auto r2 = TensorAccessor(r2a, get_arg_val<uint32_t>(SKV4_ARG_RF_RT_RESIDUAL2), MiddleGather::block_bytes);
    const auto r4=TensorAccessor(r4a,get_arg_val<uint32_t>(SKV4_ARG_RF_RT_RESIDUAL4),SKV4_PAGE4);
    const auto ids=TensorAccessor(cia,get_arg_val<uint32_t>(SKV4_ARG_RF_RT_CANDIDATES),LOCAL*16);
    const auto upper=TensorAccessor(pa,get_arg_val<uint32_t>(SKV4_ARG_RF_RT_PREFIX2),PREFIX_KEYS*ROW);
    const auto counts=TensorAccessor(ca,get_arg_val<uint32_t>(SKV4_ARG_RF_RT_INPUT_COUNTS),16);
    const auto middle=TensorAccessor(ma,get_arg_val<uint32_t>(SKV4_ARG_RF_RT_MIDDLE),FACE);
    const uint32_t slot=get_arg_val<uint32_t>(SKV4_ARG_RF_RT_SLOT);
    const uint32_t context=get_arg_val<uint32_t>(SKV4_ARG_RF_RT_CONTEXT);
    const uint32_t shard=get_arg_val<uint32_t>(SKV4_ARG_RF_RT_SHARD);
    const uint32_t part=get_arg_val<uint32_t>(SKV4_ARG_RF_RT_PART);
    const uint32_t root_x=get_arg_val<uint32_t>(SKV4_ARG_RF_RT_ROOT_X);
    const uint32_t root_y=get_arg_val<uint32_t>(SKV4_ARG_RF_RT_ROOT_Y);
    const uint32_t row_x=get_arg_val<uint32_t>(SKV4_ARG_RF_RT_ROW_START_X);
    cb_reserve_back(SKV4_CB_SOURCE_IDS,1);
    const uint32_t meta=get_write_ptr(SKV4_CB_SOURCE_IDS);
    noc_async_read(counts.get_noc_addr(slot),meta,16); noc_async_read_barrier();
    const uint32_t live=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta)[shard];
    if(live>LOCAL) __builtin_trap();
    const uint32_t skip=(shard*LOCAL*4)&63u;
    if(live) noc_async_read(ids.get_noc_addr(slot)+shard*LOCAL*4-skip,
                            meta+64,live*4+skip);
    noc_async_read_barrier(); cb_push_back(SKV4_CB_SOURCE_IDS,1);
    cb_reserve_back(SKV4_CB_LIVE_CONTROL,1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_LIVE_CONTROL))=live;
    cb_push_back(SKV4_CB_LIVE_CONTROL,1);
    auto tokens=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta+64+skip);
    const MiddlePartition tiles(live, part);
    const uint32_t first=tiles.first, count=tiles.count;
    const uint32_t hits = SKV4_LOCAL_MIDDLE ? tiles.cached : 0;
    if(count) cb_reserve_back(SKV4_CB_PACKED_MIDDLE,count);
    const uint32_t packed=get_write_ptr(SKV4_CB_PACKED_MIDDLE);
    for(uint32_t c=0;c<count;++c) {
        const uint32_t begin=(first+c)*32;
        const uint32_t rows = live-begin < 32 ? live-begin : 32;
        if(c>=hits) {
            uint32_t row = 0;
            const uint32_t base = slot * context;
            for (; row + 4 <= rows; row += 4) {
                const auto ids = tokens + begin + row;
                const uint32_t a = ids[0], b = ids[1], c = ids[2], d = ids[3];
                mid_rows.issue(r2, base+a, row);
                mid_rows.issue(r2, base+b, row+1);
                mid_rows.issue(r2, base+c, row+2);
                mid_rows.issue(r2, base+d, row+3);
            }
            for (; row < rows; ++row) {
                const uint32_t key = base + tokens[begin + row];
                mid_rows.issue(r2, key, row);
            }
        }
        for(uint32_t face=0;face<2;++face) {
            const uint32_t at=begin+face*16;
            const uint32_t valid=at<live?(live-at<16?live-at:16):0;
            const uint32_t dst=packed + c * PAGE + (2 * face + 1) * FACE;
#if SKV4_LOCAL_MIDDLE
            if(c<hits) noc_async_read(middle.get_noc_addr((slot*4+shard)*MIDDLE_PAGES+at/16),
                                      dst-FACE,FACE);
#endif
            if(valid) noc_async_read(upper.get_noc_addr((slot*4+shard)*PREFIX_PAGES+at/PREFIX_KEYS)
                                     +(at%PREFIX_KEYS)*ROW,dst,valid*ROW);
            if(valid<16) {
                // Both faces ignore these positions at selection. Avoid dummy
                // middle-plane GDDR reads and fill the two short suffixes in L1.
                const auto zeros = get_noc_addr(MEM_ZEROS_BASE);
                for (uint32_t off=valid*ROW; off<FACE; off+=MEM_ZEROS_SIZE) {
                    const uint32_t left = FACE-off;
                    const uint32_t bytes = left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE;
                    noc_async_read(zeros, dst+off, bytes);
                    noc_async_read(zeros, dst-FACE+off, bytes);
                }
            }
        }
        noc_async_read_barrier();
        if(c>=hits) mid_rows.finish(packed + c * PAGE, rows);
        cb_push_back(SKV4_CB_PACKED_MIDDLE,1);
    }
    for(uint32_t face=hits*2;face<count*2;++face)
        noc_async_write(packed+face*2*FACE,
            middle.get_noc_addr((slot*4+shard)*MIDDLE_PAGES+first*2+face),FACE);
    noc_async_write_barrier();
    // Reserve the same single-page destination everywhere before reporting
    // that our last middle-plane write has completed.
    cb_reserve_back(SKV4_CB_UNION_META, 1);
    const uint32_t union_addr = get_write_ptr(SKV4_CB_UNION_META);
    auto tags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(union_addr);
    noc_semaphore_inc(get_noc_addr(root_x, root_y, sem(SKV4_SEM_MIDDLE_COUNT)), 1);
    noc_async_atomic_barrier();
    if (part == 0) {
        await(SKV4_SEM_MIDDLE_COUNT, 4);
        const uint32_t n = collect_union(live, tokens, tags);
        __sync_synchronize();
        // Non-loopback multicast excludes this reader. Even an empty shard
        // must replace the previous count and wake the other three readers.
        const uint32_t x0 = noc_index == 0 ? row_x : row_x + 3;
        const uint32_t x1 = noc_index == 0 ? row_x + 3 : row_x;
        const uint32_t flag = sem(SKV4_SEM_UNION_READY);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag), 1);
        const uint64_t dst = get_noc_multicast_addr(x0, root_y, x1, root_y, union_addr);
        const uint64_t done = get_noc_multicast_addr(x0, root_y, x1, root_y, flag);
        noc_async_write_multicast(union_addr, dst, (n + 1) * 4, 3);
        // Like TT-Metal's matmul multicast sender, order the two FIFOs on
        // Blackhole before signaling over the SAME NoC, static VC and route.
        noc_async_writes_flushed();
        noc_semaphore_set_multicast(flag, done, 3);
    } else {
        await(SKV4_SEM_UNION_READY, 1);
    }
    const uint32_t total = tags[0];
    // Only visit this reader's stripes. The writer reassembles score tiles
    // in this same order before the unchanged local TopK.
    for (uint32_t begin = part * 32; begin < total; begin += 4 * 32) {
        const uint32_t rows = total - begin < 32 ? total - begin : 32;
        cb_reserve_back(SKV4_CB_PACKED_CANDIDATES, 2);
        const uint32_t tile = get_write_ptr(SKV4_CB_PACKED_CANDIDATES);
        auto fetch_low = [&](uint32_t row, uint32_t tag) {
            const uint32_t key = slot * context + (tag & ID_MASK);
            const uint64_t low = r4.get_noc_addr(key / SKV4_ROWS4) + key % SKV4_ROWS4 * (2 * SKV4_PLANE);
            low_rows.issue(low, row, tile + PAGE);
        };
        uint32_t low_row = 0;
        for (; low_row + 4 <= rows; low_row += 4) {
            const auto words = tags + 1 + begin + low_row;
            const uint32_t a = words[0], b = words[1], c = words[2], d = words[3];
            fetch_low(low_row, a);
            fetch_low(low_row+1, b);
            fetch_low(low_row+2, c);
            fetch_low(low_row+3, d);
        }
        for (; low_row < rows; ++low_row)
            fetch_low(low_row, tags[1+begin+low_row]);
        // The upper half of a full UInt32 tile holds the four live rows.
        // Even at D128 the first page holds both faces at their native stride.
        // The unused bottom half can overlap the adjacent low input page.
        static_assert(PAGE >= 2048 && PAGE * 2 >= 4096);
        const auto cache = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(
            get_read_ptr(SKV4_CB_PARTIAL_CACHE));
        auto dest = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
        #pragma GCC unroll 4
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t pos = tags[1 + begin + row] >> ID_BITS;
            const uint32_t src = (pos >> 4) * 64 + (pos & 15);
            const uint32_t dst = (row >> 4) * 256 + (row & 15);
            const uint32_t a = cache[src], b = cache[src + 16];
            const uint32_t c = cache[src + 32], d = cache[src + 48];
            dest[dst] = a; dest[dst + 16] = b;
            dest[dst + 32] = c; dest[dst + 48] = d;
        }
        noc_async_read_barrier();
        low_rows.finish(tile + PAGE, rows);
        cb_push_back(SKV4_CB_PACKED_CANDIDATES, 2);
        cb_reserve_back(SKV4_CB_LIVE_CONTROL, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_LIVE_CONTROL)) = rows;
        cb_push_back(SKV4_CB_LIVE_CONTROL, 1);
    }
    if (part == 0) {
        noc_async_write_barrier();
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem(SKV4_SEM_UNION_READY)), 0);
    }
    cb_push_back(SKV4_CB_UNION_META, 1);
    for(uint32_t message=0;message<2;++message) {
        const uint32_t value=message?total:0;
        cb_reserve_back(SKV4_CB_LIVE_CONTROL,1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_LIVE_CONTROL))=value;
        cb_push_back(SKV4_CB_LIVE_CONTROL,1);
    }
}
"""

COMPUTE_HEADERS = r"""
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/topk_xl.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_common.hpp"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
"""

TOPK = r"""
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Retain the exact BF16-only rebuild, including tie permutations.
// Its UInt32 index lane can carry the complete ordered score and row.
inline void zip_stage2_ranks() {
    using namespace sfpi;
    #pragma GCC unroll 4
    for (uint32_t i = 0; i < 16; ++i) {
        const vUInt word = dst_reg[i].mode<sfpi::DataLayout::U32>();
        const vUInt id = shft(word & 0x03c0u,-6) | shft(word & 15u,4)
            | shft(word & 0x0400u,-2);
        const vUInt key = word ^ (0x80000000u | (vUInt(0u) - shft(word, -31)));
        dst_reg[32+i].mode<sfpi::DataLayout::U32>() = (key & 0xffff0000u) | id;
        dst_reg[i].mode<sfpi::DataLayout::U32>() = word & 0xffff0000u;
    }
}
// Decode only after the native sort so BF16 ties behave exactly as before.
inline void remap_sorted_lanes() {
    using namespace sfpi;
    #pragma GCC unroll 4
    for (uint32_t i = 0; i < 32; ++i) {
        vUInt w = dst_reg[i].mode<sfpi::DataLayout::U32>();
        vUInt decoded = shft(w & 0x03c0u,-6) | shft(w & 15u,4)
            | shft(w & 0x0400u,-2) | shft(w & 16u,5) | shft(w & 0x0800u,-1);
        dst_reg[i].mode<sfpi::DataLayout::U32>() = (w & 0xffff0000u) | decoded;
    }
}
}
#endif
template<uint32_t K, bool SEPARATE>
void sort_half(uint32_t input, uint32_t output, uint32_t count, bool second) {
    tile_regs_acquire(); topk_xl_copy_tile_init(input);
    topk_xl_copy_tile<K>(input,0,0,count);
    topk_xl_add_lsb_indices_init();
    if constexpr(SEPARATE) topk_xl_add_lsb_indices<K,0>(0);
    else { if(second) topk_xl_add_lsb_indices<K,1>(0); else topk_xl_add_lsb_indices<K,0>(0); }
    topk_xl_init<K,true>(); topk_xl_local_sort<K>(0,false);
    if constexpr(SEPARATE) {
        static_assert(K == 512);
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,
            zip_stage2_ranks,0,VectorMode::None));
        topk_xl_init<K,false>(); topk_xl_rebuild<K,false>(0,false);
    } else {
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,
            remap_sorted_lanes,0,VectorMode::None));
    }
    tile_regs_commit(); cb_reserve_back(output,1); tile_regs_wait();
    pack_reconfig_data_format(output); pack_tile(SEPARATE?1:0,output);
    cb_push_back(output,1); tile_regs_release(); cb_pop_front(input,1);
}
"""

HEAD_ROW_PACK = r"""
inline void init_head_row_pack(uint32_t row_elements) {
    pack_untilize_dest_init<1, 1, false, 32, false, false>(SKV4_CB_HEAD_SCORE_ROWS);
    PACK({
        // Each head gets a contiguous BF16 row, at this phase's row pitch.
        const uint32_t stride = row_elements / 8;  // units of 16 bytes
        TT_SETDMAREG(0, LOWER_HALFWORD(stride), 0, LO_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
        TT_SETDMAREG(0, UPPER_HALFWORD(stride), 0, HI_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
        TTI_WRCFG(p_gpr_pack::OUTPUT_ADDR_OFFSET, 0, SCRATCH_SEC2_val_ADDR32);
        TTI_NOP;
    });
}
"""

COMPUTE = HEAD_ROW_PACK + r"""
void kernel_main() {
    compute_kernel_hw_startup(SKV4_CB_PACKED_MIDDLE,SKV4_CB_MATRIX_QUERY,SKV4_CB_DECODE_SCRATCH);
    // Both row packs consume live FP32 DEST tiles. Choose their layout before
    // the first score, independently of the preceding program on this core.
    MATH((llk_math_reconfig_remap(true)));
    const uint32_t part=get_arg_val<uint32_t>(SKV4_ARG_RF_COMPUTE_RT_PART);
    cb_wait_front(SKV4_CB_LIVE_CONTROL,1);
    const uint32_t live=ckernel::read_tile_value(SKV4_CB_LIVE_CONTROL,0,0);
    cb_pop_front(SKV4_CB_LIVE_CONTROL,1);
    const uint32_t chunks=(live+31)/32;
    const uint32_t count=chunks/4+(part<chunks%4);
    cb_wait_front(SKV4_CB_MATRIX_QUERY,SKV4_TILES); MATH(SFPU_UNARY_INIT(unused));
    constexpr uint32_t quarter_chunks=(SKV4_FUSED_LOCAL+127)/128;
    const uint32_t first=part*(chunks/4)+(part<chunks%4?part:chunks%4);
    cb_reserve_back(SKV4_CB_PARTIAL_CACHE, 4 * quarter_chunks);
    cb_reserve_back(SKV4_CB_HEAD_SCORE_ROWS,1);
    for(uint32_t c=0;c<count;++c) {
        cb_wait_front(SKV4_CB_PACKED_MIDDLE,c+1);
        copy_tile_to_dst_init_short_with_dt(SKV4_CB_DECODE_SCRATCH,SKV4_CB_PACKED_MIDDLE);
        pack_reconfig_data_format(SKV4_CB_DECODE_SCRATCH);
        expand_high<SKV4_CB_PACKED_MIDDLE, SKV4_CB_DECODE_SCRATCH>(c);
        reconfig_data_format<SrcOrder::Reverse>(SKV4_CB_MATRIX_QUERY,SKV4_CB_DECODE_SCRATCH);
        matmul_init(SKV4_CB_MATRIX_QUERY,SKV4_CB_DECODE_SCRATCH,1);
        cb_wait_front(SKV4_CB_DECODE_SCRATCH,SKV4_TILES);
        tile_regs_acquire();
        if(c==0) {
            MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,s16_clear_score,0,VectorMode::None));
            reconfig_data_format<SrcOrder::Reverse>(SKV4_CB_MATRIX_QUERY,SKV4_CB_DECODE_SCRATCH);
        }
        for(uint32_t k=0;k<SKV4_TILES;++k) matmul_tiles(SKV4_CB_MATRIX_QUERY,SKV4_CB_DECODE_SCRATCH,k,k,0);
        tile_regs_commit(); tile_regs_wait();
        pack_reconfig_data_format(SKV4_CB_PARTIAL_CACHE);
        pack_init(SKV4_CB_PARTIAL_CACHE);
        pack_tile<true>(0, SKV4_CB_PARTIAL_CACHE, first + c);
        init_head_row_pack(quarter_chunks * 32);
        pack_untilize_dest<1, 1>(SKV4_CB_HEAD_SCORE_ROWS, 1, c, 0);
        pack_untilize_uninit(SKV4_CB_HEAD_SCORE_ROWS);
        pack_init(SKV4_CB_DECODE_SCRATCH);
        tile_regs_release(); cb_pop_front(SKV4_CB_DECODE_SCRATCH,SKV4_TILES);
    }
    cb_push_back(SKV4_CB_HEAD_SCORE_ROWS,1);
    cb_push_back(SKV4_CB_PARTIAL_CACHE, 4 * quarter_chunks);
    if(count) cb_pop_front(SKV4_CB_PACKED_MIDDLE,count);
    cb_pop_front(SKV4_CB_MATRIX_QUERY,SKV4_TILES);
    cb_wait_front(SKV4_CB_SELECTOR_INPUT,1);
    sort_half<1024,false>(SKV4_CB_SELECTOR_INPUT,SKV4_CB_STAGE16_FRONTIER,live<1024?live:1024,false);
    if(live>1024) {
        cb_wait_front(SKV4_CB_TOPK_SECOND_INPUT,1);
        sort_half<1024,false>(SKV4_CB_TOPK_SECOND_INPUT,SKV4_CB_STAGE16_FRONTIER,live-1024,true);
    }
    // Operation-specific transition; do not run hardware startup again.
    uint32_t output_chunk = 0;
    cb_reserve_back(SKV4_CB_HEAD_SCORE_ROWS,1);
    cb_wait_front(SKV4_CB_STAGE2_QUERY,SKV4_TILES); MATH(SFPU_UNARY_INIT(unused));
    for(;;) {
        cb_wait_front(SKV4_CB_LIVE_CONTROL,1);
        const uint32_t n=ckernel::read_tile_value(SKV4_CB_LIVE_CONTROL,0,0);
        cb_pop_front(SKV4_CB_LIVE_CONTROL,1);
        if(n==0) break;
        cb_wait_front(SKV4_CB_PACKED_CANDIDATES,2);
        copy_tile_to_dst_init_short_with_dt(SKV4_CB_COPY_WITNESS,SKV4_CB_PACKED_CANDIDATES);
        pack_reconfig_data_format(SKV4_CB_DECODED_KEYS);
        expand_low();
        cb_wait_front(SKV4_CB_DECODED_KEYS,SKV4_TILES);
        tile_regs_acquire();
        copy_tile_to_dst_init_short_with_dt(SKV4_CB_DECODED_KEYS, SKV4_CB_PACKED_CANDIDATES);
        copy_tile(SKV4_CB_PACKED_CANDIDATES, 0, 0);
        reconfig_full_operand<SrcOrder::Reverse>(SKV4_CB_STAGE2_QUERY,SKV4_CB_DECODED_KEYS);
        matmul_init(SKV4_CB_STAGE2_QUERY,SKV4_CB_DECODED_KEYS,1);
        for(uint32_t k=0;k<SKV4_TILES;++k)
            matmul_tiles(SKV4_CB_STAGE2_QUERY,SKV4_CB_DECODED_KEYS,k,k,0);
        tile_regs_commit(); tile_regs_wait();
        init_head_row_pack(SKV4_FUSED_STAGE2_SCORE_STRIDE);
        pack_untilize_dest<1, 1>(SKV4_CB_HEAD_SCORE_ROWS, 1, output_chunk, 0);
        ++output_chunk;
        pack_untilize_uninit(SKV4_CB_HEAD_SCORE_ROWS);
        pack_init(SKV4_CB_DECODED_KEYS);
        tile_regs_release();
        cb_pop_front(SKV4_CB_DECODED_KEYS,SKV4_TILES); cb_pop_front(SKV4_CB_PACKED_CANDIDATES,2);
    }
    cb_push_back(SKV4_CB_HEAD_SCORE_ROWS,1);
    cb_pop_front(SKV4_CB_STAGE2_QUERY,SKV4_TILES);
    cb_wait_front(SKV4_CB_LIVE_CONTROL,1);
    const uint32_t total=ckernel::read_tile_value(SKV4_CB_LIVE_CONTROL,0,0);
    cb_pop_front(SKV4_CB_LIVE_CONTROL,1);
    cb_wait_front(SKV4_CB_SELECTOR_INPUT,1);
    sort_half<512,true>(SKV4_CB_SELECTOR_INPUT,SKV4_CB_STAGE2_FRONTIER,total<512?total:512,false);
    if(total>512) {
        cb_wait_front(SKV4_CB_TOPK_SECOND_INPUT,1);
        sort_half<512,true>(SKV4_CB_TOPK_SECOND_INPUT,SKV4_CB_STAGE2_FRONTIER,total-512,false);
    }
}
"""


def compute(*, local, id_bits, head_dim=256):
    return (
        TilePlan(head_dim).defines()
        + header("compute", local=local, id_bits=id_bits)
        + COMPUTE_HEADERS
        + COMPACT_PLANE
        + "#define SKV4_CODEGEN_CONSTANT_LEVELS 0\n"
        + native_helpers()
        + LOW_NIBBLE
        + TOPK
        + COMPUTE
    )


def reader(*, local, id_bits, head_dim=256, retained_dram=False, local_middle=False, live_mask=15):
    from seoulkv4._spec import kernel_layout

    return (
        kernel_layout(head_dim)
        + f"#define SKV4_MIDDLE_BLOCK_ROWS {MIDDLE_BLOCK_ROWS}\n"
        + f"#define SKV4_LOCAL_MIDDLE {int(local_middle)}\n"
        + f"#define SKV4_CODEGEN_LIVE_MASK {live_mask}\n"
        + f"#define SKV4_RETAINED_DRAM {int(retained_dram)}\n"
        + header("reader", local=local, id_bits=id_bits)
        + DATAFLOW
        + GATHER
        + MIDDLE_PARTITION
        + RESIDUAL_ROWS
        + READER
    )


WRITER_FRONTIERS = r"""
inline uint16_t ordered(uint16_t v) { return v&0x8000u?uint16_t(~v):uint16_t(v^0x8000u); }
void kernel_main() {
    constexpr bool DEBUG=get_compile_time_arg_val(SKV4_ARG_RF_CT_DEBUG)!=0;
    constexpr auto oa=TensorAccessorArgs<SKV4_ARG_RF_CT_ACCESSORS>();
    constexpr auto kv=TensorAccessorArgs<oa.next_compile_time_args_offset()>();
    constexpr auto da=TensorAccessorArgs<kv.next_compile_time_args_offset()>();
    constexpr auto ds=TensorAccessorArgs<da.next_compile_time_args_offset()>();
    constexpr auto sq=TensorAccessorArgs<ds.next_compile_time_args_offset()>();
    constexpr auto qa=TensorAccessorArgs<sq.next_compile_time_args_offset()>();
    constexpr auto ha=TensorAccessorArgs<qa.next_compile_time_args_offset()>();
    const auto q=TensorAccessor(qa,get_arg_val<uint32_t>(SKV4_ARG_RF_RT_UNION_QUERY),2048);
    const auto handoff=TensorAccessor(ha,get_arg_val<uint32_t>(SKV4_ARG_RF_RT_HANDOFF),META_BYTES);
    const auto debug=TensorAccessor(da,get_arg_val<uint32_t>(SKV4_ARG_RF_RT_DEBUG_INDICES),512);
    const uint32_t slot=get_arg_val<uint32_t>(SKV4_ARG_RF_RT_SLOT);
    const uint32_t shard=get_arg_val<uint32_t>(SKV4_ARG_RF_RT_SHARD);
    const uint32_t part=get_arg_val<uint32_t>(SKV4_ARG_RF_RT_PART);
    const uint32_t row_x=get_arg_val<uint32_t>(SKV4_ARG_RF_RT_ROW_START_X);
    const uint32_t row_y=get_arg_val<uint32_t>(SKV4_ARG_RF_RT_ROW_START_Y);
    uint32_t hx[4],hy[4];
    for(uint32_t h=0;h<4;++h) {
        hx[h]=get_arg_val<uint32_t>(SKV4_ARG_RF_RT_HEAD_PEERS+2*h);
        hy[h]=get_arg_val<uint32_t>(SKV4_ARG_RF_RT_HEAD_PEERS_Y+2*h);
    }
    cb_reserve_back(SKV4_CB_MATRIX_QUERY,SKV4_TILES);
    for(uint32_t t=0;t<SKV4_TILES;++t) {
        const uint64_t src=q.get_noc_addr(slot*16+t);
        const uint32_t dst=get_write_ptr(SKV4_CB_MATRIX_QUERY)+t*256;
        noc_async_read(src,dst,128);
        noc_async_read(src+512,dst+128,128);
    }
    noc_async_read_barrier(); cb_push_back(SKV4_CB_MATRIX_QUERY,SKV4_TILES);
    cb_wait_front(SKV4_CB_SOURCE_IDS,1);
    auto meta=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_SOURCE_IDS));
    const uint32_t live=meta[shard],chunks=(live+31)/32;
    const uint32_t first=part*(chunks/4)+(part<chunks%4?part:chunks%4);
    const uint32_t count=chunks/4+(part<chunks%4);
    const uint32_t scratch=get_write_ptr(SKV4_CB_WRITER_SCRATCH);
    const uint32_t final_ids = scratch + 4 * LIST_BYTES;
    cb_wait_front(SKV4_CB_HEAD_SCORE_ROWS,1);
    const uint32_t staged = get_read_ptr(SKV4_CB_HEAD_SCORE_ROWS);
    cb_reserve_back(SKV4_CB_SELECTOR_INPUT,1);
    const uint32_t row=get_write_ptr(SKV4_CB_SELECTOR_INPUT);
    if(count) for(uint32_t h=0;h<4;++h)
        noc_async_write(staged+h*QUARTER_CHUNKS*64,get_noc_addr(row_x+h,row_y,row+first*64),count*64);
    noc_async_write_barrier();
    cb_pop_front(SKV4_CB_HEAD_SCORE_ROWS,1);
    for(uint32_t h=0;h<4;++h)
        noc_semaphore_inc(get_noc_addr(row_x+h,row_y,sem(SKV4_SEM_STAGE16_SCORES_READY)),1);
    noc_async_atomic_barrier(); await(SKV4_SEM_STAGE16_SCORES_READY,4);
    // TopK-XL fills the unloaded suffix with -infinity. Copy only the live
    // second half. Both CBs have one fixed page on each of the four peers.
    if(live>1024) {
        cb_reserve_back(SKV4_CB_TOPK_SECOND_INPUT,1);
        noc_async_read(get_noc_addr(row+2048),get_write_ptr(SKV4_CB_TOPK_SECOND_INPUT),(live-1024)*2);
        noc_async_read_barrier();
        cb_push_back(SKV4_CB_TOPK_SECOND_INPUT,1);
    }
    cb_push_back(SKV4_CB_SELECTOR_INPUT,1);
    // Overlap the FP32 multicast with local TopK. The write barrier
    // before STAGE16_FRONTIERS_READY also fences these disjoint slices.
    // Each union reader waits for the four downstream head decisions.
    cb_wait_front(SKV4_CB_PARTIAL_CACHE, 4 * QUARTER_CHUNKS);
    if (count) {
        // Disjoint quarters of one fixed local array. The source already
        // owns its slice. Share it with the other readers on the shard row.
        const uint32_t src = get_read_ptr(SKV4_CB_PARTIAL_CACHE) + first * 512;
        const uint32_t x0 = noc_index == 0 ? row_x : row_x + 3;
        const uint32_t x1 = noc_index == 0 ? row_x + 3 : row_x;
        const auto dst = get_noc_multicast_addr(x0, row_y, x1, row_y, src);
        noc_async_write_multicast(src, dst, count * 512, 3);
    }
    // Early II query copy is independent of the integer local TopK.
    cb_reserve_back(SKV4_CB_STAGE2_QUERY,SKV4_TILES);
    // The saved accumulator already contains the first eight-tile operand.
    for (uint32_t t=0; t<SKV4_TILES; ++t) {
        const uint64_t src=q.get_noc_addr(slot*16+8+t);
        const uint32_t dst=get_write_ptr(SKV4_CB_STAGE2_QUERY)+t*256;
        noc_async_read(src,dst,128);
        noc_async_read(src+512,dst+128,128);
    }
    noc_async_read_barrier(); cb_push_back(SKV4_CB_STAGE2_QUERY,SKV4_TILES);
    const uint32_t halves=live>1024?2:1;
    cb_wait_front(SKV4_CB_STAGE16_FRONTIER,halves);
    auto ranked=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_STAGE16_FRONTIER));
    auto packet=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    if(halves==1) {
        // One sorted tile. Walk the native 64-rank columns without the
        // two-list cursor dependency. Keep a fixed packet for short shards.
        const uint32_t valid=live<SKV4_FUSED_LOCAL_M?live:SKV4_FUSED_LOCAL_M;
        #pragma GCC unroll 4
        for(uint32_t rank=0;rank<valid;++rank) {
            const uint32_t w=ranked[(rank>>6)+((rank&63u)<<4)];
            packet[rank]=w;
        }
        for(uint32_t rank=valid;rank<SKV4_FUSED_LOCAL_M;++rank)
            packet[rank]=0xff80ffffu;
    } else {
        // Both lists have live elements and the first can supply all ranks.
        static_assert(SKV4_FUSED_LOCAL_M<=1024);
        uint32_t i0=0,i1=0;
        for(uint32_t rank=0;rank<SKV4_FUSED_LOCAL_M;++rank) {
            const uint32_t w0=ranked[(i0>>6)+((i0&63u)<<4)];
            const uint32_t w1=i1<live-1024?
                ranked[1024+(i1>>6)+((i1&63u)<<4)]:0xff800000u;
            const bool take=ordered(w1>>16)>ordered(w0>>16);
            const uint32_t w=take?w1:w0;
            if(take) ++i1; else ++i0;
            packet[rank]=w;
        }
    }
    cb_pop_front(SKV4_CB_STAGE16_FRONTIER,halves);
    __sync_synchronize();
    const uint32_t merge=get_write_ptr(SKV4_CB_STAGE16_MERGE);
    // Send each local packet to its head merger and stage a copy at the
    // source-shard owner at the same time. Its own packet occupies slot 0.
    // HEAD*_READY is downstream of this barrier, including the remote copy.
    noc_async_write(scratch, get_noc_addr(hx[part], hy[part], merge + shard * LIST_BYTES), LIST_BYTES);
    if (part != 0)
        noc_async_write(scratch, get_noc_addr(row_x, row_y, scratch + part * LIST_BYTES), LIST_BYTES);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(hx[part],hy[part],sem(SKV4_SEM_STAGE16_FRONTIERS_READY)),1);
    noc_async_atomic_barrier();
    if(part==0) {
        await(SKV4_SEM_STAGE16_FRONTIERS_READY,4);
        auto pages=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(merge);
"""

# The offline oracle runs this same four-way selection fragment.
PREFIX_LENGTHS = r"""        // Up to step-1 earlier ranks in each list can precede the
        // best of these four pivots. Since 4*(step-1) < remaining,
        // its entire prefix belongs to the result. Ties favor low shard.
        static_assert(SKV4_FUSED_M16 <= SKV4_FUSED_LOCAL_M);
        uint32_t lengths[4] = {};
        for (uint32_t remaining = SKV4_FUSED_M16; remaining;) {
            const uint32_t step = (remaining + 3) >> 2;
            const auto pivot = pages + step - 1;
            uint32_t scores[4];
            #pragma GCC unroll 4
            for (uint32_t s = 0; s < 4; ++s)
                scores[s] = pivot[s * SKV4_FUSED_LOCAL_M + lengths[s]];
            #pragma GCC unroll 4
            for (uint32_t s = 0; s < 4; ++s) {
                const uint32_t word = scores[s];
                scores[s] = (word ^ (0x80000000u | (0u - (word >> 31)))) >> 16;
            }
            if (scores[0] >= scores[1]) {
                if (scores[0] >= scores[2] && scores[0] >= scores[3]) lengths[0] += step;
                else if (scores[2] >= scores[3]) lengths[2] += step;
                else lengths[3] += step;
            } else {
                if (scores[1] >= scores[2] && scores[1] >= scores[3]) lengths[1] += step;
                else if (scores[2] >= scores[3]) lengths[2] += step;
                else lengths[3] += step;
            }
            remaining -= step;
        }
"""

WRITER_UNION = r"""        // One prefix length per source shard. The owner handles all four heads.
        for (uint32_t s = 0; s < 4; ++s)
            noc_semaphore_inc(get_noc_addr(hx[s], hy[s], sem(SKV4_SEM_HEAD0_READY + shard)), lengths[s] + 1);
        noc_async_atomic_barrier();
    }
    cb_pop_front(SKV4_CB_SOURCE_IDS,1);
    cb_wait_front(SKV4_CB_UNION_META,1);
    auto tags=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_UNION_META));
    const uint32_t total=tags[0],nchunks=(total+31)/32;
    const uint32_t own_chunks=nchunks/4+(part<nchunks%4);
    cb_wait_front(SKV4_CB_HEAD_SCORE_ROWS,1);
    const uint32_t stage2_rows = get_read_ptr(SKV4_CB_HEAD_SCORE_ROWS);
    cb_reserve_back(SKV4_CB_SELECTOR_INPUT,1);
    const uint32_t score_page=get_write_ptr(SKV4_CB_SELECTOR_INPUT);
    // TopK-XL receives the exact live count for each half.
    for(uint32_t h=0;h<4;++h) for(uint32_t c=0;c<own_chunks;++c)
        noc_async_write(stage2_rows+(h*SKV4_FUSED_STAGE2_SCORE_STRIDE+c*32)*2,
            get_noc_addr(row_x+h,row_y,score_page+(c*4+part)*64),64);
    noc_async_write_barrier();
    cb_pop_front(SKV4_CB_HEAD_SCORE_ROWS,1);
    for(uint32_t h=0;h<4;++h)
        noc_semaphore_inc(get_noc_addr(row_x+h,row_y,sem(SKV4_SEM_STAGE2_SCORES_READY)),1);
    noc_async_atomic_barrier(); await(SKV4_SEM_STAGE2_SCORES_READY,4);
    if(total>512) {
        cb_reserve_back(SKV4_CB_TOPK_SECOND_INPUT,1);
        noc_async_read(get_noc_addr(score_page+1024),get_write_ptr(SKV4_CB_TOPK_SECOND_INPUT),(total-512)*2);
        noc_async_read_barrier();
        cb_push_back(SKV4_CB_TOPK_SECOND_INPUT,1);
    }
    cb_push_back(SKV4_CB_SELECTOR_INPUT,1);
    cb_pop_front(SKV4_CB_PARTIAL_CACHE, 4 * QUARTER_CHUNKS);
    cb_wait_front(SKV4_CB_STAGE2_FRONTIER,total>512?2:1);
    auto indices=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_STAGE2_FRONTIER));
    // Diagnostic only: carry the original pre-TopK BF16 score independently
    // in the unused upper half of each local key. Never use it to rank.
    auto raw=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(score_page);
    auto cursor_key = [&](uint32_t key, uint32_t rank) {
        if constexpr(DEBUG) return key;
        return (key << 16) | (0xffffu - (shard * 200 + 2 * rank));
    };
    if (total <= 512) {
        const uint32_t live_ranks = total < 100 ? total : 100;
        #pragma GCC unroll 4
        for (uint32_t rank = 0; rank < live_ranks; ++rank) {
            const uint32_t entry = indices[(rank >> 5) + ((rank & 31u) << 4)];
            packet[2*rank] = cursor_key(entry >> 16, rank);
            if constexpr(DEBUG) packet[2*rank] |= uint32_t(raw[entry & 0xffffu]) << 16;
            packet[2*rank+1] = tags[1 + (entry & 0xffffu)] & ID_MASK;
        }
        for (uint32_t rank = live_ranks; rank < 100; ++rank) {
            packet[2*rank] = cursor_key(ordered(0xff80u), rank);
            packet[2*rank+1] = 0xffffffffu;
        }
    } else {
        uint32_t c0 = 0, c1 = 0;
        for (uint32_t rank = 0; rank < 100; ++rank) {
            const uint32_t w0 = indices[(c0>>5)+((c0&31u)<<4)];
            const uint32_t w1 = indices[1024+(c1>>5)+((c1&31u)<<4)];
            const bool second = c1 < total - 512 && (w1 >> 16) > (w0 >> 16);
            const uint32_t pos = second ? 512 + (w1 & 0xffffu) : (w0 & 0xffffu);
            if (second) ++c1; else ++c0;
            packet[2*rank] = cursor_key((second ? w1 : w0) >> 16, rank);
            if constexpr(DEBUG) packet[2*rank] |= uint32_t(raw[pos]) << 16;
            packet[2*rank+1] = tags[1+pos] & ID_MASK;
        }
    }
    cb_pop_front(SKV4_CB_STAGE2_FRONTIER,total>512?2:1);
    const uint32_t receive=get_write_ptr(SKV4_CB_STAGE2_EXCHANGE);
    __sync_synchronize();
    noc_async_write(scratch,get_noc_addr(hx[part],hy[part],receive+shard*800),800);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(hx[part],hy[part],sem(SKV4_SEM_STAGE2_FRONTIERS_READY)),1);
    noc_async_atomic_barrier();
    if(part==0) {
        await(SKV4_SEM_STAGE2_FRONTIERS_READY,4);
        auto p=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(receive);"""

# Keep the exact packet builder available to standalone C++ tests.
FINAL_MERGE = r"""
        // A larger key wins. With equal BF16 keys the smaller shard wins.
        // Each shard owns 200 consecutive words, so the inverted word
        // offset breaks ties and also identifies the cursor to advance.
        auto ranked_cursor = [&](uint32_t pos) {
            if constexpr(DEBUG) return (p[pos] << 16) | (pos ^ 0xffffu);
            return uint32_t(p[pos]);
        };
        uint32_t a = ranked_cursor(0), b = ranked_cursor(200);
        uint32_t c = ranked_cursor(400), d = ranked_cursor(600);
        if (b > a) { const uint32_t tmp = a; a = b; b = tmp; }
        if (d > c) { const uint32_t tmp = c; c = d; d = tmp; }
        uint32_t mismatches=0;
        auto final=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(final_ids);
        // One head packet, 128 ID slots followed by 128 BF16 scores.
        auto logits=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(final_ids+512);
        for(uint32_t j=100;j<128;++j) { final[j]=0xffffffffu; logits[j]=0xff80u; }
        if constexpr(DEBUG) final[100]=total;
        // Feed the next key to the comparison while storing this result.
        auto emit = [&](uint32_t rank, uint32_t best, uint32_t pos) {
            final[rank] = p[pos+1];
            const uint32_t key = best >> 16;
            const uint32_t mask = 0x8000u | ((key >> 15) - 1u);
            logits[rank] = uint16_t(key ^ mask);
            if constexpr(DEBUG) mismatches += logits[rank] != (p[pos] >> 16);
        };
        for (uint32_t rank=0; rank<99; ++rank) {
            const uint32_t best = c > a ? c : a;
            const uint32_t pos = (~best) & 0xffffu;
            const uint32_t next = ranked_cursor(pos + 2);
            emit(rank, best, pos);
            if (c > a) {
                c = next > d ? next : d;
                d = next < d ? next : d;
            } else {
                a = next > b ? next : b;
                b = next < b ? next : b;
            }
        }
        // The last valid cursor has no successor in this shard.
        const uint32_t last = c > a ? c : a;
        emit(99, last, (~last) & 0xffffu);
        if constexpr(DEBUG) final[101]=mismatches;"""

WRITER_HANDOFF = r"""
        __sync_synchronize();
        noc_async_write(final_ids,handoff.get_noc_addr(slot*4+shard),768);
        if constexpr(DEBUG) {
            noc_async_write(final_ids,debug.get_noc_addr(slot*4+shard),512);
        }
        noc_async_write_barrier();
#if SKV4_CODEGEN_FUSED_ATTENTION
        // One complete head result, never per-ID messages. Both groups use
        // the SAME program-wide TENSIX semaphore base/offset.
        noc_semaphore_inc(get_noc_addr(
            get_arg_val<uint32_t>(SKV4_ARG_FATT_RT_ATTENTION_X),
            get_arg_val<uint32_t>(SKV4_ARG_FATT_RT_ATTENTION_Y),
            sem(SKV4_SEM_ATTENTION_IDS_READY)),1);
        noc_async_atomic_barrier();
#endif
        for(uint32_t s=0;s<4;++s)
            noc_semaphore_inc(get_noc_addr(hx[s]+shard,hy[s],sem(SKV4_SEM_MERGE_ACK)),1);
        noc_async_atomic_barrier();
    }
    await(SKV4_SEM_MERGE_ACK,1); cb_pop_front(SKV4_CB_UNION_META,1);
}
"""


def writer(*, local, id_bits, attention=False, head_dim=256):
    return (
        TilePlan(head_dim).defines()
        + header("writer", local=local, id_bits=id_bits, attention=attention)
        + DATAFLOW
        + WRITER_FRONTIERS
        + PREFIX_LENGTHS
        + WRITER_UNION
        + FINAL_MERGE
        + WRITER_HANDOFF
    )
