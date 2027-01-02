"""Explicit native Coarse and selector source generation. No completed source edits."""

from seoulkv4._kernels.codegen.stage1_loop import ENTRY
from seoulkv4._spec import kernel_layout
from seoulkv4._kernels.stage1_coarse.abi import CoarseSemaphore as SEM
from seoulkv4._kernels.common.semaphore_layout import cpp_defines as semaphore_defines

from seoulkv4._kernels.stage1_coarse.abi import CoarseCB as CB
from seoulkv4._kernels.common.cb_layout import cpp_defines
from seoulkv4._kernels.common.mask_handoff import DIRECTORY_DEFINES

from seoulkv4._kernels.codegen.preprocessor import profile_defines
from seoulkv4._kernels.stage1_coarse.abi import coarse_defines
from seoulkv4._kernels.common.query_metadata import (
    cpp_defines as query_metadata_defines,
)


# Each native BFP4 page has 16 exponent words before 128 mantissa words.
# Only the score-only path initializes its ring on the reader.
BFP4_HEADERS = r"""        #pragma GCC unroll 16
        for (uint32_t word = 0; word < 16; ++word)
            operand[tile * 144 + word] = 0x80808080u;
"""


# SFPU forms one byte per pair of adjacent four-head masks. UInt8 PACK
# joins four consecutive lanes into the exact eight-centroid word Fine reads.
# Both data movers count disjoint 32-centroid blocks in the PACK buffer.
# Only a partial worker needs to write anything back to this buffer.
DENSE_MASKS = (
    DIRECTORY_DEFINES
    + r"""
FORCE_INLINE uint32_t count_masks(uint32_t begin, uint32_t end, uint32_t live) {
    const auto masks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        get_read_ptr(SKV4_CB_MASK_WORDS));
    // The last score tile contains padding. Clear just this half's tail
    // before counting and sending the dense bytes directly to Fine.
    if (live < end) {
        uint32_t pos = live < begin ? begin : live;
        if (pos & 7u) {
            masks[pos / 8] &= (1u << (4 * (pos & 7u))) - 1;
            pos = (pos + 7u) & ~7u;
        }
        for (; pos < end; pos += 8) masks[pos / 8] = 0;
    }
    uint32_t count = 0;
    for (uint32_t pos = begin; pos < end; pos += 32) {
        uint32_t counts = 0;
        #pragma GCC unroll 4
        for (uint32_t j = 0; j < 32; j += 8) {
            const uint32_t word = masks[(pos + j) / 8];
            // Convert each nonzero nibble to 1, with no inter-nibble carry.
            counts += ((((word & 0x77777777u) + 0x77777777u) | word) >> 3) & 0x11111111u;
        }
        const uint32_t bytes = (counts & 0x0f0f0f0fu) + ((counts >> 4) & 0x0f0f0f0fu);
        count += (bytes * 0x01010101u) >> 24;
    }
    return count;
}
"""
)


def reader(
    *, cached=False, select, debug_heads, profile, wait_query=False, head_dim=256
):
    """Construct this kernel from explicit semantic layout/schedule arguments."""
    if debug_heads and (not select):
        raise ValueError("debug head export requires selection")
    if profile and (not select):
        raise ValueError("Coarse endpoint profile requires selection")
    return (
        cpp_defines(CB)
        + f"#define SKV4_CODEGEN_READY_KEYS {int(cached)}\n"
        + semaphore_defines(SEM)
        + coarse_defines("reader", select=select, debug_heads=debug_heads)
        + profile_defines(profile=profile, select=select, debug_heads=debug_heads)
        + kernel_layout(head_dim)
        + f"#define SKV4_CODEGEN_WAIT_QUERY {int(bool(wait_query))}\n"
        + (
            r"""#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
#include "tools/profiler/kernel_profiler.hpp"
#endif
#endif
#include "api/dataflow/dataflow_api.h"
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
// fine-ingest-meter-v1
inline __attribute__((always_inline)) uint32_t skv_tick() {
    asm volatile("" ::: "memory");
    uint32_t t=*reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    asm volatile("" ::: "memory"); return t;
}
uint32_t skv_sum_CO_R_METADATA; uint32_t skv_end_CO_R_METADATA; bool skv_valid_CO_R_METADATA;
uint32_t skv_sum_CO_R_QUERY; uint32_t skv_end_CO_R_QUERY; bool skv_valid_CO_R_QUERY;
uint32_t skv_sum_CO_R_UPPER_STREAM; uint32_t skv_end_CO_R_UPPER_STREAM; bool skv_valid_CO_R_UPPER_STREAM;
uint32_t skv_sum_CO_R_FRONTIER; uint32_t skv_end_CO_R_FRONTIER; bool skv_valid_CO_R_FRONTIER;
uint32_t skv_sum_CO_R_MASK; uint32_t skv_end_CO_R_MASK; bool skv_valid_CO_R_MASK;
#endif
"""
            + DENSE_MASKS
            + r"""#endif
"""
            + ENTRY
            + r"""
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
    skv_sum_CO_R_METADATA=0;skv_sum_CO_R_QUERY=0;skv_sum_CO_R_UPPER_STREAM=0;skv_sum_CO_R_FRONTIER=0;skv_sum_CO_R_MASK=0;skv_valid_CO_R_METADATA=false;skv_valid_CO_R_QUERY=false;skv_valid_CO_R_UPPER_STREAM=false;skv_valid_CO_R_FRONTIER=false;skv_valid_CO_R_MASK=false;
#endif
#endif
#if SKV4_CODEGEN_SELECT
    const uint32_t CHUNKS = get_arg_val<uint32_t>(SKV4_ARG_RT_SCORE_CHUNKS);
#else
    constexpr uint32_t CHUNKS = get_compile_time_arg_val(SKV4_ARG_CT_CHUNKS);
#endif
    constexpr auto ua = TensorAccessorArgs<SKV4_ARG_CT_ACCESSORS>();
    constexpr auto sa = TensorAccessorArgs<ua.next_compile_time_args_offset()>();
    constexpr auto ra = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    constexpr auto na = TensorAccessorArgs<ra.next_compile_time_args_offset()>();
    constexpr auto qa = TensorAccessorArgs<na.next_compile_time_args_offset()>();
#if SKV4_CODEGEN_READY_KEYS
    constexpr uint32_t native_bytes=SKV4_TILES*576;
    const auto upper = TensorAccessor(ua, get_arg_val<uint32_t>(SKV4_ARG_RT_UPPER), native_bytes);
#else
    const auto upper = TensorAccessor(ua, get_arg_val<uint32_t>(SKV4_ARG_RT_UPPER), 16 * SKV4_DIM);
#endif
    const auto scales = TensorAccessor(sa, get_arg_val<uint32_t>(SKV4_ARG_RT_SCALES), 64);
    const auto residual = TensorAccessor(ra, get_arg_val<uint32_t>(SKV4_ARG_RT_RESIDUAL), 64);
    const auto qnorm = TensorAccessor(na, get_arg_val<uint32_t>(SKV4_ARG_RT_QNORM), 64);
    constexpr uint32_t query_page = SKV4_CODEGEN_WAIT_QUERY ? 256 : 2048;
    const auto query = TensorAccessor(qa, get_arg_val<uint32_t>(SKV4_ARG_RT_QUERY), query_page);
    const uint32_t first_chunk = get_arg_val<uint32_t>(SKV4_ARG_RT_FIRST_CHUNK);
#if !SKV4_CODEGEN_SELECT
    auto operand = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_DECODED_KEYS));
#endif
    // Stream native or packed operands while query preparation runs.
    // Only the first operand batch can be consumed before Q is ready.
    constexpr uint32_t group = 2;
    static_assert(SKV4_COARSE_OPERAND_BATCH % group == 0);
    auto stream_upper = [&](uint32_t begin, uint32_t end) {
        for (uint32_t chunk = begin; chunk < end; chunk += group) {
            const uint32_t span = chunk + group <= end ? group : 1;
#if SKV4_CODEGEN_READY_KEYS
            cb_reserve_back(SKV4_CB_DECODED_KEYS,span*SKV4_TILES);
            const uint32_t ptr=get_write_ptr(SKV4_CB_DECODED_KEYS);
            for(uint32_t t=0;t<span;++t)
                noc_async_read(upper.get_noc_addr(first_chunk+chunk+t),ptr+t*native_bytes,native_bytes);
            noc_async_read_barrier();
            cb_push_back(SKV4_CB_DECODED_KEYS,span*SKV4_TILES);
#else
            cb_reserve_back(SKV4_CB_PACKED_UPPER, span);
            const uint32_t ptr = get_write_ptr(SKV4_CB_PACKED_UPPER);
            for (uint32_t t = 0; t < span; ++t) {
                const uint32_t global = first_chunk + chunk + t;
                noc_async_read(upper.get_noc_addr(global >> 1)
                                   + (global & 1u) * 8 * SKV4_DIM,
                               ptr + t * 2048, 8 * SKV4_DIM);
            }
            noc_async_read_barrier();
            cb_push_back(SKV4_CB_PACKED_UPPER, span);
#endif
        }
    };
    const uint32_t early = CHUNKS < SKV4_COARSE_OPERAND_BATCH
        ? CHUNKS : SKV4_COARSE_OPERAND_BATCH;
    // Publish up to four packed pages without waiting for ring space.
    // PACK never writes a header. The query join gates the first unpack.
    const uint32_t lead = early < 4 ? early : 4;
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
    const uint32_t lead_start = skv_tick();
#endif
#endif
    stream_upper(0, lead);
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
    skv_sum_CO_R_UPPER_STREAM += skv_tick() - lead_start;
#endif
#endif
#if !SKV4_CODEGEN_SELECT
    for (uint32_t tile = 0; tile < SKV4_TILES * SKV4_COARSE_OPERAND_BATCH; ++tile) {
"""
            + BFP4_HEADERS
            + r"""    }
    __sync_synchronize();
#endif
    // Scale-sorted physical chunks share one FP32 scale.  One aligned page per
    // chunk avoids per-column scale selection in MATH.  Residual norms remain
    // per centroid so the certified conservative interval is unchanged.
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
    uint32_t tp_CO_R_METADATA=skv_tick();
#endif
#endif
    cb_reserve_back(SKV4_CB_METADATA, 1);
    const uint32_t table = get_write_ptr(SKV4_CB_METADATA);
    // One 24-chunk batch per tile. A 64B norm page fills two face rows.
    const uint32_t pages = (CHUNKS + 23) / 24;
    cb_reserve_back(SKV4_CB_NORMS, pages);
    const uint32_t norms = get_write_ptr(SKV4_CB_NORMS);
    for (uint32_t chunk = 0; chunk < CHUNKS; ++chunk) {
        noc_async_read(scales.get_noc_addr(first_chunk + chunk),
                       table + chunk * 64, 64);
        noc_async_read(residual.get_noc_addr(first_chunk + chunk),
                       norms + (chunk / 24) * 2048 + (chunk % 24) * 64, 64);
    }
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
    const uint32_t prefetch_start = skv_tick();
#endif
#endif
    stream_upper(lead, early);
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
    const uint32_t prefetch_time = skv_tick() - prefetch_start;
    skv_sum_CO_R_UPPER_STREAM += prefetch_time;
    tp_CO_R_METADATA += prefetch_time;
#endif
#endif
#if SKV4_CODEGEN_WAIT_QUERY
    // The producer publishes both disjoint Q halves and norm/sum before
    // this signal. Never issue a read against last replay's operands.
#if SKV4_CODEGEN_WAVES >= 2
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
#else
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
#endif
        get_semaphore(SKV4_SEM_QUERY_READY)),
#if SKV4_CODEGEN_WAVES >= 2
        skv4_job.wave+1
#else
        1
#endif
    );
#endif
    noc_async_read(qnorm.get_noc_addr(0), table + CHUNKS * 64, 64);
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
    skv_end_CO_R_METADATA=skv_tick(); skv_valid_CO_R_METADATA=true;
    skv_sum_CO_R_METADATA+=skv_end_CO_R_METADATA-tp_CO_R_METADATA;
    uint32_t tp_CO_R_QUERY=skv_tick();
#endif
#endif
    cb_reserve_back(SKV4_CB_QUERY, SKV4_TILES);
    // Live Q writers pack both 4x16 faces in one 256 B L1 page.
    for (uint32_t tile = 0; tile < SKV4_TILES; ++tile) {
        const uint64_t src = query.get_noc_addr(tile);
        const uint32_t dst = get_write_ptr(SKV4_CB_QUERY) + tile * 256;
        if constexpr (SKV4_CODEGEN_WAIT_QUERY) {
            noc_async_read(src, dst, 256);
        } else {
            noc_async_read(src, dst, 128);
            noc_async_read(src + 512, dst + 128, 128);
        }
    }
    noc_async_read_barrier();
#if SKV4_CODEGEN_SELECT
#if !SKV4_CODEGEN_READY_KEYS
    cb_wait_front(SKV4_CB_HEADER_READY, 1);
    cb_pop_front(SKV4_CB_HEADER_READY, 1);
#endif
#endif
    cb_push_back(SKV4_CB_NORMS, pages);
    cb_push_back(SKV4_CB_METADATA, 1);
    cb_push_back(SKV4_CB_QUERY, SKV4_TILES);
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
    skv_end_CO_R_QUERY=skv_tick(); skv_valid_CO_R_QUERY=true;
    skv_sum_CO_R_QUERY+=skv_end_CO_R_QUERY-tp_CO_R_QUERY;
    uint32_t tp_CO_R_UPPER_STREAM=skv_tick();
#endif
#endif
    stream_upper(early, CHUNKS);
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
    skv_end_CO_R_UPPER_STREAM=skv_tick(); skv_valid_CO_R_UPPER_STREAM=true;
    skv_sum_CO_R_UPPER_STREAM+=skv_end_CO_R_UPPER_STREAM-tp_CO_R_UPPER_STREAM;
    uint32_t tp_CO_R_FRONTIER=skv_tick();
#endif
    /*@CO_R_FRONTIER_B*/
    const uint32_t width = get_arg_val<uint32_t>(SKV4_ARG_RT_WIDTH);
    const uint32_t cohort = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT);
    const uint32_t cohorts = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORTS);
    const uint32_t chunks = (width + 511) / 512;
    cb_reserve_back(SKV4_CB_LOCAL_SCORE_TILES, chunks);
    // TopK-XL receives the exact active tail and supplies its own -inf padding.
    noc_semaphore_wait_min(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_COHORT_SCORES_READY)), 4);
    cb_push_back(SKV4_CB_LOCAL_SCORE_TILES, chunks);
    for (uint32_t level = 0, stride = 1; stride < cohorts; ++level, stride *= 2) {
        if (cohort % (2 * stride)) break;
        if (cohort + stride >= cohorts) continue;
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_FRONTIER_LEVEL_0 + level)), 1);
#if SKV4_CODEGEN_DEBUG_HEADS
        cb_reserve_back(SKV4_CB_MERGE_VALUES, 1);
        cb_reserve_back(SKV4_CB_MERGE_INDICES, 1);
        const uint32_t src = get_write_ptr(SKV4_CB_PEER_FRONTIERS) + level * 3072;
        noc_async_read(get_noc_addr(src), get_write_ptr(SKV4_CB_MERGE_VALUES), 1024);
        noc_async_read(get_noc_addr(src + 1024), get_write_ptr(SKV4_CB_MERGE_INDICES), 2048);
        noc_async_read_barrier();
        cb_push_back(SKV4_CB_MERGE_VALUES, 1);
        cb_push_back(SKV4_CB_MERGE_INDICES, 1);
#else
        // Incoming levels form a contiguous prefix. The child's write
        // barrier precedes its ready signal. Each 2 KiB page has one
        // writer and survives until this program ends.
        cb_reserve_back(SKV4_CB_PEER_FRONTIERS, 1);
        cb_push_back(SKV4_CB_PEER_FRONTIERS, 1);
#endif
#endif
    }
#if SKV4_CODEGEN_SELECT
    /*@CO_R_FRONTIER_E*/
#if SKV4_PROFILE
    skv_end_CO_R_FRONTIER=skv_tick(); skv_valid_CO_R_FRONTIER=true;
    skv_sum_CO_R_FRONTIER+=skv_end_CO_R_FRONTIER-tp_CO_R_FRONTIER;
    uint32_t tp_CO_R_MASK=skv_tick();
#endif
    /*@CO_R_MASK_B*/
    const uint32_t LIVE = get_arg_val<uint32_t>(SKV4_ARG_RT_LIVE);
    const uint32_t N = CHUNKS * 32;
    // Alias the finished BF16 rows for raw unpack. The writer retains the
    // original allocation until both consumers have counted their dense masks.
    const uint32_t tiles = (N + SKV4_MASK_SCORES - 1) / SKV4_MASK_SCORES;
    cb_wait_front(SKV4_CB_UPPER_INTERVALS, 1);
    cb_reserve_back(SKV4_CB_UPPER_WORDS, 4 * tiles);
    cb_push_back(SKV4_CB_UPPER_WORDS, 4 * tiles);
    cb_reserve_back(SKV4_CB_CONTROL, 1);
    noc_semaphore_wait_min(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_THRESHOLDS_READY)), 1);
    cb_push_back(SKV4_CB_CONTROL, 1);
    cb_wait_front(SKV4_CB_MASK_WORDS, tiles);
    const uint32_t scratch = get_write_ptr(SKV4_CB_SELECTOR_SCRATCH);
    auto out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    const uint32_t first = first_chunk * 32;
    const uint32_t limit = first >= LIVE ? 0 :
        (first + N < LIVE ? N : LIVE - first);
    const uint32_t split = (CHUNKS / 2) * 32;
    const uint32_t count = count_masks(split, N, limit);
    out[2] = count;
    __sync_synchronize();
    noc_semaphore_inc(get_noc_addr(get_semaphore(SKV4_SEM_MASK_REAR_READY)), 1);
    noc_async_atomic_barrier();
    /*@CO_R_MASK_E*/
#if SKV4_PROFILE
    skv_end_CO_R_MASK=skv_tick(); skv_valid_CO_R_MASK=true;
    skv_sum_CO_R_MASK+=skv_end_CO_R_MASK-tp_CO_R_MASK;
    DeviceTimestampedData("SKVA_CO_R_METADATA",skv_sum_CO_R_METADATA);
    DeviceTimestampedData("SKVA_CO_R_QUERY",skv_sum_CO_R_QUERY);
    DeviceTimestampedData("SKVA_CO_R_UPPER_STREAM",skv_sum_CO_R_UPPER_STREAM);
    DeviceTimestampedData("SKVA_CO_R_FRONTIER",skv_sum_CO_R_FRONTIER);
    DeviceTimestampedData("SKVA_CO_R_MASK",skv_sum_CO_R_MASK);
    if(skv_valid_CO_R_METADATA) DeviceTimestampedData("SKVE_CO_R_METADATA",skv_end_CO_R_METADATA);
    if(skv_valid_CO_R_QUERY) DeviceTimestampedData("SKVE_CO_R_QUERY",skv_end_CO_R_QUERY);
    if(skv_valid_CO_R_UPPER_STREAM) DeviceTimestampedData("SKVE_CO_R_UPPER_STREAM",skv_end_CO_R_UPPER_STREAM);
    if(skv_valid_CO_R_FRONTIER) DeviceTimestampedData("SKVE_CO_R_FRONTIER",skv_end_CO_R_FRONTIER);
    if(skv_valid_CO_R_MASK) DeviceTimestampedData("SKVE_CO_R_MASK",skv_end_CO_R_MASK);
#endif
}
#endif
"""
        )
    )


def compute(*, cached=False, select, debug_heads, profile, head_dim=256, live_mask=15):
    """Construct this kernel from explicit semantic layout/schedule arguments."""
    if debug_heads and (not select):
        raise ValueError("debug head export requires selection")
    if profile and (not select):
        raise ValueError("Coarse endpoint profile requires selection")
    return (
        cpp_defines(CB)
        + f"#define SKV4_CODEGEN_READY_KEYS {int(cached)}\n"
        + f"#define SKV4_CODEGEN_PAIRED {int(cached and select)}\n"
        + semaphore_defines(SEM)
        + f"#define SKV4_CODEGEN_LIVE_MASK {live_mask}\n"
        + coarse_defines("compute", select=select, debug_heads=debug_heads)
        + kernel_layout(head_dim)
        + query_metadata_defines()
        + profile_defines(profile=profile, select=select, debug_heads=debug_heads)
        + (
            r"""#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
#include "tools/profiler/kernel_profiler.hpp"
#endif
#endif
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#if SKV4_CODEGEN_SELECT
#include "api/compute/experimental/topk_xl.h"
#include "api/compute/pack_untilize.h"
#else
#include "api/compute/reg_api.h"
#endif
#include "api/compute/pack.h"
#if !SKV4_CODEGEN_SELECT
#include "api/compute/experimental/pack_rows_to_addr.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#endif
#include "api/dataflow/circular_buffer.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/experimental/pack_rows_to_addr.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
// fine-ingest-meter-v1
inline __attribute__((always_inline)) uint32_t skv_tick() {
    asm volatile("" ::: "memory");
    uint32_t t=*reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    asm volatile("" ::: "memory"); return t;
}
uint32_t skv_sum_CO_C_SCORE;
uint32_t skv_sum_CO_C_DECODE;
uint32_t skv_sum_CO_C_OPERAND_WAIT;
uint32_t skv_sum_CO_C_MATMUL;
uint32_t skv_sum_CO_C_INTERVAL;
uint32_t skv_sum_CO_C_PACK;
uint32_t skv_sum_CO_C_LOCAL_TOPK;
uint32_t skv_sum_CO_C_TREE;
#endif
#ifdef TRISC_MATH
namespace ckernel::sfpu {
#if !SKV4_CODEGEN_DEBUG_HEADS
// Only the score-only K512 network has zero low halves throughout.
// The debug sorter uses those bits for indices and keeps the full LLK path.
template <int offset>
inline void transpose_coarse_bf16() {
    TTI_MOVD2B(0, 16, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, offset);
    TTI_MOVD2B(0, 20, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, offset + 4);
    TTI_MOVD2B(0, 24, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, offset + 8);
    TTI_MOVD2B(0, 28, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, offset + 12);
    TTI_TRNSPSRCB;
    TTI_MOVB2D(0, 16, ADDR_MOD_7, p_movb2d::MOV_4_ROWS, offset);
    TTI_MOVB2D(0, 20, ADDR_MOD_7, p_movb2d::MOV_4_ROWS, offset + 4);
    TTI_MOVB2D(0, 24, ADDR_MOD_7, p_movb2d::MOV_4_ROWS, offset + 8);
    TTI_MOVB2D(0, 28, ADDR_MOD_7, p_movb2d::MOV_4_ROWS, offset + 12);
}
// v0.77 Blackhole fused K512 invokes this inside its transpose CFG block.
template <>
inline void transpose_N_faces<2, true, 256, false>() {
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Tf32));
    transpose_coarse_bf16<0>();
    transpose_coarse_bf16<16>();
}
// Each fused K512 run fits two 16x16 faces. Use the 32-instruction
// replay RAM for the repeated exchanges, keeping the Dst base fixed.
inline void coarse_columns(bool asc) {
    // Eight loads plus the 22-op Blackhole v0.77 length-32 bitonic pass.
    load_replay_buf<Exec>(0, 30, [asc] {
        load16_rows_x2<16>();
        bitonic_sort_len_32(asc);
    });
    store16_rows_x2<16, 0>();
    TTI_INCRWC(0, 2, 0, 0);
    lltt::replay(0, 30);
    store16_rows_x2<16, 0>();
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
template <int span>
inline void coarse_cross(bool asc) {
    static_assert(span == 2 || span == 4 || span == 8);
    constexpr int length = 16 + (span == 2 ? 4 : span == 4 ? 10 : 14);
    load_replay_buf<Exec>(0, length, [asc] {
        load16_rows_x2<2>();
        if constexpr (span == 2) {
            bitonic_sort_len_k(asc);
        } else if constexpr (span == 4) {
            TTI_SFPTRANSP(0, 0, 0, 0);
            bitonic_sort_len_4(asc);
        } else {
            bitonic_sort_len_8(asc);
        }
        store16_rows_x2<2, 16>();
    });
    lltt::replay(0, length);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
// A fused 512-score rebuild has just two 256-score halves. Replay the
// second half directly without reprogramming the MOP for a single iteration.
template <bool in_transpose>
inline void coarse_rebuild(bool asc) {
    if constexpr (!in_transpose) {
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
        enter_transpose_cfg_block();
    }
    transpose_N_faces<2, true, 256, false>();
    load_replay_buf<Exec>(0, 16, [asc] {
        load16_rows_x2<2>();
        bitonic_sort_len_16_alt_swaps(asc);
    });
    TTI_SFPTRANSP(0, 0, 0, 0);
    load_replay_buf<Exec>(16, 8, [asc] { bitonic_sort_len_16_alt_swaps(asc); });
    TTI_SFPTRANSP(0, 0, 0, 0);
    load_replay_buf<Exec>(24, 8, [] { store16_rows_x2<2, 16>(); });
    lltt::replay(0, 16);
    TTI_SFPTRANSP(0, 0, 0, 0);
    lltt::replay(16, 8);
    TTI_SFPTRANSP(0, 0, 0, 0);
    lltt::replay(24, 8);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    transpose_N_faces<2, true, 256, false>();
    leave_transpose_cfg_block();
    coarse_columns(asc);
    // Release the source banks used by the face transposes before unpack.
    TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_ABD);
}
inline void coarse_sort(bool asc) {
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    load16_rows_x2<16>();
    bitonic_sort_len_2();
    bitonic_sort_len_4(asc);
    load_replay_buf<Exec>(0, 32, [asc] {
        bitonic_sort_len_8(asc);
        bitonic_sort_len_16();
    });
    bitonic_sort_len_32(asc);
    store16_rows_x2<16, 0>();
    TTI_INCRWC(0, 2, 0, 0);
    load16_rows_x2<16>();
    bitonic_sort_len_2();
    bitonic_sort_len_4(asc);
    lltt::replay(0, 32);
    bitonic_sort_len_32(!asc);
    store16_rows_x2<16, 0>();
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0x0100);
    TTI_SFPCONFIG(0x4444, 0xF, 8);
    coarse_cross<2>(asc);
    coarse_columns(asc);
    TTI_SFPCONFIG(0x0000, 0xF, 1);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
    enter_transpose_cfg_block();
    transpose_N_faces<2, true, 256, false>();
    coarse_cross<4>(asc);
    transpose_N_faces<2, true, 256, false>();
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0x0100);
    TTI_SFPCONFIG(0x5050, 0xF, 8);
    coarse_columns(asc);
    TTI_SFPCONFIG(0x0000, 0xF, 1);
    transpose_N_faces<2, true, 256, false>();
    coarse_cross<8>(asc);
    transpose_N_faces<2, true, 256, false>();
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0x0100);
    TTI_SFPCONFIG(0x5500, 0xF, 8);
    coarse_columns(asc);
    TTI_SFPCONFIG(0x0000, 0xF, 1);
    coarse_rebuild<true>(asc);
}
// The same merge replay processes both 2-row column stripes. Offset
// the second stripe locally without changing the Dst tile's base register.
inline void coarse_merge() {
    load_replay_buf<Exec>(0, 16, [] {
        load16_rows_x2<64>();
        bitonic_sort_len_k(false);
        store4_rows_top_only<16>();
    });
    lltt::replay(0, 16);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    TTI_INCRWC(0, 2, 0, 0);
    lltt::replay(0, 16);
    lltt::replay(0, 16);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
// Keep a single SFPU Dst binding across the fresh run and its merge.
inline void coarse_fold_math(bool fresh, bool merge, bool asc) {
    if (fresh) coarse_sort(!merge && asc);
    if (merge) {
        coarse_merge();
        coarse_rebuild<false>(asc);
    }
}
#endif
// Compare the exact BF16 bits, including signed zeros, using the same
// monotone unsigned ordering as the selector. The bias makes bit 16 the
// inclusive comparison result for each halfword, with no cross-lane carry.
inline uint32_t mask_bias(uint16_t bits) {
    const uint16_t key = bits ^ (0x8000u | (0u - (bits >> 15)));
    return 0x10000u - key;
}
inline sfpi::vUInt mask_pair(sfpi::vUInt pair, uint32_t bias) {
    using namespace sfpi;
    vUInt signs = shft(pair, -15) & 0x00010001u;
    vUInt ordered = pair ^ (0x80008000u | (shft(signs, 16) - signs));
    vUInt even = (ordered & 0xffffu) + bias;
    vUInt odd = shft(ordered, -16) + bias;
    return shft(even, -16) | shft(shft(odd, -16), 4);
}
inline void coarse_head_masks(uint32_t address, uint32_t vectors) {
    using namespace sfpi;
    const auto t = reinterpret_cast<const volatile uint16_t*>(address);
    const uint32_t b0 = mask_bias(t[0]);
    const uint32_t b1 = mask_bias(t[8]);
    const uint32_t b2 = mask_bias(t[16]);
    const uint32_t b3 = mask_bias(t[24]);
    // Each lane owns two adjacent centroids, with one Dst tile per head.
    // Overwrite the first tile only after all four words have been read.
    #pragma GCC unroll 1
    for (uint32_t i = 0; i < vectors; ++i) {
        vUInt m0 = mask_pair(dst_reg[i].mode<sfpi::DataLayout::U32>(), b0);
        vUInt m1 = mask_pair(dst_reg[32 + i].mode<sfpi::DataLayout::U32>(), b1);
        vUInt m2 = mask_pair(dst_reg[64 + i].mode<sfpi::DataLayout::U32>(), b2);
        vUInt m3 = mask_pair(dst_reg[96 + i].mode<sfpi::DataLayout::U32>(), b3);
#if SKV4_CODEGEN_LIVE_MASK != 15
        vUInt masks =
#else
        dst_reg[i].mode<sfpi::DataLayout::U32>() =
#endif
            m0 | shft(m1, 1) | shft(m2, 2) | shft(m3, 3);
#if SKV4_CODEGEN_LIVE_MASK != 15
        // A zero query is valid. Only logical row membership removes bits.
        dst_reg[i].mode<sfpi::DataLayout::U32>() = masks & (SKV4_CODEGEN_LIVE_MASK * 0x11u);
#endif
    }
}
inline void global_positions(uint32_t base) {
    #pragma GCC unroll 1
    for (uint32_t i = 0; i < 16; ++i) {
        sfpi::vUInt pos = sfpi::dst_reg[32 + i].mode<sfpi::DataLayout::U32>();
        sfpi::dst_reg[32 + i].mode<sfpi::DataLayout::U32>() = pos + base;
    }
}
}
#endif
#if !SKV4_CODEGEN_DEBUG_HEADS
inline void coarse_fold(uint32_t dst, bool fresh, bool merge, bool asc) {
    // The local sort and rebuild each consume one SRCB valid/clear pair.
    if (fresh) { UNPACK((llk_unpack_set_srcb_dummy_valid())); }
    if (merge) { UNPACK((llk_unpack_set_srcb_dummy_valid())); }
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::coarse_fold_math, dst, VectorMode::RC_custom, fresh, merge, asc)));
}
#endif
inline void fine_sort_chunk(uint32_t dst, uint32_t active, bool ascending) {
    cb_wait_front(SKV4_CB_LOCAL_SCORE_TILES, 1);
    topk_xl_copy_tile_init(SKV4_CB_LOCAL_SCORE_TILES);
    topk_xl_copy_tile<512>(SKV4_CB_LOCAL_SCORE_TILES, dst, 0, active);
    cb_pop_front(SKV4_CB_LOCAL_SCORE_TILES, 1);
#if SKV4_CODEGEN_DEBUG_HEADS
    // The rank-P score alone sets the production cutoff. Equal scores
    // share the same inclusive mask, so only debug needs their positions.
    topk_xl_add_lsb_indices_init();
    topk_xl_add_lsb_indices<512, 0>(dst);
#endif
    topk_xl_init<512, true>();
    topk_xl_local_sort<512>(dst, ascending);
#if SKV4_CODEGEN_DEBUG_HEADS
    topk_xl_separate_indices_row_major_reinit();
    topk_xl_separate_indices_row_major<512>(dst);
    topk_xl_separate_indices_row_major_advance_chunk_base<512>();
#endif
}
#if !SKV4_PROFILE
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/experimental/pack_rows_to_addr.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#endif
#endif
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void clear_score() {
    #pragma GCC unroll 32
    for(uint32_t i=0;i<32;++i)
        sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>()=sfpi::vFloat(0.0f);
}
template <uint32_t PAIR, uint32_t OUTPUT0, uint32_t OUTPUT1>
inline void expand_native_pair() {
    const sfpi::vUInt mask = 0x66666666u;
    #pragma GCC unroll 4
    for (uint32_t row = 0; row < 4; ++row) {
        sfpi::vUInt packed = sfpi::dst_reg[PAIR * 4 + row]
            .mode<sfpi::DataLayout::U32>();
        sfpi::vUInt lo = sfpi::shft(packed, 1) & mask;
        sfpi::vUInt hi = sfpi::shft(packed, -1) & mask;
        sfpi::dst_reg[OUTPUT0 * 32 + row].mode<sfpi::DataLayout::U32>() = lo;
        sfpi::dst_reg[OUTPUT1 * 32 + row].mode<sfpi::DataLayout::U32>() = hi;
    }
}

// All pairs share one SFPU prologue. The final D256 pair overwrites
// Dst0 only after the other three pairs have consumed their input.
inline void expand_native_tile() {
    expand_native_pair<0, 1, 2>();
    expand_native_pair<1, 3, 4>();
#if SKV4_TILES >= 6
    expand_native_pair<2, 5, 6>();
#endif
#if SKV4_TILES >= 8
    expand_native_pair<3, 7, 0>();
#endif
}

inline void coarse_scale_interval(
    uint32_t scale_address, uint32_t row, uint32_t qnorm_address, uint32_t span) {
    const auto scale_words = reinterpret_cast<const uint32_t*>(scale_address);
    // Dst4 holds a BF16 tile in face order. Each parity vector covers
    // two chunks, each with two 16-centroid faces. Replicate those four
    // subvectors across heads in Dst5 before loading the query registers.
    if ((row & 1u) == 0) {
        #pragma GCC unroll 2
        for (uint32_t p = 0; p < 2; ++p) {
            sfpi::vFloat a = sfpi::dst_reg[128 + row + p];
            sfpi::vFloat b = a, c = a, d = a;
            sfpi::subvec_transp(a, b, c, d);
            sfpi::dst_reg[160 + p] = a;
            sfpi::dst_reg[162 + p] = b;
            sfpi::dst_reg[164 + p] = c;
            sfpi::dst_reg[166 + p] = d;
        }
    }
    // One 8-lane subvector per query head. Transpose four uniform
    // registers so each subvector contains its own head's FP32 word.
    const auto qnorms = reinterpret_cast<const uint32_t*>(qnorm_address);
    const auto load_heads = [](const uint32_t* words) {
        sfpi::vUInt a = words[0], b = words[1], c = words[2], d = words[3];
        sfpi::subvec_transp(a, b, c, d);
        return sfpi::as<sfpi::vFloat>(a);
    };
    // Keep query vectors in Dst5 beyond the four norm pairs. Only
    // the last PACK in each 24-chunk batch clears this half of Dst.
    // Each SFPTRANSP also transposes the other quartet of LREGs.
    if (row == 0) {
        sfpi::dst_reg[168] = load_heads(qnorms);
        sfpi::dst_reg[169] = load_heads(qnorms + SKV4_QUERY_SUM_WORD_OFFSET) * 3.0f;
    }
    const sfpi::vFloat qn = sfpi::dst_reg[168];
    const sfpi::vFloat correction = sfpi::dst_reg[169];
    // Two-column matmul leaves adjacent scores in Dst0/1, so emit
    // all lower bounds first. Scalar matmul interleaves lower/upper.
#if SKV4_CODEGEN_PAIRED
    constexpr uint32_t stride = 32, high_offset = 64;
#endif
    #pragma GCC unroll 2
    for (uint32_t step = 0; step < 2; ++step) {
        if (step == span) break;
        const sfpi::vFloat scale =
            sfpi::as<sfpi::vFloat>(sfpi::vUInt(scale_words[step * 16]));
        // Only these four upper-row vectors are consumed by the selector.  The
        // remaining 28 rows are deliberately left stale instead of spending one
        // SFPU pass clearing data that never crosses the compute/writer ABI.
        #pragma GCC unroll 2
        for (uint32_t face = 0; face < 2; ++face) {
            #pragma GCC unroll 2
            for (uint32_t parity = 0; parity < 2; ++parity) {
                sfpi::vFloat norm = sfpi::dst_reg[160 + 4 * ((row + step) & 1u) + 2 * face + parity];
                sfpi::vFloat margin = qn * norm;
#if SKV4_CODEGEN_PAIRED
                const uint32_t offset = stride * step + face * 8 + parity;
                sfpi::vFloat centered = sfpi::dst_reg[offset] * 2.0f - correction;
#else
                sfpi::vFloat centered =
                    sfpi::dst_reg[64 * step + face * 8 + parity] * 2.0f - correction;
#endif
                sfpi::vFloat value = centered * scale;
#if SKV4_CODEGEN_PAIRED
                sfpi::dst_reg[offset] = value - margin;
                sfpi::dst_reg[offset + high_offset] = value + margin;
#else
                sfpi::dst_reg[64 * step + face * 8 + parity] = value - margin;
                sfpi::dst_reg[64 * step + 32 + face * 8 + parity] = value + margin;
#endif
            }
        }
    }
}
}
#endif
#if SKV4_CODEGEN_SELECT
// Blackhole v0.77 untilize reads its row stride from SCRATCH_SEC2.
// Only one tile row is emitted per call, so the chunk offset is independent
// of pitch. Match the BF16 row stride to this worker without specializing
// and redistributing a different kernel binary for each shard length.
#if SKV4_CODEGEN_PAIRED
template <uint32_t width>
inline void init_interval_pack(uint32_t row_elements) {
    pack_untilize_dest_init<width, width>(SKV4_CB_LOWER_INTERVALS);
#else
inline void init_interval_pack(uint32_t row_elements) {
    pack_untilize_dest_init<1, 1>(SKV4_CB_LOWER_INTERVALS);
#endif
    PACK({
        // One block row per call. The four PACK rows advance by
        // Align each head to a full raw tile for the packed comparison.
        const uint32_t stride = row_elements / 8;  // units of 16 bytes
        TT_SETDMAREG(0, LOWER_HALFWORD(stride), 0, LO_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
        TT_SETDMAREG(0, UPPER_HALFWORD(stride), 0, HI_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
        TTI_WRCFG(p_gpr_pack::OUTPUT_ADDR_OFFSET, 0, SCRATCH_SEC2_val_ADDR32);
        TTI_NOP;
    });
}
#endif

// Full-sync PACK normally clears all eight FP32 tiles. Between chunks,
// clear only Dst0..3 and keep Dst4..5 live until the batch ends.
inline void release_interval(bool last) {
    if (last) {
        tile_regs_release();
    } else {
        PACK({
            static_assert(DST_SYNC_MODE == DstSync::SyncFull && DST_ACCUM_MODE);
            TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK);
            TTI_ZEROACC(p_zeroacc::CLR_HALF, 1, 0, ADDR_MOD_1, 0);
            _llk_packer_set_math_semaphore_<p_stall::NONE>();
        });
    }
}

inline void expand_operand() {
    cb_reserve_back(SKV4_CB_DECODED_KEYS, SKV4_TILES);
    tile_regs_acquire();
    copy_tile(SKV4_CB_PACKED_UPPER, 0, 0);
    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
        expand_native_tile, 0, VectorMode::None));
    tile_regs_commit();
    tile_regs_wait();
    #pragma GCC unroll 1
    for (uint32_t page = 0; page < SKV4_TILES; ++page) {
        PACK({
            const uint32_t at = get_local_cb_interface(SKV4_CB_DECODED_KEYS).fifo_wr_ptr;
            pack_rows_to_addr((page + 1) & 7u, at + page * 36 + 4);
        });
    }
    tile_regs_release();
    cb_push_back(SKV4_CB_DECODED_KEYS, SKV4_TILES);
}
"""
            + ENTRY
            + r"""
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
    skv_sum_CO_C_SCORE=0;skv_sum_CO_C_DECODE=0;skv_sum_CO_C_OPERAND_WAIT=0;skv_sum_CO_C_MATMUL=0;skv_sum_CO_C_INTERVAL=0;skv_sum_CO_C_PACK=0;skv_sum_CO_C_LOCAL_TOPK=0;skv_sum_CO_C_TREE=0;
#endif
#endif
#if SKV4_CODEGEN_SELECT
    const uint32_t N = get_arg_val<uint32_t>(SKV4_ARG_RT_N);
    const uint32_t mask_tiles = (N + SKV4_MASK_SCORES - 1) / SKV4_MASK_SCORES;
    cb_reserve_back(SKV4_CB_LOWER_INTERVALS, 1);
    cb_reserve_back(SKV4_CB_UPPER_INTERVALS, 1);
#else
    constexpr uint32_t N = get_compile_time_arg_val(SKV4_ARG_CT_N);
#endif
    constexpr uint32_t PHASE = get_compile_time_arg_val(SKV4_ARG_CT_PHASE);
#if SKV4_CODEGEN_WAVES >= 2
    if(skv4_job.wave) {
        reconfig_full_operand(SKV4_CB_PACKED_UPPER,SKV4_CB_QUERY);
        pack_reconfig_data_format(SKV4_CB_DECODED_KEYS);
        pack_init(SKV4_CB_DECODED_KEYS);
    } else
#endif
    compute_kernel_hw_startup(SKV4_CB_PACKED_UPPER,SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS);
    uint32_t table_base = 0;
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
    uint32_t tp_CO_C_SCORE=skv_tick();
#endif
#endif
    if constexpr(PHASE>0) {
        // Unfused TopK-XL leaves SFPU index tracking enabled across programs.
        // Custom SFPI execute calls do not initialize this state themselves.
        MATH(SFPU_UNARY_INIT(unused));
        for(uint32_t first=0;first<N/32;first+=SKV4_COARSE_OPERAND_BATCH) {
            const uint32_t remaining=N/32-first;
            const uint32_t count=remaining<SKV4_COARSE_OPERAND_BATCH
                ?remaining:SKV4_COARSE_OPERAND_BATCH;
#if !SKV4_CODEGEN_READY_KEYS
            cb_wait_front(SKV4_CB_PACKED_UPPER,1);
            // Decode a bounded batch before switching to matrix/score PACK.
            // Keep global chunk indices for scale/norm lookup and tail batches.
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
            uint32_t tp_CO_C_DECODE=skv_tick();
#endif
#endif
            copy_tile_to_dst_init_short_with_dt(SKV4_CB_DECODED_KEYS,SKV4_CB_PACKED_UPPER);
            pack_reconfig_data_format(SKV4_CB_PACKED_UPPER);
            pack_rows_to_addr_init(8);
            for(uint32_t local=0;local<count;++local) {
                cb_wait_front(SKV4_CB_PACKED_UPPER,1);
                expand_operand();
                cb_pop_front(SKV4_CB_PACKED_UPPER,1);
            }
            pack_rows_to_addr_uninit();
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
            skv_sum_CO_C_DECODE+=skv_tick()-tp_CO_C_DECODE;
#endif
#endif
#endif
            // All reads of query-dependent data are below this join.
            if (first == 0) {
                cb_wait_front(SKV4_CB_METADATA,1);
                cb_wait_front(SKV4_CB_NORMS, (N / 32 + 23) / 24);
                UNPACK(mailbox_write(ckernel::ThreadId::MathThreadId,
                    get_local_cb_interface(SKV4_CB_METADATA).fifo_rd_ptr << 4));
                MATH(table_base = mailbox_read(ckernel::ThreadId::UnpackThreadId));
                cb_wait_front(SKV4_CB_QUERY, SKV4_TILES);
            }
            if constexpr(PHASE!=3) {
                if constexpr(PHASE==2) {
                    static_assert(SKV4_COARSE_OPERAND_BATCH == 24);
                    tile_regs_acquire();
#if SKV4_CODEGEN_READY_KEYS
                    if(first) copy_tile_to_dst_init_short_with_dt(SKV4_CB_DECODED_KEYS,SKV4_CB_NORMS);
                    else
#endif
                    copy_tile_to_dst_init_short_with_dt(SKV4_CB_PACKED_UPPER, SKV4_CB_NORMS);
                    copy_tile(SKV4_CB_NORMS, first / 24, 4);
                    // Matrix maps Q -> SrcB, K -> SrcA, unlike tile-copy.
                    reconfig_full_operand<SrcOrder::Reverse>(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS);
#if SKV4_CODEGEN_PAIRED
                    matmul_block_init(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS,1,2,1,SKV4_TILES);
#else
                    matmul_init(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS,1);
#endif
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_PAIRED
                    if(count>1) init_interval_pack<2>(mask_tiles * SKV4_MASK_SCORES);
#else
                    init_interval_pack(mask_tiles * SKV4_MASK_SCORES);
#endif
#else
                    pack_reconfig_data_format(SKV4_CB_LOWER_SCORE_TILES);
                    pack_init(SKV4_CB_LOWER_SCORE_TILES);
#endif
                }
                constexpr uint32_t width = 2;
                for(uint32_t local=0;local<count;local+=width) {
                    const uint32_t span = local+width <= count ? width : 1;
                    const uint32_t chunk=first+local;
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
                    uint32_t tp_CO_C_OPERAND_WAIT=skv_tick();
#endif
#endif
                    cb_wait_front(SKV4_CB_DECODED_KEYS, span * SKV4_TILES);
                    if constexpr(PHASE==2) {
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
                        skv_sum_CO_C_OPERAND_WAIT+=skv_tick()-tp_CO_C_OPERAND_WAIT;
#endif
#endif
#if !SKV4_CODEGEN_SELECT
                        cb_reserve_back(SKV4_CB_LOWER_SCORE_TILES,span);
                        cb_reserve_back(SKV4_CB_UPPER_SCORE_TILES,span);
#endif
                        if(local != 0) tile_regs_acquire();
                        if(chunk==0) {
                            // TopK-XL's first FPU output needs explicit clearing.
                            MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,
                                DST_ACCUM_MODE,clear_score,0,VectorMode::None));
                            if (span == 2)
#if SKV4_CODEGEN_PAIRED
                                MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,
                                    DST_ACCUM_MODE,clear_score,1,VectorMode::None));
#else
                                MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,
                                    DST_ACCUM_MODE,clear_score,2,VectorMode::None));
#endif
                            reconfig_full_operand<SrcOrder::Reverse>(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS);
                        }
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
                        uint32_t tp_CO_C_MATMUL=skv_tick();
#endif
#endif
#if SKV4_CODEGEN_PAIRED
                        if(span==2) {
                            // Blackhole v0.77 SEC0: A is the transposed BFP4
                            // key, and TILE_SIZE_A advances the second column
                            // in units of 16 bytes. Leave base offsets alone.
                            if(local==0) {
                                UNPACK({
                                    TT_SETDMAREG(0, LOWER_HALFWORD(SKV4_TILES*(576/16)),
                                                 0, LO_16(p_gpr_unpack::TILE_SIZE_A));
                                });
                            }
                            for(uint32_t kt=0;kt<SKV4_TILES;++kt)
                                matmul_block(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS,kt,kt,0,1,2,1,SKV4_TILES);
                            // Restore the native page stride before an odd
                            // tail, the next batch or the K512 sort.
                            if(local+3>=count) {
                                UNPACK({
                                    TT_SETDMAREG(0, LOWER_HALFWORD(576/16),
                                                 0, LO_16(p_gpr_unpack::TILE_SIZE_A));
                                });
                            }
                        } else {
                            matmul_init(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS,1);
                            for(uint32_t kt=0;kt<SKV4_TILES;++kt)
                                matmul_tiles(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS,kt,kt,0);
                        }
#else
                        for(uint32_t kt=0;kt<SKV4_TILES;++kt) matmul_tiles(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS,kt,kt,0);
                        if (span == 2)
                            for(uint32_t kt=0;kt<SKV4_TILES;++kt)
                                matmul_tiles(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS,kt,SKV4_TILES+kt,2);
#endif
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
                        skv_sum_CO_C_MATMUL+=skv_tick()-tp_CO_C_MATMUL;
                        uint32_t tp_CO_C_INTERVAL=skv_tick();
#endif
#endif
                        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,
                            DST_ACCUM_MODE,coarse_scale_interval,0,VectorMode::None,
                            table_base + chunk * 64,
                            chunk % 24, table_base + N * 2, span));
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
                        skv_sum_CO_C_INTERVAL+=skv_tick()-tp_CO_C_INTERVAL;
                        uint32_t tp_CO_C_PACK=skv_tick();
#endif
#endif
                        tile_regs_commit(); tile_regs_wait();
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_PAIRED
                        if(span==2) {
                            pack_untilize_dest<2, 2>(SKV4_CB_LOWER_INTERVALS, 1, chunk/2, 0);
                            pack_untilize_dest<2, 2>(SKV4_CB_UPPER_INTERVALS, 1, chunk/2, 2);
                        } else {
                            // Never emit the unused column into the mask tail.
                            init_interval_pack<1>(mask_tiles * SKV4_MASK_SCORES);
                            pack_untilize_dest<1, 1>(SKV4_CB_LOWER_INTERVALS, 1, chunk, 0);
                            pack_untilize_dest<1, 1>(SKV4_CB_UPPER_INTERVALS, 1, chunk, 2);
                        }
#else
                        pack_untilize_dest<1, 1>(SKV4_CB_LOWER_INTERVALS, 1, chunk, 0);
                        pack_untilize_dest<1, 1>(SKV4_CB_UPPER_INTERVALS, 1, chunk, 1);
                        if (span == 2) {
                            pack_untilize_dest<1, 1>(SKV4_CB_LOWER_INTERVALS, 1, chunk+1, 2);
                            pack_untilize_dest<1, 1>(SKV4_CB_UPPER_INTERVALS, 1, chunk+1, 3);
                        }
#endif
                        release_interval(local+span==count);
#else
                        pack_tile(0,SKV4_CB_LOWER_SCORE_TILES);
                        pack_tile(1,SKV4_CB_UPPER_SCORE_TILES);
                        if (span == 2) {
                            pack_tile(2,SKV4_CB_LOWER_SCORE_TILES);
                            pack_tile(3,SKV4_CB_UPPER_SCORE_TILES);
                        }
                        release_interval(local+span==count);
                        cb_push_back(SKV4_CB_LOWER_SCORE_TILES,span);
                        cb_push_back(SKV4_CB_UPPER_SCORE_TILES,span);
#endif
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
                        skv_sum_CO_C_PACK+=skv_tick()-tp_CO_C_PACK;
#endif
#endif
                    }
                    cb_pop_front(SKV4_CB_DECODED_KEYS, span * SKV4_TILES);
                }
#if SKV4_CODEGEN_SELECT
                pack_untilize_uninit(SKV4_CB_LOWER_INTERVALS);
#endif
            }
        }
    }
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
    skv_sum_CO_C_SCORE+=skv_tick()-tp_CO_C_SCORE;
#endif
#endif
    cb_pop_front(SKV4_CB_QUERY, SKV4_TILES); cb_pop_front(SKV4_CB_METADATA,1);
    cb_pop_front(SKV4_CB_NORMS, (N / 32 + 23) / 24);
#if SKV4_CODEGEN_SELECT
    cb_push_back(SKV4_CB_LOWER_INTERVALS, 1);
    cb_push_back(SKV4_CB_UPPER_INTERVALS, 1);
#if !SKV4_CODEGEN_DEBUG_HEADS
#if SKV4_PROFILE
    uint32_t tp_CO_C_LOCAL_TOPK=skv_tick();
#endif
#endif
    // The FPU scorer has released Dst and all score CBs. Same cores now sort
    // one head's complete cohort row; no additional program boundary.
    const uint32_t chunks = get_arg_val<uint32_t>(SKV4_ARG_RT_CHUNKS);
    const uint32_t tail = get_arg_val<uint32_t>(SKV4_ARG_RT_TAIL);
    const uint32_t cohort = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT);
    const uint32_t cohorts = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORTS);
    pack_reconfig_data_format(SKV4_CB_FRONTIER_VALUES);
    // Restore full-tile face geometry before publishing any TopK frontier.
    pack_init(SKV4_CB_FRONTIER_VALUES);
    tile_regs_acquire();
#if SKV4_CODEGEN_DEBUG_HEADS
#if SKV4_PROFILE
    uint32_t tp_CO_C_LOCAL_TOPK=skv_tick();
#endif
    topk_xl_separate_indices_row_major_init_static<0, 0>();
    fine_sort_chunk(0, chunks == 1 ? tail : 512, false);
    if (chunks == 1) {
        topk_xl_init<512, false>();
        topk_xl_rebuild<512, false>(0, false);
    }
    for (uint32_t chunk = 1; chunk < chunks; ++chunk) {
        fine_sort_chunk(2, chunk + 1 == chunks ? tail : 512, true);
        topk_xl_init<512, false>();
        topk_xl_merge<512, false>(0);
        topk_xl_rebuild<512, false>(0, false);
    }
    MATH(SFPU_UNARY_INIT(unused));
    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
        DST_SYNC_MODE, DST_ACCUM_MODE, global_positions, 0,
        VectorMode::None, get_arg_val<uint32_t>(SKV4_ARG_RT_BASE)));
#else
    const bool leaf = cohort && ((cohort & 1u) || cohort + 1 >= cohorts);
    // All score pages are ready together. Amortize both copy and sort
    // configuration over the eight FP32 Dst slots. Keep the previous
    // descending frontier live in slot zero on subsequent batches.
    cb_wait_front(SKV4_CB_LOCAL_SCORE_TILES, chunks);
    for (uint32_t first = 0; first < chunks;) {
        const uint32_t start = first ? 1 : 0;
        const uint32_t count = chunks - first < 8 - start ? chunks - first : 8 - start;
        const uint32_t last = start + count - 1;
        topk_xl_copy_tile_init(SKV4_CB_LOCAL_SCORE_TILES);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t block = first + i;
            topk_xl_copy_tile<512>(SKV4_CB_LOCAL_SCORE_TILES, start + i,
                                   block, block + 1 == chunks ? tail : 512);
        }
        topk_xl_init<512, true>();
        // Fold right to left. A fresh descending left run always
        // meets the preceding ascending result immediately to its right.
        const bool send = leaf && first + count == chunks;
        #pragma GCC unroll 1
        for (uint32_t i = last + 1; i != 0; --i) {
            const uint32_t dst = i - 1;
            coarse_fold(dst, dst >= start, dst != last, dst != 0 || send);
        }
        first += count;
    }
    cb_pop_front(SKV4_CB_LOCAL_SCORE_TILES, chunks);
#endif
#if SKV4_PROFILE
    skv_sum_CO_C_LOCAL_TOPK+=skv_tick()-tp_CO_C_LOCAL_TOPK;
    uint32_t tp_CO_C_TREE=skv_tick();
#endif
    for (uint32_t stride = 1; stride < cohorts; stride *= 2) {
        if (cohort % (2 * stride)) break;
        if (cohort + stride >= cohorts) continue;
#if SKV4_CODEGEN_DEBUG_HEADS
        // Keep our own frontier in Dst. Only the child's paired native packet
        // crosses NoC; no parent pack/reimport at intermediate levels.
        cb_wait_front(SKV4_CB_MERGE_VALUES, 1);
        topk_xl_copy_tile_init(SKV4_CB_MERGE_VALUES);
        topk_xl_copy_tile<512>(SKV4_CB_MERGE_VALUES, 2, 0, 512);
        cb_pop_front(SKV4_CB_MERGE_VALUES, 1);
        cb_wait_front(SKV4_CB_MERGE_INDICES, 1);
        topk_xl_copy_tile_init(SKV4_CB_MERGE_INDICES);
        topk_xl_copy_tile<512>(SKV4_CB_MERGE_INDICES, 3, 0, 512);
        cb_pop_front(SKV4_CB_MERGE_INDICES, 1);
        topk_xl_init<512, false>();
        topk_xl_rebuild<512, false>(2, true);
        topk_xl_merge<512, false>(0);
        topk_xl_rebuild<512, false>(0, false);
#else
        cb_wait_front(SKV4_CB_PEER_FRONTIERS, 1);
        topk_xl_copy_tile_init(SKV4_CB_PEER_FRONTIERS);
        topk_xl_copy_tile<512>(SKV4_CB_PEER_FRONTIERS, 1, 0, 512);
        cb_pop_front(SKV4_CB_PEER_FRONTIERS, 1);
        topk_xl_init<512, true>();
        // A non-root parent sends after this step if it cannot receive
        // another child at twice the current stride.
        const bool send = cohort && ((cohort & (2 * stride)) || cohort + 2 * stride >= cohorts);
        coarse_fold(0, false, true, send);
#endif
    }
#if SKV4_PROFILE
    skv_sum_CO_C_TREE+=skv_tick()-tp_CO_C_TREE;
#endif
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(SKV4_CB_FRONTIER_VALUES, 1);
    pack_reconfig_data_format(SKV4_CB_FRONTIER_VALUES);
    pack_tile(0, SKV4_CB_FRONTIER_VALUES);
    cb_push_back(SKV4_CB_FRONTIER_VALUES, 1);
#if SKV4_CODEGEN_DEBUG_HEADS
    cb_reserve_back(SKV4_CB_FRONTIER_INDICES, 1);
    pack_reconfig_data_format(SKV4_CB_FRONTIER_INDICES);
    pack_tile(1, SKV4_CB_FRONTIER_INDICES);
    cb_push_back(SKV4_CB_FRONTIER_INDICES, 1);
#endif
    tile_regs_release();

    // TopK no longer needs Dst. Prefetch all four local heads while the
    // parent cohorts finish reduction and distribute the four thresholds.
    reconfig_data_format_srca(SKV4_CB_UPPER_WORDS);
    copy_tile_init(SKV4_CB_UPPER_WORDS);
    pack_reconfig_data_format(SKV4_CB_MASK_WORDS);
    pack_init(SKV4_CB_MASK_WORDS);
    MATH(SFPU_UNARY_INIT(unused));
    cb_wait_front(SKV4_CB_UPPER_WORDS, 4 * mask_tiles);
    cb_reserve_back(SKV4_CB_MASK_WORDS, mask_tiles);
    uint32_t thresholds = 0;
    for (uint32_t block = 0; block < mask_tiles; ++block) {
        tile_regs_acquire();
        for (uint32_t h = 0; h < 4; ++h)
            copy_tile(SKV4_CB_UPPER_WORDS, h * mask_tiles + block, h);
        if (block == 0) {
            cb_wait_front(SKV4_CB_CONTROL, 1);
            UNPACK(mailbox_write(ckernel::ThreadId::MathThreadId,
                get_local_cb_interface(SKV4_CB_CONTROL).fifo_rd_ptr << 4));
            MATH(thresholds = mailbox_read(ckernel::ThreadId::UnpackThreadId));
        }
        const uint32_t left = N - block * SKV4_MASK_SCORES;
        const uint32_t vectors = left >= SKV4_MASK_SCORES ? 32 : 2 * ((left + 127) / 128);
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
            coarse_head_masks, 0, VectorMode::None, thresholds, vectors));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, SKV4_CB_MASK_WORDS);
        tile_regs_release();
    }
    cb_push_back(SKV4_CB_MASK_WORDS, mask_tiles);
    cb_pop_front(SKV4_CB_UPPER_WORDS, 4 * mask_tiles);
    cb_pop_front(SKV4_CB_CONTROL, 1);
#if SKV4_PROFILE
    DeviceTimestampedData("SKVA_CO_C_SCORE",skv_sum_CO_C_SCORE);
    DeviceTimestampedData("SKVA_CO_C_DECODE",skv_sum_CO_C_DECODE);
    DeviceTimestampedData("SKVA_CO_C_OPERAND_WAIT",skv_sum_CO_C_OPERAND_WAIT);
    DeviceTimestampedData("SKVA_CO_C_MATMUL",skv_sum_CO_C_MATMUL);
    DeviceTimestampedData("SKVA_CO_C_INTERVAL",skv_sum_CO_C_INTERVAL);
    DeviceTimestampedData("SKVA_CO_C_PACK",skv_sum_CO_C_PACK);
    DeviceTimestampedData("SKVA_CO_C_LOCAL_TOPK",skv_sum_CO_C_LOCAL_TOPK);
    DeviceTimestampedData("SKVA_CO_C_TREE",skv_sum_CO_C_TREE);
#endif
#endif
}
"""
        )
    )


def writer(*, cached=False, select, debug_heads, profile):
    """Construct this kernel from explicit semantic layout/schedule arguments."""
    if debug_heads and (not select):
        raise ValueError("debug head export requires selection")
    if profile and (not select):
        raise ValueError("Coarse endpoint profile requires selection")
    return (
        cpp_defines(CB)
        + f"#define SKV4_CODEGEN_READY_KEYS {int(cached)}\n"
        + semaphore_defines(SEM)
        + coarse_defines("writer", select=select, debug_heads=debug_heads)
        + profile_defines(profile=profile, select=select, debug_heads=debug_heads)
        + (
            r"""#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
#include "tools/profiler/kernel_profiler.hpp"
#endif
#endif
#include "api/dataflow/dataflow_api.h"
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
// fine-ingest-meter-v1
inline __attribute__((always_inline)) uint32_t skv_tick() {
    asm volatile("" ::: "memory");
    uint32_t t=*reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    asm volatile("" ::: "memory"); return t;
}
uint32_t skv_sum_CO_W_INTERVAL_COPY; uint32_t skv_end_CO_W_INTERVAL_COPY; bool skv_valid_CO_W_INTERVAL_COPY;
uint32_t skv_sum_CO_W_SCORE_ROUTE; uint32_t skv_end_CO_W_SCORE_ROUTE; bool skv_valid_CO_W_SCORE_ROUTE;
uint32_t skv_sum_CO_W_FRONTIER; uint32_t skv_end_CO_W_FRONTIER; bool skv_valid_CO_W_FRONTIER;
uint32_t skv_sum_CO_W_THRESHOLD; uint32_t skv_end_CO_W_THRESHOLD; bool skv_valid_CO_W_THRESHOLD;
uint32_t skv_sum_CO_W_MASK; uint32_t skv_end_CO_W_MASK; bool skv_valid_CO_W_MASK;
uint32_t skv_sum_CO_W_PREFIX; uint32_t skv_end_CO_W_PREFIX; bool skv_valid_CO_W_PREFIX;
uint32_t skv_sum_CO_W_EXPORT; uint32_t skv_end_CO_W_EXPORT; bool skv_valid_CO_W_EXPORT;
uint32_t skv_sum_CO_W_REPLAY_CLEANUP; uint32_t skv_end_CO_W_REPLAY_CLEANUP; bool skv_valid_CO_W_REPLAY_CLEANUP;
#endif
"""
            + DENSE_MASKS
            + r"""#endif
"""
            + ENTRY
            + r"""
#if SKV4_CODEGEN_SELECT
#if !SKV4_CODEGEN_READY_KEYS
    // The BRISC runs independently of the early packed reads. Every
    // 576B BFP4 page has a constant 64B header disjoint from row PACK.
    cb_reserve_back(SKV4_CB_HEADER_READY, 1);
    auto operand = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_DECODED_KEYS));
    const uint32_t pages = get_local_cb_interface(SKV4_CB_DECODED_KEYS).fifo_num_pages;
    for (uint32_t tile = 0; tile < pages; ++tile) {
"""
            + BFP4_HEADERS
            + r"""    }
    __sync_synchronize();
    cb_push_back(SKV4_CB_HEADER_READY, 1);
#endif
#if SKV4_PROFILE
    skv_sum_CO_W_INTERVAL_COPY=0;skv_sum_CO_W_SCORE_ROUTE=0;skv_sum_CO_W_FRONTIER=0;skv_sum_CO_W_THRESHOLD=0;skv_sum_CO_W_MASK=0;skv_sum_CO_W_PREFIX=0;skv_sum_CO_W_EXPORT=0;skv_sum_CO_W_REPLAY_CLEANUP=0;skv_valid_CO_W_INTERVAL_COPY=false;skv_valid_CO_W_SCORE_ROUTE=false;skv_valid_CO_W_FRONTIER=false;skv_valid_CO_W_THRESHOLD=false;skv_valid_CO_W_MASK=false;skv_valid_CO_W_PREFIX=false;skv_valid_CO_W_EXPORT=false;skv_valid_CO_W_REPLAY_CLEANUP=false;
#endif
    const uint32_t N = get_arg_val<uint32_t>(SKV4_ARG_RT_N);
    const uint32_t TOTAL = get_arg_val<uint32_t>(SKV4_ARG_RT_TOTAL);
    const uint32_t LIVE = get_arg_val<uint32_t>(SKV4_ARG_RT_LIVE);
    const uint32_t P = get_arg_val<uint32_t>(SKV4_ARG_RT_P);
    constexpr auto oa = TensorAccessorArgs<SKV4_ARG_CT_ACCESSORS>();
#if SKV4_CODEGEN_DEBUG_HEADS
    constexpr auto ha = TensorAccessorArgs<oa.next_compile_time_args_offset()>();
#endif
    const auto output = TensorAccessor(oa, get_arg_val<uint32_t>(SKV4_ARG_RT_OUTPUT), 4096);
#if SKV4_CODEGEN_DEBUG_HEADS
    const auto heads = TensorAccessor(ha, get_arg_val<uint32_t>(SKV4_ARG_RT_HEADS), P * 4);
#endif
    const uint32_t first_chunk = get_arg_val<uint32_t>(SKV4_ARG_RT_FIRST_CHUNK);
    const uint32_t base = get_arg_val<uint32_t>(SKV4_ARG_RT_BASE);
    const uint32_t cohort = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT);
    const uint32_t head = get_arg_val<uint32_t>(SKV4_ARG_RT_HEAD);
    const uint32_t worker = get_arg_val<uint32_t>(SKV4_ARG_RT_WORKER);
    const uint32_t workers = get_arg_val<uint32_t>(SKV4_ARG_RT_WORKERS);
    const uint32_t root_x = get_arg_val<uint32_t>(SKV4_ARG_RT_ROOT_X);
    const uint32_t root_y = get_arg_val<uint32_t>(SKV4_ARG_RT_ROOT_Y);
    const uint32_t parent_x = get_arg_val<uint32_t>(SKV4_ARG_RT_PARENT_X);
    const uint32_t parent_y = get_arg_val<uint32_t>(SKV4_ARG_RT_PARENT_Y);
    const uint32_t parent_level = get_arg_val<uint32_t>(SKV4_ARG_RT_PARENT_LEVEL);
#if SKV4_PROFILE
    uint32_t tp_CO_W_INTERVAL_COPY=skv_tick();
#endif
    cb_wait_front(SKV4_CB_LOWER_INTERVALS, 1);
    cb_wait_front(SKV4_CB_UPPER_INTERVALS, 1);
    const uint32_t lower_addr = get_read_ptr(SKV4_CB_LOWER_INTERVALS);
    const uint32_t mask_tiles = (N + SKV4_MASK_SCORES - 1) / SKV4_MASK_SCORES;
    const uint32_t pitch = mask_tiles * SKV4_MASK_SCORES;
    // This historical INTERVAL_COPY clock now covers readiness and tail padding.
    // Upper-mask readers already exclude padding. The lower threshold tree
    // consumes whole chunks, so neutralize only this shard's padded suffix.
    const uint32_t first_pos = first_chunk * 32;
    if (first_pos + N > LIVE) {
        auto lower = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(lower_addr);
        const uint32_t live = first_pos < LIVE ? LIVE - first_pos : 0;
        for (uint32_t h = 0; h < 4; ++h) {
            for (uint32_t pos = live; pos < N; ++pos) {
                lower[h * pitch + pos] = 0xff80;
            }
        }
    }
#else
    constexpr uint32_t CHUNKS = get_compile_time_arg_val(SKV4_ARG_CT_CHUNKS);
    constexpr auto oa = TensorAccessorArgs<SKV4_ARG_CT_ACCESSORS>();
    const auto output = TensorAccessor(oa, get_arg_val<uint32_t>(SKV4_ARG_RT_OUTPUT), 2048);
    const uint32_t first_chunk = get_arg_val<uint32_t>(SKV4_ARG_RT_FIRST_CHUNK);
    for (uint32_t chunk = 0; chunk < CHUNKS; ++chunk) {
        cb_wait_front(SKV4_CB_LOWER_SCORE_TILES, 1);
        cb_wait_front(SKV4_CB_UPPER_SCORE_TILES, 1);
        noc_async_write(get_read_ptr(SKV4_CB_LOWER_SCORE_TILES),
                        output.get_noc_addr((first_chunk + chunk) * 2), 2048);
        noc_async_write(get_read_ptr(SKV4_CB_UPPER_SCORE_TILES),
                        output.get_noc_addr((first_chunk + chunk) * 2 + 1), 2048);
        noc_async_write_barrier();
        cb_pop_front(SKV4_CB_LOWER_SCORE_TILES, 1);
        cb_pop_front(SKV4_CB_UPPER_SCORE_TILES, 1);
    }
#endif
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE
    skv_end_CO_W_INTERVAL_COPY=skv_tick(); skv_valid_CO_W_INTERVAL_COPY=true;
    skv_sum_CO_W_INTERVAL_COPY+=skv_end_CO_W_INTERVAL_COPY-tp_CO_W_INTERVAL_COPY;
    uint32_t tp_CO_W_SCORE_ROUTE=skv_tick();
#endif
    // Four large spans per worker feed the four head owners in this cohort.
    for (uint32_t h = 0; h < 4; ++h) {
        const uint32_t x = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT_PEERS + h * 2);
        const uint32_t y = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT_PEERS_Y + h * 2);
        uint32_t src = lower_addr + h * pitch * 2;
        uint32_t offset = first_chunk * 32 - base;
        uint32_t remaining = N;
        while (remaining) {
            const uint32_t in_page = offset & 511u;
            const uint32_t take = remaining < 512 - in_page
                ? remaining : 512 - in_page;
            const uint32_t dst = get_write_ptr(SKV4_CB_LOCAL_SCORE_TILES)
                + (offset / 512) * 2048 + in_page * 2;
            noc_async_write(src, get_noc_addr(x, y, dst), take * 2);
            src += take * 2;
            offset += take;
            remaining -= take;
#endif
        }
#if SKV4_CODEGEN_SELECT
    }
    noc_async_write_barrier();
    for (uint32_t h = 0; h < 4; ++h)
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT_PEERS + h * 2),
            get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT_PEERS_Y + h * 2), get_semaphore(SKV4_SEM_COHORT_SCORES_READY)), 1);
    /*@COARSE_FRONTIER_B*/
#if SKV4_PROFILE
    skv_end_CO_W_SCORE_ROUTE=skv_tick(); skv_valid_CO_W_SCORE_ROUTE=true;
    skv_sum_CO_W_SCORE_ROUTE+=skv_end_CO_W_SCORE_ROUTE-tp_CO_W_SCORE_ROUTE;
    uint32_t tp_CO_W_FRONTIER=skv_tick();
#endif
    cb_wait_front(SKV4_CB_FRONTIER_VALUES, 1);
#if SKV4_CODEGEN_DEBUG_HEADS
    cb_wait_front(SKV4_CB_FRONTIER_INDICES, 1);
#endif
    const uint32_t scratch = get_write_ptr(SKV4_CB_SELECTOR_SCRATCH);
    if (cohort) {
#if SKV4_CODEGEN_DEBUG_HEADS
        noc_async_read(get_noc_addr(get_read_ptr(SKV4_CB_FRONTIER_VALUES)), scratch, 1024);
        noc_async_read(get_noc_addr(get_read_ptr(SKV4_CB_FRONTIER_INDICES)), scratch + 1024, 2048);
        noc_async_read_barrier();
        noc_async_write(scratch, get_noc_addr(parent_x, parent_y,
            get_write_ptr(SKV4_CB_PEER_FRONTIERS) + parent_level * 3072), 3072);
#else
        // One packet carries the K512 scores in native 32-bit lanes.
        noc_async_write(get_read_ptr(SKV4_CB_FRONTIER_VALUES), get_noc_addr(parent_x, parent_y,
            get_write_ptr(SKV4_CB_PEER_FRONTIERS) + parent_level * 2048), 2048);
#endif
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(parent_x, parent_y,
            get_semaphore(SKV4_SEM_FRONTIER_LEVEL_0 + parent_level)), 1);
    } else {
#if SKV4_CODEGEN_DEBUG_HEADS
        auto native = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            get_read_ptr(SKV4_CB_FRONTIER_INDICES));
        auto positions = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        for (uint32_t debug_rank = 0; debug_rank < P; ++debug_rank) {
            const uint32_t debug_lane =
                (debug_rank >> 5) + ((debug_rank & 31u) << 4);
            positions[debug_rank] = native[debug_lane];
        }
        noc_async_write(scratch, heads.get_noc_addr(head), P * 4);
#else
        // The high half of each native 32-bit lane is the BF16 score.
#endif
        const uint32_t rank = P - 1;
        const uint32_t lane = (rank >> 5) + ((rank & 31u) << 4);
#if SKV4_CODEGEN_DEBUG_HEADS
        auto scores = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(
#else
        auto fused = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
#endif
            get_read_ptr(SKV4_CB_FRONTIER_VALUES));
        const uint32_t control = get_write_ptr(SKV4_CB_CONTROL);
        auto local = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(control);
#if SKV4_CODEGEN_DEBUG_HEADS
        local[head * 8] = scores[lane];
#else
        local[head * 8] = fused[lane] >> 16;
#endif
        noc_async_write(control + head * 16,
            get_noc_addr(root_x, root_y, control + head * 16), 16);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(root_x, root_y, get_semaphore(SKV4_SEM_THRESHOLD_HEADS_READY)), 1);
    }
    cb_pop_front(SKV4_CB_FRONTIER_VALUES, 1);
#if SKV4_CODEGEN_DEBUG_HEADS
    cb_pop_front(SKV4_CB_FRONTIER_INDICES, 1);
#endif
    /*@COARSE_FRONTIER_E*/
#if SKV4_PROFILE
    skv_end_CO_W_FRONTIER=skv_tick(); skv_valid_CO_W_FRONTIER=true;
    skv_sum_CO_W_FRONTIER+=skv_end_CO_W_FRONTIER-tp_CO_W_FRONTIER;
    uint32_t tp_CO_W_THRESHOLD=skv_tick();
#endif
    const uint32_t ids_control = get_write_ptr(SKV4_CB_WORKER_COUNTS);
    const uint32_t threshold_control = get_write_ptr(SKV4_CB_CONTROL);
    if (worker == 0) {
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_THRESHOLD_HEADS_READY)), 4);
        for (uint32_t w = 0; w < workers; ++w) {
            const uint32_t x = get_arg_val<uint32_t>(SKV4_ARG_RT_WORKER_PEERS + w * 2);
            const uint32_t y = get_arg_val<uint32_t>(SKV4_ARG_RT_WORKER_PEERS_Y + w * 2);
            noc_async_write(threshold_control,
                get_noc_addr(x, y, threshold_control), 64);
        }
        noc_async_write_barrier();
        for (uint32_t w = 0; w < workers; ++w)
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(SKV4_ARG_RT_WORKER_PEERS + w * 2),
                get_arg_val<uint32_t>(SKV4_ARG_RT_WORKER_PEERS_Y + w * 2), get_semaphore(SKV4_SEM_THRESHOLDS_READY)), 1);
    }
    noc_semaphore_wait_min(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_THRESHOLDS_READY)), 1);
#if SKV4_PROFILE
    skv_end_CO_W_THRESHOLD=skv_tick(); skv_valid_CO_W_THRESHOLD=true;
    skv_sum_CO_W_THRESHOLD+=skv_end_CO_W_THRESHOLD-tp_CO_W_THRESHOLD;
    uint32_t tp_CO_W_MASK=skv_tick();
#endif
    auto out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    const uint32_t first = first_chunk * 32;
    const uint32_t limit = first >= LIVE ? 0 :
        (first + N < LIVE ? N : LIVE - first);
    const uint32_t split = (N / 64) * 32;
    cb_wait_front(SKV4_CB_MASK_WORDS, mask_tiles);
    const uint32_t front_count = count_masks(0, split, limit);
    noc_semaphore_wait_min(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_MASK_REAR_READY)), 1);
    __sync_synchronize();
    const uint32_t rear_count = out[2];
    cb_pop_front(SKV4_CB_UPPER_INTERVALS, 1);
    cb_pop_front(SKV4_CB_LOWER_INTERVALS, 1);
#if SKV4_PROFILE
    skv_end_CO_W_MASK=skv_tick(); skv_valid_CO_W_MASK=true;
    skv_sum_CO_W_MASK+=skv_end_CO_W_MASK-tp_CO_W_MASK;
    uint32_t tp_CO_W_PREFIX=skv_tick();
#endif
    // Dense masks have known destinations, so publish them together with
    // the counts. No per-worker prefix reply or unaligned tag shift.
    auto count_slot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        ids_control + worker * 64);
    count_slot[0] = first;
    count_slot[1] = front_count;
    count_slot[2] = first + split;
    count_slot[3] = rear_count;
    noc_async_write(reinterpret_cast<uint32_t>(count_slot),
        get_noc_addr(root_x, root_y, ids_control + worker * 64), 16);
    const uint32_t header_bytes = SKV4_DIRECTORY_WORDS * 4;
    const uint32_t mask_data = get_read_ptr(SKV4_CB_MASK_WORDS);
    for (uint32_t copied = 0; copied < N / 2;) {
        const uint32_t logical = header_bytes + first / 2 + copied;
        const uint32_t left = 4096 - logical % 4096;
        const uint32_t bytes = N / 2 - copied < left ? N / 2 - copied : left;
        noc_async_write(mask_data + copied,
            output.get_noc_addr(logical / 4096) + logical % 4096, bytes);
        copied += bytes;
    }
    noc_async_write_barrier();
    cb_pop_front(SKV4_CB_MASK_WORDS, mask_tiles);
    noc_semaphore_inc(get_noc_addr(root_x, root_y, get_semaphore(SKV4_SEM_WORKER_COUNTS_READY)), 1);
    if (worker == 0) {
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_WORKER_COUNTS_READY)),
            workers);
        uint32_t total = 0;
        for (uint32_t w = 0; w < workers; ++w) {
            const auto slot = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(
                ids_control + w * 64);
            out[16 + 4 * w] = slot[0];
            total += slot[1];
            out[17 + 4 * w] = total;
            out[18 + 4 * w] = slot[2];
            total += slot[3];
            out[19 + 4 * w] = total;
        }
        out[0] = total;
        out[1] = workers * 2;
        out[2] = LIVE;
        out[3] = SKV4_DIRECTORY_WORDS + ((LIVE + 127) / 128) * 16;
    }
#if SKV4_PROFILE
    skv_end_CO_W_PREFIX=skv_tick(); skv_valid_CO_W_PREFIX=true;
    skv_sum_CO_W_PREFIX+=skv_end_CO_W_PREFIX-tp_CO_W_PREFIX;
    uint32_t tp_CO_W_EXPORT=skv_tick();
#endif
    if (worker == 0) {
        noc_async_write(scratch, output.get_noc_addr(0), 64 + 16 * workers);
        noc_async_write_barrier();
    }
    // Remote semaphore increments are non-posted NoC atomics.  A program may
    // otherwise report completion while they are still in flight and let the
    // following Fine/Stage1.5 program reuse the same L1 semaphore addresses.
#if SKV4_PROFILE
    uint32_t tp_CO_W_REPLAY_CLEANUP=skv_tick();
#endif
    /*@CO_W_REPLAY_CLEANUP_B*/
    noc_async_atomic_barrier();
    // Semaphores are persistent L1 state; ProgramDescriptor initial values
    // are not replay initialization.  the root joins all count packets,
    // so every local Stage-I dependency has completed before this reset.
    for (uint32_t sem = SKV4_SEM_COHORT_SCORES_READY; sem <= SKV4_SEM_MASK_REAR_READY; ++sem)
        noc_semaphore_set(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem)), 0);
    /*@CO_W_REPLAY_CLEANUP_E*/
#if SKV4_PROFILE
    skv_end_CO_W_REPLAY_CLEANUP=skv_tick(); skv_valid_CO_W_REPLAY_CLEANUP=true;
    skv_sum_CO_W_REPLAY_CLEANUP+=skv_end_CO_W_REPLAY_CLEANUP-tp_CO_W_REPLAY_CLEANUP;
    skv_end_CO_W_EXPORT=skv_tick(); skv_valid_CO_W_EXPORT=true;
    skv_sum_CO_W_EXPORT+=skv_end_CO_W_EXPORT-tp_CO_W_EXPORT;
    DeviceTimestampedData("SKVA_CO_W_INTERVAL_COPY",skv_sum_CO_W_INTERVAL_COPY);
    DeviceTimestampedData("SKVA_CO_W_SCORE_ROUTE",skv_sum_CO_W_SCORE_ROUTE);
    DeviceTimestampedData("SKVA_CO_W_FRONTIER",skv_sum_CO_W_FRONTIER);
    DeviceTimestampedData("SKVA_CO_W_THRESHOLD",skv_sum_CO_W_THRESHOLD);
    DeviceTimestampedData("SKVA_CO_W_MASK",skv_sum_CO_W_MASK);
    DeviceTimestampedData("SKVA_CO_W_PREFIX",skv_sum_CO_W_PREFIX);
    DeviceTimestampedData("SKVA_CO_W_EXPORT",skv_sum_CO_W_EXPORT);
    DeviceTimestampedData("SKVA_CO_W_REPLAY_CLEANUP",skv_sum_CO_W_REPLAY_CLEANUP);
    if(skv_valid_CO_W_INTERVAL_COPY) DeviceTimestampedData("SKVE_CO_W_INTERVAL_COPY",skv_end_CO_W_INTERVAL_COPY);
    if(skv_valid_CO_W_SCORE_ROUTE) DeviceTimestampedData("SKVE_CO_W_SCORE_ROUTE",skv_end_CO_W_SCORE_ROUTE);
    if(skv_valid_CO_W_FRONTIER) DeviceTimestampedData("SKVE_CO_W_FRONTIER",skv_end_CO_W_FRONTIER);
    if(skv_valid_CO_W_THRESHOLD) DeviceTimestampedData("SKVE_CO_W_THRESHOLD",skv_end_CO_W_THRESHOLD);
    if(skv_valid_CO_W_MASK) DeviceTimestampedData("SKVE_CO_W_MASK",skv_end_CO_W_MASK);
    if(skv_valid_CO_W_PREFIX) DeviceTimestampedData("SKVE_CO_W_PREFIX",skv_end_CO_W_PREFIX);
    if(skv_valid_CO_W_EXPORT) DeviceTimestampedData("SKVE_CO_W_EXPORT",skv_end_CO_W_EXPORT);
    if(skv_valid_CO_W_REPLAY_CLEANUP) DeviceTimestampedData("SKVE_CO_W_REPLAY_CLEANUP",skv_end_CO_W_REPLAY_CLEANUP);
#endif
}
#endif
"""
        )
    )
