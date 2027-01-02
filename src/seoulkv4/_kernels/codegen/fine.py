"""Explicit Fine source generation for packed input, live selection and diagnostics."""

from seoulkv4._kernels.codegen.stage1_loop import ENTRY
from seoulkv4._spec import FINE_BLOCK_ROWS, kernel_layout
from seoulkv4._kernels.codegen.dense_masks import ENUMERATE
from seoulkv4._kernels.common.mask_handoff import DIRECTORY_DEFINES
from seoulkv4._kernels.codegen.plane_tiles import (
    COMPACT_PAIR,
    COMPACT_PLANE,
    LEVEL_CONSTANTS,
)
from seoulkv4._kernels.codegen.compact_rows import GATHER
from seoulkv4._kernels.stage1_fine.abi import FineSemaphore as SEM
from seoulkv4._kernels.common.semaphore_layout import cpp_defines as semaphore_defines

from seoulkv4._kernels.stage1_fine.abi import FineCB as CB
from seoulkv4._kernels.common.cb_layout import cpp_defines

from seoulkv4._kernels.codegen.preprocessor import profile_defines
from seoulkv4._kernels.stage1_fine.abi import fine_defines
from seoulkv4._kernels.stage1_fine.score_routes import HOME, schedule


def reader(
    *,
    select,
    shared_upper,
    external_tags,
    dynamic,
    dual_risc,
    profile,
    direct_rows=False,
    head_dim=256,
    score_workers=HOME,
    partitions=0,
    direct_cids=False,
):
    """Construct this kernel from explicit semantic layout/schedule arguments."""
    if external_tags and (not select):
        raise ValueError("external tags require selection")
    if dynamic and (not external_tags):
        raise ValueError("dynamic count requires external tags")
    if dual_risc and (not (select and shared_upper)):
        raise ValueError("dual RISC requires shared upper and selection")
    if profile not in (
        "plain",
        "packed",
        "issue",
        "split",
        "fetch",
        "fetch_issue",
        "fetch_split",
        "cleanup",
    ):
        raise ValueError("unknown Fine diagnostic profile")
    if profile.startswith("fetch") and (not shared_upper or dual_risc):
        raise ValueError("fetch diagnostics require the isolated NCRISC control")
    if profile == "cleanup" and (not select):
        raise ValueError("cleanup clocks require the selector")
    return (
        f"#define SKV4_CODEGEN_DIRECT_ROWS {int(direct_rows)}\n"
        f"#define SKV4_CODEGEN_DIRECT_CIDS {int(direct_cids)}\n"
        f"#define SKV4_CODEGEN_PARTITIONS {partitions}\n"
        f"#define SKV4_FINE_BLOCK_ROWS {FINE_BLOCK_ROWS}\n"
        + kernel_layout(head_dim)
        + cpp_defines(CB)
        + semaphore_defines(SEM)
        + GATHER
        + DIRECTORY_DEFINES
        + fine_defines(
            "reader",
            select=select,
            dynamic=dynamic,
            dual_risc=dual_risc,
            direct_rows=direct_rows,
        )
        + profile_defines(
            profile=profile,
            select=select,
            external_tags=external_tags,
            dynamic=dynamic,
            shared_upper=shared_upper,
            dual_risc=dual_risc,
        )
        + (
            r"""#if SKV4_PROFILE_PACKED_CLOCKS
#include "tools/profiler/kernel_profiler.hpp"
#endif
#include "api/dataflow/dataflow_api.h"
"""
            + (schedule(score_workers) if direct_rows else "")
            + r"""
#if SKV4_PROFILE_PACKED_CLOCKS
// fine-ingest-meter-v1
inline __attribute__((always_inline)) uint32_t skv_tick() {
    asm volatile("" ::: "memory");
    uint32_t t=*reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    asm volatile("" ::: "memory"); return t;
}
uint32_t skv_sum_FP_R_IDS;
uint32_t skv_sum_FP_R_META_RESERVE;
uint32_t skv_sum_FP_R_TABLE_FETCH;
uint32_t skv_sum_FP_R_FIRST_PLANES_ISSUE;
uint32_t skv_sum_FP_R_TABLE_COMPACT;
uint32_t skv_sum_FP_R_QUERY;
uint32_t skv_sum_FP_R_RING_WAIT;
uint32_t skv_sum_FP_R_TAIL_ZERO;
uint32_t skv_sum_FP_R_PLANES_FETCH;
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_SELECT
#if !SKV4_CODEGEN_DUAL_RISC
#if SKV4_PROFILE_FETCH_GROUP
uint32_t skv_sum_FNR_LO_ISSUE, skv_end_FNR_LO_ISSUE; bool skv_valid_FNR_LO_ISSUE;
uint32_t skv_sum_FNR_HI_ISSUE, skv_end_FNR_HI_ISSUE; bool skv_valid_FNR_HI_ISSUE;
uint32_t skv_sum_FNR_MIXED_WAIT, skv_end_FNR_MIXED_WAIT; bool skv_valid_FNR_MIXED_WAIT;
uint32_t skv_sum_FNR_SHUFFLE, skv_end_FNR_SHUFFLE; bool skv_valid_FNR_SHUFFLE;
uint32_t skv_sum_FNR_LO_TAIL, skv_end_FNR_LO_TAIL; bool skv_valid_FNR_LO_TAIL;
uint32_t skv_sum_FNR_Q_FIRST_FENCE, skv_end_FNR_Q_FIRST_FENCE; bool skv_valid_FNR_Q_FIRST_FENCE;
#endif
#endif
#else
#if SKV4_PROFILE_FETCH_GROUP
uint32_t skv_sum_FNR_LO_ISSUE, skv_end_FNR_LO_ISSUE; bool skv_valid_FNR_LO_ISSUE;
uint32_t skv_sum_FNR_HI_ISSUE, skv_end_FNR_HI_ISSUE; bool skv_valid_FNR_HI_ISSUE;
uint32_t skv_sum_FNR_MIXED_WAIT, skv_end_FNR_MIXED_WAIT; bool skv_valid_FNR_MIXED_WAIT;
uint32_t skv_sum_FNR_SHUFFLE, skv_end_FNR_SHUFFLE; bool skv_valid_FNR_SHUFFLE;
uint32_t skv_sum_FNR_LO_TAIL, skv_end_FNR_LO_TAIL; bool skv_valid_FNR_LO_TAIL;
uint32_t skv_sum_FNR_Q_FIRST_FENCE, skv_end_FNR_Q_FIRST_FENCE; bool skv_valid_FNR_Q_FIRST_FENCE;
#endif
#endif
#endif
#endif
"""
            + ENTRY
            + r"""
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_SELECT
#if !SKV4_CODEGEN_DUAL_RISC
#if SKV4_PROFILE_FETCH_GROUP
    skv_sum_FNR_LO_ISSUE=0; skv_valid_FNR_LO_ISSUE=false;
    skv_sum_FNR_HI_ISSUE=0; skv_valid_FNR_HI_ISSUE=false;
    skv_sum_FNR_MIXED_WAIT=0; skv_valid_FNR_MIXED_WAIT=false;
    skv_sum_FNR_SHUFFLE=0; skv_valid_FNR_SHUFFLE=false;
    skv_sum_FNR_LO_TAIL=0; skv_valid_FNR_LO_TAIL=false;
    skv_sum_FNR_Q_FIRST_FENCE=0; skv_valid_FNR_Q_FIRST_FENCE=false;
    uint32_t fnr_misses=0;
#endif
#endif
#else
#if SKV4_PROFILE_FETCH_GROUP
    skv_sum_FNR_LO_ISSUE=0; skv_valid_FNR_LO_ISSUE=false;
    skv_sum_FNR_HI_ISSUE=0; skv_valid_FNR_HI_ISSUE=false;
    skv_sum_FNR_MIXED_WAIT=0; skv_valid_FNR_MIXED_WAIT=false;
    skv_sum_FNR_SHUFFLE=0; skv_valid_FNR_SHUFFLE=false;
    skv_sum_FNR_LO_TAIL=0; skv_valid_FNR_LO_TAIL=false;
    skv_sum_FNR_Q_FIRST_FENCE=0; skv_valid_FNR_Q_FIRST_FENCE=false;
    uint32_t fnr_misses=0;
#endif
#endif
#endif
    DeviceTimestampedData("SKV_FP_READER_B", 0);
    skv_sum_FP_R_IDS=0;skv_sum_FP_R_META_RESERVE=0;skv_sum_FP_R_TABLE_FETCH=0;skv_sum_FP_R_FIRST_PLANES_ISSUE=0;skv_sum_FP_R_TABLE_COMPACT=0;skv_sum_FP_R_QUERY=0;skv_sum_FP_R_RING_WAIT=0;skv_sum_FP_R_TAIL_ZERO=0;skv_sum_FP_R_PLANES_FETCH=0;
#endif
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
    constexpr uint32_t MAX_LOCAL = get_compile_time_arg_val(SKV4_ARG_CT_CAPACITY);
#else
    constexpr uint32_t LIVE = get_compile_time_arg_val(SKV4_ARG_CT_CAPACITY);
    constexpr uint32_t CHUNKS = get_compile_time_arg_val(SKV4_ARG_CT_CHUNKS);
#endif
#else
    constexpr uint32_t LIVE = get_compile_time_arg_val(SKV4_ARG_CT_CAPACITY);
    constexpr uint32_t CHUNKS = get_compile_time_arg_val(SKV4_ARG_CT_CHUNKS);
#endif
    constexpr auto ua = TensorAccessorArgs<SKV4_ARG_CT_ACCESSORS>();
#else
    constexpr uint32_t LIVE = get_compile_time_arg_val(SKV4_ARG_CT_CAPACITY);
    constexpr uint32_t CHUNKS = (LIVE + 31) / 32;
    constexpr auto ua = TensorAccessorArgs<SKV4_ARG_CT_ACCESSORS>();
#endif
    constexpr auto la = TensorAccessorArgs<ua.next_compile_time_args_offset()>();
    constexpr auto ta = TensorAccessorArgs<la.next_compile_time_args_offset()>();
    constexpr auto ia = TensorAccessorArgs<ta.next_compile_time_args_offset()>();
    constexpr auto qa = TensorAccessorArgs<ia.next_compile_time_args_offset()>();
#if !SKV4_CODEGEN_DUAL_RISC
#if SKV4_CODEGEN_SHARED_UPPER
    const auto upper = TensorAccessor(ua, get_arg_val<uint32_t>(SKV4_ARG_RT_UPPER), 16 * SKV4_DIM);
#else
    const auto upper = TensorAccessor(ua, get_arg_val<uint32_t>(SKV4_ARG_RT_UPPER), 64);
#endif
#endif
#if SKV4_CODEGEN_DIRECT_CIDS
    // BRISC uses the first 32 upper blocks. NCRISC owns the rest until
    // the last input is published to the scoring TRISCs.
    PlaneGather<SKV4_PLANE, SKV4_FINE_BLOCK_ROWS, 64> gather(
        get_write_ptr(SKV4_CB_UNION_SCRATCH) + 32 * 8 * SKV4_DIM);
#else
    PlaneGather<SKV4_PLANE, SKV4_FINE_BLOCK_ROWS, 64> gather(get_write_ptr(SKV4_CB_ROW_SCRATCH));
#endif
#if !SKV4_CODEGEN_DIRECT_ROWS
    const auto lower = TensorAccessor(la, get_arg_val<uint32_t>(SKV4_ARG_RT_LOWER), gather.block_bytes);
    const auto tables = TensorAccessor(ta, get_arg_val<uint32_t>(SKV4_ARG_RT_TABLES), 64);
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
    const auto ids = TensorAccessor(ia, get_arg_val<uint32_t>(SKV4_ARG_RT_IDS), 4096);
#else
    const auto ids = TensorAccessor(ia, get_arg_val<uint32_t>(SKV4_ARG_RT_IDS), 64);
#endif
#else
    const auto ids = TensorAccessor(ia, get_arg_val<uint32_t>(SKV4_ARG_RT_IDS), 64);
#endif
    const auto query = TensorAccessor(qa, get_arg_val<uint32_t>(SKV4_ARG_RT_QUERY), 2048);
#endif
    const uint32_t ip = get_write_ptr(SKV4_CB_SELECTED_TAGS);
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_SELECT
#if !SKV4_CODEGEN_DUAL_RISC
    const uint32_t upper_cache = get_write_ptr(SKV4_CB_UPPER_CACHE);
    uint32_t cached_upper_block = 0xffffffffu;
#endif
#else
    const uint32_t upper_cache = get_write_ptr(SKV4_CB_UPPER_CACHE);
    uint32_t cached_upper_block = 0xffffffffu;
#endif
#endif
    auto selected = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ip);
#if SKV4_CODEGEN_DYNAMIC
    // Consume the directory and masks before filling this same page with
    // scales. Only selected[] survives into the upper reader and scorer.
#if SKV4_CODEGEN_DIRECT_ROWS
    cb_reserve_back(SKV4_CB_SCALES, MAX_LOCAL / 32);
#else
    cb_reserve_back(SKV4_CB_SCALES, 1);
#endif
    const uint32_t meta = get_write_ptr(SKV4_CB_SCALES);
#endif
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
#if SKV4_CODEGEN_DIRECT_ROWS
    // Only tail lanes can move. Fetch just the remote counts elsewhere.
    // The chosen directory and its masks expire before CB6 holds scales.
    const uint32_t lane = get_arg_val<uint32_t>(SKV4_ARG_RT_WORKER);
    const uint32_t slot = get_arg_val<uint32_t>(SKV4_ARG_RT_SLOT);
    constexpr uint32_t bytes = SKV4_DIRECTORY_WORDS * 4;
#pragma GCC unroll 4
    for (uint32_t i = 0; i < active_slots; ++i) {
        const auto source = TensorAccessor(ia, get_arg_val<uint32_t>(SKV4_ARG_RT_ALL_IDS+i), 4096);
        noc_async_read(source.get_noc_addr(0), meta + i*bytes,
                       i == slot || lane >= min_workers ? bytes : 64);
    }
    noc_async_read_barrier();
    auto all = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta);
    auto hdr = all + slot * SKV4_DIRECTORY_WORDS;
    const uint32_t selector_live = hdr[0];
    const uint32_t selector_chunks = (selector_live + 31) / 32;
    auto tiles = [&](uint32_t i) { return i < active_slots ? (all[i*SKV4_DIRECTORY_WORDS]+31)/32 : 0; };
    const auto plan = score_plan(tiles(0), tiles(1), tiles(2), tiles(3), slot, lane);
    const uint32_t own = plan.own, score_slot = plan.slot;
    const uint32_t WORKER = plan.rank, WORKERS = plan.workers;
    const uint32_t directory_addr = meta + score_slot*bytes;
    auto directory = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(directory_addr);
    const auto ids = TensorAccessor(ia, get_arg_val<uint32_t>(SKV4_ARG_RT_ALL_IDS+score_slot), 4096);
    const auto lower = TensorAccessor(la, get_arg_val<uint32_t>(SKV4_ARG_RT_ALL_LOWER+score_slot), gather.block_bytes);
    const auto tables = TensorAccessor(ta, get_arg_val<uint32_t>(SKV4_ARG_RT_ALL_TABLES+score_slot), 64);
    const auto query = TensorAccessor(qa, get_arg_val<uint32_t>(SKV4_ARG_RT_ALL_QUERY+score_slot), 2048);
    const uint32_t TOTAL_LIVE = directory[0];
    const uint32_t TOTAL_CHUNKS = (TOTAL_LIVE + 31) / 32;
#else
    const uint32_t directory_addr = meta;
    auto directory = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(directory_addr);
    noc_async_read(ids.get_noc_addr(0), directory_addr, SKV4_DIRECTORY_WORDS * 4);
    noc_async_read_barrier();
    const uint32_t TOTAL_LIVE = directory[0];
    const uint32_t TOTAL_CHUNKS = (TOTAL_LIVE + 31) / 32;
    const uint32_t WORKER = get_arg_val<uint32_t>(SKV4_ARG_RT_WORKER);
    const uint32_t WORKERS = get_arg_val<uint32_t>(SKV4_ARG_RT_WORKERS);
#endif
    const uint32_t FIRST_CHUNK = TOTAL_CHUNKS * WORKER / WORKERS;
    const uint32_t END_CHUNK = TOTAL_CHUNKS * (WORKER + 1) / WORKERS;
    const uint32_t FIRST = FIRST_CHUNK * 32;
    const uint32_t CHUNKS = END_CHUNK - FIRST_CHUNK;
    const uint32_t LOCAL_PADDED = CHUNKS * 32;
    const uint32_t LIVE = TOTAL_LIVE > FIRST
        ? (TOTAL_LIVE - FIRST < LOCAL_PADDED ? TOTAL_LIVE - FIRST : LOCAL_PADDED)
        : 0;
    const uint32_t COHORT = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT);
#if SKV4_CODEGEN_DIRECT_ROWS
    // Release BRISC before enumeration posts any upper-plane jobs.
    cb_reserve_back(SKV4_CB_SCORE_ROUTE, 1);
    auto route = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_SCORE_ROUTE));
    route[0] = selector_live;
    route[1] = hdr[3];
    route[2] = FIRST_CHUNK;
    route[3] = END_CHUNK;
    route[4] = TOTAL_CHUNKS;
    route[5] = WORKER;
    route[6] = WORKERS;
#if SKV4_CODEGEN_PARTITIONS
    route[7] = SKV4_CODEGEN_PARTITIONS;
#else
    route[7] = home_count(score_slot) / 4;
#endif
    route[8] = score_slot;
    route[9] = slot;  // The union always uses the original selector group.
    __sync_synchronize();
    cb_push_back(SKV4_CB_SCORE_ROUTE, 1);
#if SKV4_PROFILE_PACKED_CLOCKS
    const uint32_t assignment = (slot<<28) | (lane<<23) | (score_slot<<21) | (WORKER<<15) | (WORKERS<<9) | CHUNKS;
    DeviceTimestampedData("FN_CROSS", assignment);
#endif
#if SKV4_CODEGEN_PARTITIONS
    constexpr uint32_t groups = SKV4_CODEGEN_PARTITIONS;
    // The full physical tree still merges a sentinel-only final cohort.
    const uint32_t COHORT_FIRST_CHUNK = COHORT < groups ? selector_chunks * COHORT / groups : 0;
    const uint32_t COHORT_END_CHUNK = COHORT < groups ? selector_chunks * (COHORT + 1) / groups : 0;
#else
    const uint32_t groups = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORTS);
    const uint32_t COHORT_FIRST_CHUNK = selector_chunks * COHORT / groups;
    const uint32_t COHORT_END_CHUNK = selector_chunks * (COHORT + 1) / groups;
#endif
#else
    const uint32_t COHORT_FIRST_CHUNK = TOTAL_CHUNKS * (COHORT * 4) / WORKERS;
    const uint32_t COHORT_END_CHUNK = TOTAL_CHUNKS * ((COHORT + 1) * 4) / WORKERS;
#endif
    const uint32_t COHORT_BASE = COHORT_FIRST_CHUNK * 32;
    // Every cohort participates in the K512 tree. When it owns no rows,
    // supply one negative-infinity row without changing the live partition.
    const bool empty_cohort = COHORT_END_CHUNK == COHORT_FIRST_CHUNK;
    const uint32_t COHORT_WIDTH = empty_cohort ? 32 : (COHORT_END_CHUNK - COHORT_FIRST_CHUNK) * 32;
#endif
#endif
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
    uint32_t tp_FP_R_IDS=skv_tick();
#endif
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DIRECT_ROWS
    if (CHUNKS) cb_reserve_back(SKV4_CB_SELECTED_TAGS, CHUNKS);
#endif
#if SKV4_CODEGEN_DYNAMIC
"""
            + ENUMERATE
            + r"""#else
    uint32_t copied_ids = 0;
    constexpr uint32_t ID_BYTES = CHUNKS * 32 * 4;
    while (copied_ids < ID_BYTES) {
        const uint32_t logical = (16 + get_arg_val<uint32_t>(SKV4_ARG_RT_FIRST)) * 4 + copied_ids;
        const uint32_t page_left = 4096 - logical % 4096;
        const uint32_t bytes = ID_BYTES - copied_ids < page_left
            ? ID_BYTES - copied_ids : page_left;
        noc_async_read(ids.get_noc_addr(logical / 4096) + logical % 4096,
                       ip + copied_ids, bytes);
        copied_ids += bytes;
    }
    noc_async_read_barrier();
#endif
#else
    for (uint32_t page = 0; page < CHUNKS * 2; ++page) {
        noc_async_read(ids.get_noc_addr(get_arg_val<uint32_t>(SKV4_ARG_RT_FIRST) / 16 + page), ip + page * 64, 64);
    }
    noc_async_read_barrier();
#endif
#else
    for (uint32_t page = 0; page < CHUNKS * 2; ++page) {
        noc_async_read(ids.get_noc_addr(get_arg_val<uint32_t>(SKV4_ARG_RT_FIRST) / 16 + page), ip + page * 64, 64);
    }
    noc_async_read_barrier();
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_R_IDS+=skv_tick()-tp_FP_R_IDS;
    uint32_t tp_FP_R_META_RESERVE=skv_tick();
#endif
#if !SKV4_CODEGEN_DYNAMIC
    cb_reserve_back(SKV4_CB_SCALES, 1);
    const uint32_t meta = get_write_ptr(SKV4_CB_SCALES);
#endif
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
    const uint32_t PADDED = CHUNKS * 32;
    constexpr uint32_t CACHE_OFF = MAX_LOCAL * 4;
#else
    constexpr uint32_t PADDED = CHUNKS * 32;
    constexpr uint32_t CACHE_OFF = PADDED * 4;
#endif
#else
    constexpr uint32_t PADDED = CHUNKS * 32;
    constexpr uint32_t CACHE_OFF = PADDED * 4;
#endif
#else
    constexpr uint32_t PADDED = CHUNKS * 32;
    constexpr uint32_t CACHE_OFF = PADDED * 4;
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_R_META_RESERVE+=skv_tick()-tp_FP_R_META_RESERVE;
    uint32_t tp_FP_R_TABLE_FETCH=skv_tick();
#endif
#if SKV4_CODEGEN_DYNAMIC
    // Dense-mask enumeration is ascending. Cache the inclusive span of
    // 512-centroid scale pages, including any gaps, then use direct indices.
    const uint32_t first_scale = LIVE ? (selected[0] & 0x0fffffffu) >> 9 : 0;
    const uint32_t end_scale = LIVE ? ((selected[LIVE - 1] & 0x0fffffffu) >> 9) + 1 : 0;
    for (uint32_t page = first_scale; page < end_scale; ++page) {
        const uint32_t slot = page - first_scale;
        noc_async_read(tables.get_noc_addr(page), meta + CACHE_OFF + slot * 64, 64);
        if ((slot & 31u) == 31u) noc_async_read_barrier();
    }
    noc_async_read_barrier();
#else
    // Read scale pages from the compact group table into a run-coalesced cache.
    // Each FP32 entry applies to 32 physical centroids, and one 64-B page therefore
    // covers 512 centroids. IDs are ascending in production, so each page is
    // fetched once; arbitrary diagnostic order remains correct and merely
    // refetches a page.
    // Store the selected scale word in the future output slot. Each index
    // is consumed exactly once before the table overwrites that slot.
    auto page_index = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta);
    uint32_t page_count = 0;
    uint32_t last_page = 0xffffffffu;
    for (uint32_t key = 0; key < LIVE; ++key) {
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
        const uint32_t page = (selected[key] & 0x0fffffffu) / 512;
#else
        const uint32_t page = selected[key] / 512;
#endif
#else
        const uint32_t page = selected[key] / 512;
#endif
        if (page != last_page) {
            noc_async_read(tables.get_noc_addr(page),
                meta + CACHE_OFF + page_count * 64, 64);
            ++page_count;
            last_page = page;
            if ((page_count & 31u) == 0) noc_async_read_barrier();
        }
        page_index[key] = (page_count - 1) * 16 + ((selected[key] >> 5) & 15u);
    }
    noc_async_read_barrier();
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_R_TABLE_FETCH+=skv_tick()-tp_FP_R_TABLE_FETCH;
#endif
#if SKV4_CODEGEN_DYNAMIC
#if SKV4_CODEGEN_DUAL_RISC
#define SKV4_CODEGEN_ISSUE_DURING_ENUMERATION 1
#else
#define SKV4_CODEGEN_ISSUE_DURING_ENUMERATION 0
#endif
#else
#define SKV4_CODEGEN_ISSUE_DURING_ENUMERATION 0
#endif
#if SKV4_CODEGEN_ISSUE_DURING_ENUMERATION
#if SKV4_PROFILE_PACKED_CLOCKS
    // First issue is part of enumeration in the live dual-reader kernel.
    uint32_t tp_FP_R_TABLE_COMPACT=skv_tick();
#endif
#else
#if SKV4_PROFILE_PACKED_CLOCKS
    uint32_t tp_FP_R_FIRST_PLANES_ISSUE=skv_tick();
#endif
    // Prefetch first residual-plane chunk. Its DMA can progress while this
    // NCRISC compacts the already-resident scale cache below.
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
    if (CHUNKS) {
#endif
#endif
#endif
        cb_reserve_back(SKV4_CB_PACKED_KEY_PLANES, 1);
        const uint32_t first_tile = get_write_ptr(SKV4_CB_PACKED_KEY_PLANES);
    if (32 > LIVE) {
        auto words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(first_tile);
        for (uint32_t i = 0; i < 1024; ++i) words[i] = 0;
    }
    for (uint32_t row = 0; row < 32 && row < LIVE; ++row) {
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
        const uint32_t key = selected[row] & 0x0fffffffu;
#else
        const uint32_t key = selected[row];
#endif
#else
        const uint32_t key = selected[row];
#endif
        [[maybe_unused]] const uint32_t dst = first_tile + (row / 16) * 2048 + (row % 16) * 64;
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_SELECT
#if !SKV4_CODEGEN_DUAL_RISC
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
        { const uint32_t sample = skv_tick();
#endif
#endif
#endif
#else
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
        { const uint32_t sample = skv_tick();
#endif
#endif
#endif
#endif
        gather.issue(lower, key, row);
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_SELECT
#if !SKV4_CODEGEN_DUAL_RISC
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
            skv_end_FNR_LO_ISSUE=skv_tick(); skv_valid_FNR_LO_ISSUE=true;
            skv_sum_FNR_LO_ISSUE+=skv_end_FNR_LO_ISSUE-sample;
        }
#endif
#endif
        {
            const uint32_t block = key >> 5;
            if (block != cached_upper_block) {
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                { const uint32_t sample = skv_tick();
#endif
#endif
                noc_async_read(upper.get_noc_addr(block >> 1) + (block & 1u) * 8 * SKV4_DIM,
                               upper_cache, 8 * SKV4_DIM);
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                    skv_end_FNR_HI_ISSUE=skv_tick(); skv_valid_FNR_HI_ISSUE=true;
                    skv_sum_FNR_HI_ISSUE+=skv_end_FNR_HI_ISSUE-sample; ++fnr_misses;
                }
                { const uint32_t sample = skv_tick();
#endif
#endif
                noc_async_read_barrier();
                cached_upper_block = block;
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                    skv_end_FNR_MIXED_WAIT=skv_tick(); skv_valid_FNR_MIXED_WAIT=true;
                    skv_sum_FNR_MIXED_WAIT+=skv_end_FNR_MIXED_WAIT-sample;
#endif
#endif
#endif
#else
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
            skv_end_FNR_LO_ISSUE=skv_tick(); skv_valid_FNR_LO_ISSUE=true;
            skv_sum_FNR_LO_ISSUE+=skv_end_FNR_LO_ISSUE-sample;
        }
#endif
#endif
        {
            const uint32_t block = key >> 5;
            if (block != cached_upper_block) {
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                { const uint32_t sample = skv_tick();
#endif
#endif
                noc_async_read(upper.get_noc_addr(block >> 1) + (block & 1u) * 8 * SKV4_DIM,
                               upper_cache, 8 * SKV4_DIM);
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                    skv_end_FNR_HI_ISSUE=skv_tick(); skv_valid_FNR_HI_ISSUE=true;
                    skv_sum_FNR_HI_ISSUE+=skv_end_FNR_HI_ISSUE-sample; ++fnr_misses;
                }
                { const uint32_t sample = skv_tick();
#endif
#endif
                noc_async_read_barrier();
                cached_upper_block = block;
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                    skv_end_FNR_MIXED_WAIT=skv_tick(); skv_valid_FNR_MIXED_WAIT=true;
                    skv_sum_FNR_MIXED_WAIT+=skv_end_FNR_MIXED_WAIT-sample;
#endif
#endif
            }
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
            }
            { const uint32_t sample = skv_tick();
#endif
#endif
            const auto src = reinterpret_cast<const tt_l1_ptr uint32_t*>(upper_cache);
            auto out = reinterpret_cast<tt_l1_ptr uint32_t*>(dst + 1024);
            const uint32_t k = key & 31u;
            const uint32_t base = (k / 16) * 64 + (k % 16) * 2;
            #pragma GCC unroll 4
            for (uint32_t group = 0; group < SKV4_DIM / 64; ++group) {
                out[group * 4] = src[base + group * 128];
                out[group * 4 + 1] = src[base + group * 128 + 1];
                out[group * 4 + 2] = src[base + group * 128 + 32];
                out[group * 4 + 3] = src[base + group * 128 + 33];
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
            }
                skv_end_FNR_SHUFFLE=skv_tick(); skv_valid_FNR_SHUFFLE=true;
                skv_sum_FNR_SHUFFLE+=skv_end_FNR_SHUFFLE-sample;
#endif
#endif
            }
        }
#endif
#else
        noc_async_read(upper.get_noc_addr(key), dst + 1024, 64);
#endif
    }
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if !SKV4_CODEGEN_DYNAMIC
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_DUAL_RISC
    skv_sum_FP_R_FIRST_PLANES_ISSUE+=skv_tick()-tp_FP_R_FIRST_PLANES_ISSUE;
    uint32_t tp_FP_R_TABLE_COMPACT=skv_tick();
#else
#if SKV4_PROFILE_FETCH_GROUP
            }
            { const uint32_t sample = skv_tick();
#endif
#endif
#else
    skv_sum_FP_R_FIRST_PLANES_ISSUE+=skv_tick()-tp_FP_R_FIRST_PLANES_ISSUE;
    uint32_t tp_FP_R_TABLE_COMPACT=skv_tick();
#endif
#endif
#endif
#else
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_DUAL_RISC
    skv_sum_FP_R_FIRST_PLANES_ISSUE+=skv_tick()-tp_FP_R_FIRST_PLANES_ISSUE;
    uint32_t tp_FP_R_TABLE_COMPACT=skv_tick();
#else
#if SKV4_PROFILE_FETCH_GROUP
            }
            { const uint32_t sample = skv_tick();
#endif
#endif
#else
    skv_sum_FP_R_FIRST_PLANES_ISSUE+=skv_tick()-tp_FP_R_FIRST_PLANES_ISSUE;
    uint32_t tp_FP_R_TABLE_COMPACT=skv_tick();
#endif
#endif
#endif
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_DUAL_RISC
    // Zeroed tail and the descriptor must drain before BRISC sees the job.
    cb_reserve_back(SKV4_CB_UPPER_JOB, 1);
    auto job = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_UPPER_JOB));
    job[0] = first_tile;
    job[1] = 0;
    job[2] = LIVE < 32 ? LIVE : 32;
    __sync_synchronize();
    cb_push_back(SKV4_CB_UPPER_JOB, 1);
#else
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
            }
                { const uint32_t sample = skv_tick();
#endif
#endif
#endif
#endif
            const auto src = reinterpret_cast<const tt_l1_ptr uint32_t*>(upper_cache);
            auto out = reinterpret_cast<tt_l1_ptr uint32_t*>(dst + 1024);
            const uint32_t k = key & 31u;
            const uint32_t base = (k / 16) * 64 + (k % 16) * 2;
            #pragma GCC unroll 4
            for (uint32_t group = 0; group < SKV4_DIM / 64; ++group) {
                out[group * 4] = src[base + group * 128];
                out[group * 4 + 1] = src[base + group * 128 + 1];
                out[group * 4 + 2] = src[base + group * 128 + 32];
                out[group * 4 + 3] = src[base + group * 128 + 33];
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
            }
                skv_end_FNR_SHUFFLE=skv_tick(); skv_valid_FNR_SHUFFLE=true;
                skv_sum_FNR_SHUFFLE+=skv_end_FNR_SHUFFLE-sample;
#endif
#endif
            }
        }
    }
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if !SKV4_CODEGEN_DYNAMIC
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_R_FIRST_PLANES_ISSUE+=skv_tick()-tp_FP_R_FIRST_PLANES_ISSUE;
    uint32_t tp_FP_R_TABLE_COMPACT=skv_tick();
#endif
#endif
#else
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_R_FIRST_PLANES_ISSUE+=skv_tick()-tp_FP_R_FIRST_PLANES_ISSUE;
    uint32_t tp_FP_R_TABLE_COMPACT=skv_tick();
#endif
#endif
#endif
#endif
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
    }
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_R_FIRST_PLANES_ISSUE+=skv_tick()-tp_FP_R_FIRST_PLANES_ISSUE;
    uint32_t tp_FP_R_TABLE_COMPACT=skv_tick();
#endif
#endif
#endif
#else
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_R_FIRST_PLANES_ISSUE+=skv_tick()-tp_FP_R_FIRST_PLANES_ISSUE;
    uint32_t tp_FP_R_TABLE_COMPACT=skv_tick();
#endif
#endif
#endif
#if SKV4_CODEGEN_DYNAMIC
    noc_async_write_barrier();
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_R_TABLE_COMPACT+=skv_tick()-tp_FP_R_TABLE_COMPACT;
    const uint32_t query_issue=skv_tick();
#endif
    // Gather Q while the reader builds the per-candidate scale operand.
    cb_reserve_back(SKV4_CB_QUERY, SKV4_TILES);
    for (uint32_t t = 0; t < SKV4_TILES; ++t) {
        const uint64_t src = query.get_noc_addr(t);
        const uint32_t dst = get_write_ptr(SKV4_CB_QUERY) + t * 256;
        noc_async_read(src, dst, 128);
        noc_async_read(src + 512, dst + 128, 128);
    }
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_R_QUERY+=skv_tick()-query_issue;
    tp_FP_R_TABLE_COMPACT=skv_tick();
#endif
    auto table_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta);
    auto cached_pages = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        meta + CACHE_OFF);
#if SKV4_CODEGEN_DYNAMIC
    auto scale_slot = [first_scale](uint32_t tag) {
        return ((tag & 0x0fffffffu) >> 5) - first_scale * 16;
    };
    uint32_t dst_scale = 0;
    for (; dst_scale+4 <= LIVE; dst_scale+=4) {
        const uint32_t a = selected[dst_scale], b = selected[dst_scale+1];
        const uint32_t c = selected[dst_scale+2], d = selected[dst_scale+3];
        const uint32_t x = cached_pages[scale_slot(a)], y = cached_pages[scale_slot(b)];
        const uint32_t z = cached_pages[scale_slot(c)], w = cached_pages[scale_slot(d)];
        table_words[dst_scale] = x; table_words[dst_scale+1] = y;
        table_words[dst_scale+2] = z; table_words[dst_scale+3] = w;
    }
    for (; dst_scale < LIVE; ++dst_scale)
        table_words[dst_scale] = cached_pages[scale_slot(selected[dst_scale])];
#else
    for (uint32_t key = 0; key < LIVE; ++key)
        table_words[key] = cached_pages[page_index[key]];
#endif
    for (uint32_t w = LIVE; w < PADDED; ++w) table_words[w] = 0;
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
    cb_reserve_back(SKV4_CB_LIVE_CONTROL, 1);
    auto dynamic = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        get_write_ptr(SKV4_CB_LIVE_CONTROL));
    dynamic[0] = CHUNKS;
    dynamic[1] = (COHORT_WIDTH + 511) / 512;
    dynamic[2] = dynamic[1] ? COHORT_WIDTH - (dynamic[1] - 1) * 512 : 0;
    dynamic[3] = COHORT_BASE;
    dynamic[4] = TOTAL_CHUNKS * 32;
    dynamic[5] = TOTAL_LIVE;
    dynamic[6] = FIRST;
    dynamic[7] = LIVE;
#endif
#endif
#endif
    __sync_synchronize();
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
    cb_push_back(SKV4_CB_LIVE_CONTROL, 1);
#endif
#endif
#endif
#if SKV4_CODEGEN_DIRECT_ROWS
    if (CHUNKS) {
        cb_push_back(SKV4_CB_SELECTED_TAGS, CHUNKS);
        cb_push_back(SKV4_CB_SCALES, CHUNKS);
    }
#else
    cb_push_back(SKV4_CB_SCALES, 1);
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_R_TABLE_COMPACT+=skv_tick()-tp_FP_R_TABLE_COMPACT;
    uint32_t tp_FP_R_QUERY=skv_tick();
#endif
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_SELECT
#if !SKV4_CODEGEN_DUAL_RISC
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
    { const uint32_t sample = skv_tick();
#endif
#endif
#endif
#else
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
    { const uint32_t sample = skv_tick();
#endif
#endif
#endif
#endif
    noc_async_read_barrier();
    cb_push_back(SKV4_CB_QUERY, SKV4_TILES);
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_SELECT
#if !SKV4_CODEGEN_DUAL_RISC
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
        skv_end_FNR_Q_FIRST_FENCE=skv_tick(); skv_valid_FNR_Q_FIRST_FENCE=true;
        skv_sum_FNR_Q_FIRST_FENCE+=skv_end_FNR_Q_FIRST_FENCE-sample;
    }
#endif
#endif
#endif
#else
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
        skv_end_FNR_Q_FIRST_FENCE=skv_tick(); skv_valid_FNR_Q_FIRST_FENCE=true;
        skv_sum_FNR_Q_FIRST_FENCE+=skv_end_FNR_Q_FIRST_FENCE-sample;
    }
#endif
#endif
#endif
#endif
    // The query fence also completes the first residual-plane chunk.
    if (LIVE) gather.finish(get_write_ptr(SKV4_CB_PACKED_KEY_PLANES), LIVE < 32 ? LIVE : 32);
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
#if SKV4_CODEGEN_SHARED_UPPER
    __sync_synchronize();
#if SKV4_CODEGEN_DUAL_RISC
    if (CHUNKS) { cb_wait_front(SKV4_CB_UPPER_DONE, 1); cb_pop_front(SKV4_CB_UPPER_DONE, 1); __sync_synchronize(); cb_push_back(SKV4_CB_PACKED_KEY_PLANES, 1); }
#else
    if (CHUNKS) cb_push_back(SKV4_CB_PACKED_KEY_PLANES, 1);
#endif
#else
    if (CHUNKS) cb_push_back(SKV4_CB_PACKED_KEY_PLANES, 1);
#endif
#else
#if SKV4_CODEGEN_SHARED_UPPER
    __sync_synchronize();
#if SKV4_CODEGEN_DUAL_RISC
    cb_wait_front(SKV4_CB_UPPER_DONE, 1); cb_pop_front(SKV4_CB_UPPER_DONE, 1);
#endif
#endif
    cb_push_back(SKV4_CB_PACKED_KEY_PLANES, 1);
#endif
#else
#if SKV4_CODEGEN_SHARED_UPPER
    __sync_synchronize();
#if SKV4_CODEGEN_DUAL_RISC
    cb_wait_front(SKV4_CB_UPPER_DONE, 1); cb_pop_front(SKV4_CB_UPPER_DONE, 1);
#endif
#endif
    cb_push_back(SKV4_CB_PACKED_KEY_PLANES, 1);
#endif
#else
#if SKV4_CODEGEN_SHARED_UPPER
    __sync_synchronize();
#endif
    cb_push_back(SKV4_CB_PACKED_KEY_PLANES, 1);
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_R_QUERY+=skv_tick()-tp_FP_R_QUERY;
#endif
    for (uint32_t chunk = 1; chunk < CHUNKS; ++chunk) {
#if SKV4_PROFILE_PACKED_CLOCKS
        uint32_t tp_FP_R_RING_WAIT=skv_tick();
#endif
        cb_reserve_back(SKV4_CB_PACKED_KEY_PLANES, 1);
#if SKV4_PROFILE_PACKED_CLOCKS
        skv_sum_FP_R_RING_WAIT+=skv_tick()-tp_FP_R_RING_WAIT;
        uint32_t tp_FP_R_TAIL_ZERO=skv_tick();
#endif
        const uint32_t tile = get_write_ptr(SKV4_CB_PACKED_KEY_PLANES);
        if (chunk * 32 + 32 > LIVE) {
            static_assert(4096 % MEM_ZEROS_SIZE == 0);
            for (uint32_t i = 0; i < 4096; i += MEM_ZEROS_SIZE)
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), tile+i, MEM_ZEROS_SIZE);
            noc_async_read_barrier();
        }
#if SKV4_PROFILE_PACKED_CLOCKS
        skv_sum_FP_R_TAIL_ZERO+=skv_tick()-tp_FP_R_TAIL_ZERO;
        uint32_t tp_FP_R_PLANES_FETCH=skv_tick();
#endif
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_DUAL_RISC
        // The tail clear is fenced. Give BRISC the upper faces before
        // issuing this tile's lower reads into the disjoint gather ring.
        cb_reserve_back(SKV4_CB_UPPER_JOB, 1);
        auto job = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_UPPER_JOB));
        job[0] = tile;
        job[1] = chunk;
        job[2] = LIVE - chunk * 32 < 32 ? LIVE - chunk * 32 : 32;
        __sync_synchronize();
        cb_push_back(SKV4_CB_UPPER_JOB, 1);
#endif
#endif
#endif
        for (uint32_t row = 0; row < 32 && chunk * 32 + row < LIVE; ++row) {
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
            const uint32_t key = selected[chunk * 32 + row] & 0x0fffffffu;
#else
            const uint32_t key = selected[chunk * 32 + row];
#endif
#else
            const uint32_t key = selected[chunk * 32 + row];
#endif
            [[maybe_unused]] const uint32_t dst = tile + (row / 16) * 2048 + (row % 16) * 64;
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_SELECT
#if !SKV4_CODEGEN_DUAL_RISC
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
            { const uint32_t sample = skv_tick();
#endif
#endif
#endif
#else
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
            { const uint32_t sample = skv_tick();
#endif
#endif
#endif
#endif
            gather.issue(lower, key, row);
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_SELECT
#if !SKV4_CODEGEN_DUAL_RISC
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                skv_end_FNR_LO_ISSUE=skv_tick(); skv_valid_FNR_LO_ISSUE=true;
                skv_sum_FNR_LO_ISSUE+=skv_end_FNR_LO_ISSUE-sample;
            }
#endif
#endif
            {
            const uint32_t block = key >> 5;
            if (block != cached_upper_block) {
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                { const uint32_t sample = skv_tick();
#endif
#endif
                    noc_async_read(upper.get_noc_addr(block >> 1) + (block & 1u) * 8 * SKV4_DIM,
                               upper_cache, 8 * SKV4_DIM);
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                        skv_end_FNR_HI_ISSUE=skv_tick(); skv_valid_FNR_HI_ISSUE=true;
                        skv_sum_FNR_HI_ISSUE+=skv_end_FNR_HI_ISSUE-sample; ++fnr_misses;
                    }
                    { const uint32_t sample = skv_tick();
#endif
#endif
                noc_async_read_barrier();
                cached_upper_block = block;
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                        skv_end_FNR_MIXED_WAIT=skv_tick(); skv_valid_FNR_MIXED_WAIT=true;
                        skv_sum_FNR_MIXED_WAIT+=skv_end_FNR_MIXED_WAIT-sample;
#endif
#endif
#endif
#else
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                skv_end_FNR_LO_ISSUE=skv_tick(); skv_valid_FNR_LO_ISSUE=true;
                skv_sum_FNR_LO_ISSUE+=skv_end_FNR_LO_ISSUE-sample;
            }
#endif
#endif
            {
            const uint32_t block = key >> 5;
            if (block != cached_upper_block) {
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                { const uint32_t sample = skv_tick();
#endif
#endif
                    noc_async_read(upper.get_noc_addr(block >> 1) + (block & 1u) * 8 * SKV4_DIM,
                               upper_cache, 8 * SKV4_DIM);
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                        skv_end_FNR_HI_ISSUE=skv_tick(); skv_valid_FNR_HI_ISSUE=true;
                        skv_sum_FNR_HI_ISSUE+=skv_end_FNR_HI_ISSUE-sample; ++fnr_misses;
                    }
                    { const uint32_t sample = skv_tick();
#endif
#endif
                noc_async_read_barrier();
                cached_upper_block = block;
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                        skv_end_FNR_MIXED_WAIT=skv_tick(); skv_valid_FNR_MIXED_WAIT=true;
                        skv_sum_FNR_MIXED_WAIT+=skv_end_FNR_MIXED_WAIT-sample;
#endif
#endif
#endif
#else
            noc_async_read(upper.get_noc_addr(key), dst + 1024, 64);
#endif
        }
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_SELECT
#if !SKV4_CODEGEN_DUAL_RISC
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
            }
                { const uint32_t sample = skv_tick();
#endif
#endif
            const auto src = reinterpret_cast<const tt_l1_ptr uint32_t*>(upper_cache);
            auto out = reinterpret_cast<tt_l1_ptr uint32_t*>(dst + 1024);
            const uint32_t k = key & 31u;
            const uint32_t base = (k / 16) * 64 + (k % 16) * 2;
            #pragma GCC unroll 4
            for (uint32_t group = 0; group < SKV4_DIM / 64; ++group) {
                out[group * 4] = src[base + group * 128];
                out[group * 4 + 1] = src[base + group * 128 + 1];
                out[group * 4 + 2] = src[base + group * 128 + 32];
                out[group * 4 + 3] = src[base + group * 128 + 33];
            }
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                    skv_end_FNR_SHUFFLE=skv_tick(); skv_valid_FNR_SHUFFLE=true;
                    skv_sum_FNR_SHUFFLE+=skv_end_FNR_SHUFFLE-sample;
#endif
#endif
            }
        }
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
        }
        { const uint32_t sample = skv_tick();
#endif
#endif
#endif
#else
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
            }
                { const uint32_t sample = skv_tick();
#endif
#endif
            const auto src = reinterpret_cast<const tt_l1_ptr uint32_t*>(upper_cache);
            auto out = reinterpret_cast<tt_l1_ptr uint32_t*>(dst + 1024);
            const uint32_t k = key & 31u;
            const uint32_t base = (k / 16) * 64 + (k % 16) * 2;
            #pragma GCC unroll 4
            for (uint32_t group = 0; group < SKV4_DIM / 64; ++group) {
                out[group * 4] = src[base + group * 128];
                out[group * 4 + 1] = src[base + group * 128 + 1];
                out[group * 4 + 2] = src[base + group * 128 + 32];
                out[group * 4 + 3] = src[base + group * 128 + 33];
            }
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
                    skv_end_FNR_SHUFFLE=skv_tick(); skv_valid_FNR_SHUFFLE=true;
                    skv_sum_FNR_SHUFFLE+=skv_end_FNR_SHUFFLE-sample;
#endif
#endif
            }
        }
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_FETCH_GROUP
        }
        { const uint32_t sample = skv_tick();
#endif
#endif
#endif
#endif
        noc_async_read_barrier();
        const uint32_t left = LIVE - 32*chunk;
        gather.finish(tile, left < 32 ? left : 32);
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_DUAL_RISC
        cb_wait_front(SKV4_CB_UPPER_DONE, 1); cb_pop_front(SKV4_CB_UPPER_DONE, 1);
#endif
#endif
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_SELECT
#if !SKV4_CODEGEN_DUAL_RISC
#if SKV4_PROFILE_FETCH_GROUP
            skv_end_FNR_LO_TAIL=skv_tick(); skv_valid_FNR_LO_TAIL=true;
            skv_sum_FNR_LO_TAIL+=skv_end_FNR_LO_TAIL-sample;
        }
#endif
#endif
#else
#if SKV4_PROFILE_FETCH_GROUP
            skv_end_FNR_LO_TAIL=skv_tick(); skv_valid_FNR_LO_TAIL=true;
            skv_sum_FNR_LO_TAIL+=skv_end_FNR_LO_TAIL-sample;
        }
#endif
#endif
#endif
        skv_sum_FP_R_PLANES_FETCH+=skv_tick()-tp_FP_R_PLANES_FETCH;
#endif
#if SKV4_CODEGEN_SHARED_UPPER
        __sync_synchronize();
#endif
    cb_push_back(SKV4_CB_PACKED_KEY_PLANES, 1);
    }
#if SKV4_PROFILE_PACKED_CLOCKS
    DeviceTimestampedData("SKVA_FP_R_IDS",skv_sum_FP_R_IDS);
    DeviceTimestampedData("SKVA_FP_R_META_RESERVE",skv_sum_FP_R_META_RESERVE);
    DeviceTimestampedData("SKVA_FP_R_TABLE_FETCH",skv_sum_FP_R_TABLE_FETCH);
    DeviceTimestampedData("SKVA_FP_R_FIRST_PLANES_ISSUE",skv_sum_FP_R_FIRST_PLANES_ISSUE);
    DeviceTimestampedData("SKVA_FP_R_TABLE_COMPACT",skv_sum_FP_R_TABLE_COMPACT);
    DeviceTimestampedData("SKVA_FP_R_QUERY",skv_sum_FP_R_QUERY);
    DeviceTimestampedData("SKVA_FP_R_RING_WAIT",skv_sum_FP_R_RING_WAIT);
    DeviceTimestampedData("SKVA_FP_R_TAIL_ZERO",skv_sum_FP_R_TAIL_ZERO);
    DeviceTimestampedData("SKVA_FP_R_PLANES_FETCH",skv_sum_FP_R_PLANES_FETCH);
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_SELECT
#if !SKV4_CODEGEN_DUAL_RISC
#if SKV4_PROFILE_FETCH_GROUP
    DeviceTimestampedData("SKVA_FNR_LO_ISSUE", skv_sum_FNR_LO_ISSUE);
    if (skv_valid_FNR_LO_ISSUE) DeviceTimestampedData("SKVE_FNR_LO_ISSUE", skv_end_FNR_LO_ISSUE);
    DeviceTimestampedData("SKVA_FNR_HI_ISSUE", skv_sum_FNR_HI_ISSUE);
    if (skv_valid_FNR_HI_ISSUE) DeviceTimestampedData("SKVE_FNR_HI_ISSUE", skv_end_FNR_HI_ISSUE);
    DeviceTimestampedData("SKVA_FNR_MIXED_WAIT", skv_sum_FNR_MIXED_WAIT);
    if (skv_valid_FNR_MIXED_WAIT) DeviceTimestampedData("SKVE_FNR_MIXED_WAIT", skv_end_FNR_MIXED_WAIT);
    DeviceTimestampedData("SKVA_FNR_SHUFFLE", skv_sum_FNR_SHUFFLE);
    if (skv_valid_FNR_SHUFFLE) DeviceTimestampedData("SKVE_FNR_SHUFFLE", skv_end_FNR_SHUFFLE);
    DeviceTimestampedData("SKVA_FNR_LO_TAIL", skv_sum_FNR_LO_TAIL);
    if (skv_valid_FNR_LO_TAIL) DeviceTimestampedData("SKVE_FNR_LO_TAIL", skv_end_FNR_LO_TAIL);
    DeviceTimestampedData("SKVA_FNR_Q_FIRST_FENCE", skv_sum_FNR_Q_FIRST_FENCE);
    if (skv_valid_FNR_Q_FIRST_FENCE) DeviceTimestampedData("SKVE_FNR_Q_FIRST_FENCE", skv_end_FNR_Q_FIRST_FENCE);
    DeviceTimestampedData("FNR_COUNT_KEYS", LIVE);
    DeviceTimestampedData("FNR_COUNT_CHUNKS", CHUNKS);
    DeviceTimestampedData("FNR_COUNT_UPPER_BLOCKS", fnr_misses);
#endif
#endif
#else
#if SKV4_PROFILE_FETCH_GROUP
    DeviceTimestampedData("SKVA_FNR_LO_ISSUE", skv_sum_FNR_LO_ISSUE);
    if (skv_valid_FNR_LO_ISSUE) DeviceTimestampedData("SKVE_FNR_LO_ISSUE", skv_end_FNR_LO_ISSUE);
    DeviceTimestampedData("SKVA_FNR_HI_ISSUE", skv_sum_FNR_HI_ISSUE);
    if (skv_valid_FNR_HI_ISSUE) DeviceTimestampedData("SKVE_FNR_HI_ISSUE", skv_end_FNR_HI_ISSUE);
    DeviceTimestampedData("SKVA_FNR_MIXED_WAIT", skv_sum_FNR_MIXED_WAIT);
    if (skv_valid_FNR_MIXED_WAIT) DeviceTimestampedData("SKVE_FNR_MIXED_WAIT", skv_end_FNR_MIXED_WAIT);
    DeviceTimestampedData("SKVA_FNR_SHUFFLE", skv_sum_FNR_SHUFFLE);
    if (skv_valid_FNR_SHUFFLE) DeviceTimestampedData("SKVE_FNR_SHUFFLE", skv_end_FNR_SHUFFLE);
    DeviceTimestampedData("SKVA_FNR_LO_TAIL", skv_sum_FNR_LO_TAIL);
    if (skv_valid_FNR_LO_TAIL) DeviceTimestampedData("SKVE_FNR_LO_TAIL", skv_end_FNR_LO_TAIL);
    DeviceTimestampedData("SKVA_FNR_Q_FIRST_FENCE", skv_sum_FNR_Q_FIRST_FENCE);
    if (skv_valid_FNR_Q_FIRST_FENCE) DeviceTimestampedData("SKVE_FNR_Q_FIRST_FENCE", skv_end_FNR_Q_FIRST_FENCE);
    DeviceTimestampedData("FNR_COUNT_KEYS", LIVE);
    DeviceTimestampedData("FNR_COUNT_CHUNKS", CHUNKS);
    DeviceTimestampedData("FNR_COUNT_UPPER_BLOCKS", fnr_misses);
#endif
#endif
#endif
    DeviceTimestampedData("SKV_FP_READER_E", 0);
#if SKV4_CODEGEN_SELECT
    { DeviceZoneScopedN("FINE_NATIVE_ROUTE_WAIT");
#endif
#endif
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
    const uint32_t width = COHORT_WIDTH;
#else
    const uint32_t width = get_arg_val<uint32_t>(SKV4_ARG_RT_WIDTH);
#endif
#else
    const uint32_t width = get_arg_val<uint32_t>(SKV4_ARG_RT_WIDTH);
#endif
    const uint32_t cohort = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT);
    const uint32_t cohorts = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORTS);
    const uint32_t chunks = (width + 511) / 512;
    cb_reserve_back(SKV4_CB_LOCAL_SCORE_TILES, chunks);
    // TopK-XL receives the exact active tail and supplies its own -inf padding.
#if SKV4_CODEGEN_DIRECT_ROWS
    // Count rational intersections, even if floor rounding empties a run.
#if SKV4_CODEGEN_PARTITIONS
    const uint32_t arrivals = cohort < groups
        ? ((cohort + 1) * own + groups - 1) / groups - cohort * own / groups : 0;
#else
    const uint32_t arrivals = ((cohort + 1) * own + cohorts - 1) / cohorts - cohort * own / cohorts;
#endif
    noc_semaphore_wait_min(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_COHORT_SCORES_READY)), arrivals);
#else
    noc_semaphore_wait_min(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_COHORT_SCORES_READY)), 4);
#endif
#if SKV4_CODEGEN_DYNAMIC
    if (empty_cohort) {
        // Fine always sorts a first page. The partial unpack pads the rest.
        auto pad = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            get_write_ptr(SKV4_CB_LOCAL_SCORE_TILES));
        for (uint32_t i = 0; i < 16; ++i) pad[i] = 0xff80ff80u;
        __sync_synchronize();
    }
#endif
    cb_push_back(SKV4_CB_LOCAL_SCORE_TILES, chunks);
    for (uint32_t level = 0, stride = 1; stride < cohorts; ++level, stride *= 2) {
        if (cohort % (2 * stride)) break;
        if (cohort + stride >= cohorts) continue;
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_FRONTIER_LEVEL_0 + level)), 1);
        cb_reserve_back(SKV4_CB_MERGE_VALUES, 1);
        // Native packet arrives at a level-private inbox, immutable this step.
        const uint32_t src = get_write_ptr(SKV4_CB_PEER_FRONTIERS) + level * 2048;
        noc_async_read(get_noc_addr(src), get_write_ptr(SKV4_CB_MERGE_VALUES), 2048);
        noc_async_read_barrier();
        cb_push_back(SKV4_CB_MERGE_VALUES, 1);
#endif
    }
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_DIRECT_ROWS
#if !SKV4_CODEGEN_DIRECT_CIDS
    if (!cohort) {
        // Upper-plane handshakes have drained. BRISC now lends the
        // second half of the frontier and the unused bitmap inbox.
        cb_wait_front(SKV4_CB_UPPER_DONE, 1);
        auto req = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(
            get_read_ptr(SKV4_CB_UPPER_DONE));
        const uint32_t count = req[0], bytes = req[1], dest = req[2];
        auto native = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(req[3]);
        auto positions = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(req[4]);
        cb_pop_front(SKV4_CB_UPPER_DONE, 1);
        for (uint32_t offset = 0; offset < bytes; offset += MEM_ZEROS_SIZE) {
            const uint32_t left = bytes - offset;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dest + offset,
                           left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        auto bitmap = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dest);
        uint32_t status = 0;
        auto build = [&](uint32_t p) {
            for (uint32_t col = 16; col < 32; ++col) {
                if (p == 256) {
                    uint32_t ids[8];
                    #pragma GCC unroll 8
                    for (uint32_t row=0; row<8; ++row)
                        ids[row] = native[col*16 + row] & 0xffffu;
                    #pragma GCC unroll 8
                    for (uint32_t row=0; row<8; ++row)
                        positions[row*32 + col] = ids[row];
                    // Two ranks can share a word. Retain the ordered read/modify/write.
                    #pragma GCC unroll 8
                    for (uint32_t row=0; row<8; ++row) {
                        const uint32_t i = ids[row];
                        if (i >= selector_live) status = 1;
                        else bitmap[i / 32] |= 1u << (i % 32);
                    }
                } else {
                    #pragma GCC unroll 8
                    for (uint32_t row = 0; row < (p + 31) / 32; ++row) {
                        const uint32_t rank = row * 32 + col;
                        if (rank < p) {
                            const uint32_t i = native[col * 16 + row] & 0xffffu;
                            positions[rank] = i;
                            if (i >= selector_live) status = 1;
                            else bitmap[i / 32] |= 1u << (i % 32);
                        }
                    }
                }
            }
        };
        if (count == 256) build(256);
        else build(count);
        cb_reserve_back(SKV4_CB_UPPER_JOB, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_UPPER_JOB)) = status;
        __sync_synchronize();
        cb_push_back(SKV4_CB_UPPER_JOB, 1);
    }
#endif
#endif
    }
#if SKV4_PROFILE_PACKED_CLOCKS
}
#endif
#endif
"""
        )
    )


def compute(
    *,
    shared_levels=False,
    select,
    shared_upper,
    external_tags,
    dynamic,
    dual_risc,
    profile,
    direct_rows=False,
    head_dim=256,
):
    """Construct this kernel from explicit semantic layout/schedule arguments."""
    if external_tags and (not select):
        raise ValueError("external tags require selection")
    if dynamic and (not external_tags):
        raise ValueError("dynamic count requires external tags")
    if dual_risc and (not (select and shared_upper)):
        raise ValueError("dual RISC requires shared upper and selection")
    if profile not in (
        "plain",
        "packed",
        "issue",
        "split",
        "fetch",
        "fetch_issue",
        "fetch_split",
        "cleanup",
    ):
        raise ValueError("unknown Fine diagnostic profile")
    if profile.startswith("fetch") and (not shared_upper or dual_risc):
        raise ValueError("fetch diagnostics require the isolated NCRISC control")
    if profile == "cleanup" and (not select):
        raise ValueError("cleanup clocks require the selector")
    return (
        f"#define SKV4_CODEGEN_DIRECT_ROWS {int(direct_rows)}\n"
        + kernel_layout(head_dim)
        + cpp_defines(i for i in CB if i != CB.SCORE_ROUTE)
        + semaphore_defines(SEM)
        + COMPACT_PLANE
        + COMPACT_PAIR
        + f"#define SKV4_CODEGEN_CONSTANT_LEVELS {int(shared_levels)}\n"
        + LEVEL_CONSTANTS
        + fine_defines("compute", select=select, dynamic=dynamic, dual_risc=dual_risc)
        + profile_defines(
            profile=profile,
            select=select,
            external_tags=external_tags,
            dynamic=dynamic,
            shared_upper=shared_upper,
            dual_risc=dual_risc,
        )
        + (
            r"""#if SKV4_CODEGEN_SELECT
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/topk_xl.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void global_positions(uint32_t base) {
    #pragma GCC unroll 1
    for (uint32_t i = 0; i < 16; ++i) {
        sfpi::vUInt pos = sfpi::dst_reg[32 + i].mode<sfpi::DataLayout::U32>();
        sfpi::dst_reg[32 + i].mode<sfpi::DataLayout::U32>() = pos + base;
    }
}
}
#endif
inline void fine_sort_chunk(uint32_t dst, uint32_t active, bool ascending) {
    cb_wait_front(SKV4_CB_LOCAL_SCORE_TILES, 1);
    topk_xl_copy_tile_init(SKV4_CB_LOCAL_SCORE_TILES);
    topk_xl_copy_tile<512>(SKV4_CB_LOCAL_SCORE_TILES, dst, 0, active);
    cb_pop_front(SKV4_CB_LOCAL_SCORE_TILES, 1);
    topk_xl_add_lsb_indices_init();
    topk_xl_add_lsb_indices<512, 0>(dst);
    topk_xl_init<512, true>();
    topk_xl_local_sort<512>(dst, ascending);
}
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
#include "tools/profiler/kernel_profiler.hpp"
#endif
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#if SKV4_PROFILE_PACKED_CLOCKS
// fine-ingest-meter-v1
inline __attribute__((always_inline)) uint32_t skv_tick() {
    asm volatile("" ::: "memory");
    uint32_t t=*reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    asm volatile("" ::: "memory"); return t;
}
uint32_t skv_sum_FP_C_STARTUP;
uint32_t skv_sum_FP_C_TABLE_WAIT;
uint32_t skv_sum_FP_C_QUERY_WAIT;
uint32_t skv_sum_FP_C_INPUT_WAIT;
uint32_t skv_sum_FP_C_DECODE_ACQUIRE;
uint32_t skv_sum_FP_C_COPY_ISSUE;
uint32_t skv_sum_FP_C_EXPAND_ISSUE;
uint32_t skv_sum_FP_C_DECODE_DRAIN;
uint32_t skv_sum_FP_C_DECODE_PACK;
uint32_t skv_sum_FP_C_SCORE_ACQUIRE_CLEAR;
uint32_t skv_sum_FP_C_MATMUL_ISSUE;
uint32_t skv_sum_FP_C_SCORE_DRAIN;
uint32_t skv_sum_FP_C_SCORE_PACK;
#endif
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void clear_score() {
    #pragma GCC unroll 32
    for(uint32_t i=0;i<32;++i)
        sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>()=sfpi::vFloat(0.0f);
}
// fine-arithmetic-codec: fp16-scale-odd-v1
__attribute__((noinline,noclone)) void expand_eight_planes() {
    // Keep each input pair live through every live plane. The last output
    // overwrites only this already-loaded pair in Dst0, never a future input.
#if SKV4_CODEGEN_CONSTANT_LEVELS
    #pragma GCC unroll 16
#else
    #pragma GCC unroll 1
#endif
    for (uint32_t source = 0; source < 16; ++source) {
        const uint32_t face = source / 8, v = source % 8;
        sfpi::vUInt lo = sfpi::dst_reg[face * 16 + v].mode<sfpi::DataLayout::U32>();
        sfpi::vUInt hi = sfpi::dst_reg[face * 16 + 8 + v].mode<sfpi::DataLayout::U32>();
        compact_planes(lo, hi);
        // Merge the 2-bit planes once per vector. The two interleaved
        // nibble streams use the same exact float construction as Stage 1.6.
        const sfpi::vUInt mask = 0x33333333u;
        const sfpi::vUInt even = sfpi::shft(hi & mask, 2) | (lo & mask);
        const sfpi::vUInt odd = (hi & ~mask) | (sfpi::shft(lo, -2) & mask);
        #pragma GCC unroll 16
        for (uint32_t output = 0; output < 2*SKV4_TILES; ++output) {
            const uint32_t plane = output / 2, half = output % 2;
#if SKV4_CODEGEN_CONSTANT_LEVELS
            const sfpi::vFloat val = shared_level(sfpi::shft(half ? odd : even, 19 - int(4 * plane)));
#else
            const sfpi::vUInt bits = sfpi::shft(half ? odd : even, 19 - int(4 * plane))
                                    & 0x00780000u;
            const sfpi::vFloat val = sfpi::as<sfpi::vFloat>(bits | 0x42000000u) - 47.0f;
#endif
            sfpi::dst_reg[((plane + 1) & 7u) * 32 + face * 16 + half * 8 + v]
                .mode<sfpi::DataLayout::F32>() = val;
        }
    }
}
#if !SKV4_CODEGEN_DIRECT_ROWS
inline void fine_post_scale(uint32_t address) {
    const auto scales = reinterpret_cast<const uint16_t*>(address);
    // A score vector covers four query rows and the eight even/odd columns
    // of a face. The query rows share the same centroid-column scales.
    #pragma GCC unroll 1
    for (uint32_t face = 0; face < 2; ++face) {
        // Both parities use the same lane predicate. Keep independent u16
        // loads: predicated runtime-u32 immediates trigger pinned SFPI ICEs.
        sfpi::vUInt even_lo = uint32_t(scales[face * 32]);
        sfpi::vUInt even_hi = uint32_t(scales[face * 32 + 1]);
        sfpi::vUInt odd_lo = uint32_t(scales[face * 32 + 2]);
        sfpi::vUInt odd_hi = uint32_t(scales[face * 32 + 3]);
        #pragma GCC unroll 1
        for (uint32_t j = 1; j < 8; ++j) {
            v_if ((sfpi::vConstTileId & 15) >= int32_t(2 * j)) {
                even_lo = uint32_t(scales[face * 32 + 4 * j]);
                even_hi = uint32_t(scales[face * 32 + 4 * j + 1]);
                odd_lo = uint32_t(scales[face * 32 + 4 * j + 2]);
                odd_hi = uint32_t(scales[face * 32 + 4 * j + 3]);
            } v_endif;
        }
        #pragma GCC unroll 2
        for (uint32_t parity = 0; parity < 2; ++parity) {
            sfpi::vUInt lo = even_lo;
            sfpi::vUInt hi = even_hi;
            if (parity) {
                lo = odd_lo;
                hi = odd_hi;
            }
            sfpi::vFloat scale = sfpi::as<sfpi::vFloat>(sfpi::shft(hi, 16) | lo);
            // One face occupies eight SFPU Dst vectors. Offsets0/1 are the
            // even/odd columns of rows0..3; the right face is therefore8/9,
            // not16/17 (which belongs to the bottom-left face).
            sfpi::vFloat value = sfpi::dst_reg[face * 8 + parity];
            sfpi::dst_reg[face * 8 + parity] = value * scale;
        }
    }
}
#else
// Dst1 and Dst2 each hold two rows of 16 unsigned words, in key order.
// Broadcast the two halves of each parity across the four query heads.
inline void fine_mask_scores(uint32_t active) {
    #pragma GCC unroll 2
    for (uint32_t parity = 0; parity < 2; ++parity) {
        sfpi::vUInt x = sfpi::dst_reg[64 + parity].mode<sfpi::DataLayout::U32>();
        sfpi::vUInt y = x, z = x, w = x;
        sfpi::subvec_transp(x, y, z, w);
        sfpi::vFloat left = sfpi::dst_reg[parity];
        sfpi::vFloat right = sfpi::dst_reg[8 + parity];
        sfpi::dst_reg[parity] = left * sfpi::as<sfpi::vFloat>(x);
        sfpi::dst_reg[8 + parity] = right * sfpi::as<sfpi::vFloat>(y);
        #pragma GCC unroll 2
        for (uint32_t face = 0; face < 2; ++face) {
            const uint32_t offs = face * 8 + parity;
            sfpi::vUInt a = sfpi::dst_reg[32 + parity].mode<sfpi::DataLayout::U32>();
            sfpi::vUInt b = a, c = a, d = a;
            sfpi::subvec_transp(a, b, c, d);
            sfpi::vUInt nibble = sfpi::shft(face ? b : a, -28);
            sfpi::vFloat score = sfpi::dst_reg[offs];
            sfpi::vInt shift = -sfpi::shft(sfpi::as<sfpi::vInt>(sfpi::vConstTileId), -4);
            sfpi::vUInt keep = sfpi::shft(nibble, shift) & 1u;
            v_if (keep == 0) {
                score = sfpi::as<sfpi::vFloat>(sfpi::vUInt(0xff800000u));
            } v_endif;
            if (active < 32) {
                v_if ((sfpi::vConstTileId & 15) + int32_t(face * 16 + parity) >= int32_t(active)) {
                    score = sfpi::as<sfpi::vFloat>(sfpi::vUInt(0xff800000u));
                } v_endif;
            }
            sfpi::dst_reg[offs] = score;
        }
    }
}
#endif
}
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_WAIT_CLOCKS
#ifdef TRISC_MATH
inline uint32_t fw_wait=0, fw_issue=0, fw_tail=0, fw_work=0, fw_total=0, fw_count=0;
inline uint32_t fw_first_wait=0, fw_first_issue=0, fw_first_tail=0, fw_empty=0;
inline __attribute__((always_inline)) uint32_t fw_tick() {
    asm volatile("" ::: "memory");
    uint32_t t=*reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    asm volatile("" ::: "memory");
    return t;
}
inline __attribute__((always_inline)) void fw_drain() {
    TTI_STALLWAIT(p_stall::STALL_SFPU,p_stall::WAIT_SFPU);
    tensix_sync();
}
#endif
#endif
#endif
#if SKV4_CODEGEN_DIRECT_ROWS
#include "api/compute/pack_untilize.h"
inline void init_head_row_pack(uint32_t row_elements) {
    // MATH configured the remap once at startup. Only PACK changes per tile.
    pack_untilize_dest_init<1, 1, false, 32, false, false>(SKV4_CB_HEAD_ROWS);
    PACK({
        // One block row per call. The four PACK rows advance by
        // N BF16 values in this worker's four-head BF16 send buffer.
        const uint32_t stride = row_elements / 8;  // units of 16 bytes
        TT_SETDMAREG(0, LOWER_HALFWORD(stride), 0, LO_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
        TT_SETDMAREG(0, UPPER_HALFWORD(stride), 0, HI_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
        TTI_WRCFG(p_gpr_pack::OUTPUT_ADDR_OFFSET, 0, SCRATCH_SEC2_val_ADDR32);
        TTI_NOP;
    });
}
#endif
inline void expand_eight() {
#if SKV4_PROFILE_PACKED_CLOCKS
    uint32_t tp_FP_C_DECODE_ACQUIRE=skv_tick();
#endif
    cb_reserve_back(SKV4_CB_DECODED_KEYS,SKV4_TILES);
    tile_regs_acquire();
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_C_DECODE_ACQUIRE+=skv_tick()-tp_FP_C_DECODE_ACQUIRE;
    uint32_t tp_FP_C_COPY_ISSUE=skv_tick();
#endif
    copy_tile(SKV4_CB_PACKED_KEY_PLANES,0,0);
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_C_COPY_ISSUE+=skv_tick()-tp_FP_C_COPY_ISSUE;
    uint32_t tp_FP_C_EXPAND_ISSUE=skv_tick();
#if SKV4_PROFILE_WAIT_CLOCKS
#ifdef TRISC_MATH
    const uint32_t fw_t0=fw_tick();
#if SKV4_PROFILE_SPLIT_CLOCKS
    fw_drain();
#else
    // No completion fence.
#endif
    const uint32_t fw_t1=fw_tick();
#endif
#endif
#endif
    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,
        expand_eight_planes,0,VectorMode::None));
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_WAIT_CLOCKS
#ifdef TRISC_MATH
    const uint32_t fw_t2=fw_tick();
#if SKV4_PROFILE_SPLIT_CLOCKS
    fw_drain();
#else
    // No completion fence.
#endif
    const uint32_t fw_t3=fw_tick();
    const uint32_t fw_e0=fw_tick();
#if SKV4_PROFILE_SPLIT_CLOCKS
    fw_drain();
#else
    // No completion fence.
#endif
    const uint32_t fw_e1=fw_tick();
    fw_wait+=fw_t1-fw_t0; fw_issue+=fw_t2-fw_t1; fw_tail+=fw_t3-fw_t2;
    fw_work+=fw_t3-fw_t1; fw_total+=fw_t3-fw_t0; fw_empty+=fw_e1-fw_e0;
    if(fw_count==0) {
        fw_first_wait=fw_t1-fw_t0; fw_first_issue=fw_t2-fw_t1;
        fw_first_tail=fw_t3-fw_t2;
    }
    ++fw_count;
#endif
#endif
    skv_sum_FP_C_EXPAND_ISSUE+=skv_tick()-tp_FP_C_EXPAND_ISSUE;
    uint32_t tp_FP_C_DECODE_DRAIN=skv_tick();
#endif
    tile_regs_commit();
    tile_regs_wait();
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_C_DECODE_DRAIN+=skv_tick()-tp_FP_C_DECODE_DRAIN;
    uint32_t tp_FP_C_DECODE_PACK=skv_tick();
#endif
    #pragma GCC unroll 8
    for (uint32_t p = 0; p < SKV4_TILES; ++p)
        pack_tile((p + 1) & 7, SKV4_CB_DECODED_KEYS);
    tile_regs_release();
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_C_DECODE_PACK+=skv_tick()-tp_FP_C_DECODE_PACK;
#endif
    cb_push_back(SKV4_CB_DECODED_KEYS,SKV4_TILES);
}
#if SKV4_CODEGEN_SELECT
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <uint32_t SCORE_TILE>
inline void fine_fuse_positions_impl(uint32_t base) {
    // Keep the sorted BF16 bits in place. Decode the v0.77 TopK-XL
    // low-half coordinate directly for the first two faces of K512.
    #pragma GCC unroll 4
    for (uint32_t i = 0; i < 16; ++i) {
        const sfpi::vUInt word = sfpi::dst_reg[SCORE_TILE * 32 + i]
            .mode<sfpi::DataLayout::U32>();
        const sfpi::vUInt position = (sfpi::shft(word, -6) & 15u)
            | sfpi::shft(word & 15u, 4)
            | (sfpi::shft(word, -2) & 256u)
            | sfpi::shft(word & 16u, 5);
        sfpi::dst_reg[SCORE_TILE * 32 + i].mode<sfpi::DataLayout::U32>() =
            (word & 0xffff0000u) | ((position + base) & 0xffffu);
    }
}
inline void fine_fuse_positions0(uint32_t base) {
    fine_fuse_positions_impl<0>(base);
}
inline void fine_fuse_positions1(uint32_t base) {
    fine_fuse_positions_impl<1>(base);
}
}
#endif
#endif
"""
            + ENTRY
            + r"""
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_PROFILE_WAIT_CLOCKS
#ifdef TRISC_MATH
    fw_wait=0;fw_issue=0;fw_tail=0;fw_work=0;fw_total=0;fw_count=0;fw_first_wait=0;fw_first_issue=0;fw_first_tail=0;fw_empty=0;
#endif
#endif
    DeviceTimestampedData("SKV_FP_COMPUTE_B", 0);
    skv_sum_FP_C_STARTUP=0;skv_sum_FP_C_TABLE_WAIT=0;skv_sum_FP_C_QUERY_WAIT=0;skv_sum_FP_C_INPUT_WAIT=0;skv_sum_FP_C_DECODE_ACQUIRE=0;skv_sum_FP_C_COPY_ISSUE=0;skv_sum_FP_C_EXPAND_ISSUE=0;skv_sum_FP_C_DECODE_DRAIN=0;skv_sum_FP_C_DECODE_PACK=0;skv_sum_FP_C_SCORE_ACQUIRE_CLEAR=0;skv_sum_FP_C_MATMUL_ISSUE=0;skv_sum_FP_C_SCORE_DRAIN=0;skv_sum_FP_C_SCORE_PACK=0;
#endif
    constexpr uint32_t N=get_compile_time_arg_val(SKV4_ARG_CT_N), PHASE=get_compile_time_arg_val(SKV4_ARG_CT_PHASE);
#if SKV4_PROFILE_PACKED_CLOCKS
    uint32_t tp_FP_C_STARTUP=skv_tick();
#endif
#if SKV4_CODEGEN_WAVES >= 2
    if(skv4_job.wave) {
        reconfig_full_operand(SKV4_CB_PACKED_KEY_PLANES,SKV4_CB_QUERY);
        pack_reconfig_data_format(SKV4_CB_DECODED_KEYS);
        pack_init(SKV4_CB_DECODED_KEYS);
    } else
#endif
    compute_kernel_hw_startup(SKV4_CB_PACKED_KEY_PLANES,SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS);
#if SKV4_CODEGEN_DIRECT_ROWS
    // A preceding program can leave DEST linear. Select the strided layout
    // before any FP32 writes, including on workers without a scoring tile.
    MATH((llk_math_reconfig_remap(true)));
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_C_STARTUP+=skv_tick()-tp_FP_C_STARTUP;
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
    uint32_t tp_FP_C_TABLE_WAIT=skv_tick();
#endif
#if !SKV4_CODEGEN_DIRECT_ROWS
    uint32_t table_base = 0;
    // Fence scalar MATH loads in diagnostic runs without direct head rows.
    cb_wait_front(SKV4_CB_SCALES,1);
    UNPACK(mailbox_write(ckernel::ThreadId::MathThreadId,
        get_local_cb_interface(SKV4_CB_SCALES).fifo_rd_ptr << 4));
    MATH(table_base = mailbox_read(ckernel::ThreadId::UnpackThreadId));
#endif
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
    cb_wait_front(SKV4_CB_LIVE_CONTROL, 1);
    // Unlike table_base (MATH-only), loop bounds are consumed by all three
    // TRISCs. The v0.77 helper broadcasts one identical address to each.
    const uint32_t dynamic_base = get_tile_address(7, 0);
    auto dynamic = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        dynamic_base);
    const uint32_t local_chunks = dynamic[0];
#if SKV4_CODEGEN_DIRECT_ROWS
    const uint32_t local_live = dynamic[7];
    if (local_chunks) {
        cb_wait_front(SKV4_CB_SELECTED_TAGS, local_chunks);
        cb_wait_front(SKV4_CB_SCALES, local_chunks);
    }
    cb_reserve_back(SKV4_CB_HEAD_ROWS, 1);
#endif
    const uint32_t cohort_chunks = dynamic[1];
    const uint32_t cohort_tail = dynamic[2];
    const uint32_t cohort_base = dynamic[3];
    cb_pop_front(SKV4_CB_LIVE_CONTROL, 1);
#endif
#endif
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_C_TABLE_WAIT+=skv_tick()-tp_FP_C_TABLE_WAIT;
    uint32_t tp_FP_C_QUERY_WAIT=skv_tick();
#endif
    cb_wait_front(SKV4_CB_QUERY,SKV4_TILES);
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FP_C_QUERY_WAIT+=skv_tick()-tp_FP_C_QUERY_WAIT;
#endif
    if constexpr(PHASE>0) {
        // Unfused TopK-XL leaves SFPU index tracking enabled across programs.
        // Custom SFPI execute calls do not initialize this state themselves.
        MATH(SFPU_UNARY_INIT(unused));
#if SKV4_CODEGEN_CONSTANT_LEVELS
        MATH(ckernel::sfpu::init_shared_levels<4>());
#endif
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
        for(uint32_t chunk=0;chunk<local_chunks;++chunk) {
#else
        for(uint32_t chunk=0;chunk<N/32;++chunk) {
#endif
#else
        for(uint32_t chunk=0;chunk<N/32;++chunk) {
#endif
#else
        for(uint32_t chunk=0;chunk<N/32;++chunk) {
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
            uint32_t tp_FP_C_INPUT_WAIT=skv_tick();
#endif
            cb_wait_front(SKV4_CB_PACKED_KEY_PLANES,1);
#if SKV4_PROFILE_PACKED_CLOCKS
            skv_sum_FP_C_INPUT_WAIT+=skv_tick()-tp_FP_C_INPUT_WAIT;
#endif
            // A packed chunk is consumed immediately; the writer can drain
            // its scores while MATH starts decoding the next chunk.
            copy_tile_to_dst_init_short_with_dt(SKV4_CB_DECODED_KEYS,SKV4_CB_PACKED_KEY_PLANES);
            pack_reconfig_data_format(SKV4_CB_DECODED_KEYS);
            expand_eight();
            cb_pop_front(SKV4_CB_PACKED_KEY_PLANES,1);
            if constexpr(PHASE!=3) {
                if constexpr(PHASE==2) {
                    // Matrix maps Q -> SrcB, K -> SrcA, unlike tile-copy.
                    reconfig_data_format<SrcOrder::Reverse>(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS);
                    matmul_init(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS,1);
#if !SKV4_CODEGEN_DIRECT_ROWS
                    pack_reconfig_data_format(SKV4_CB_SCORE_TILES);
#endif
                }
#if SKV4_PROFILE_PACKED_CLOCKS
                uint32_t tp_FP_C_SCORE_ACQUIRE_CLEAR=skv_tick();
#endif
                cb_wait_front(SKV4_CB_DECODED_KEYS,SKV4_TILES);
                if constexpr(PHASE==2) {
#if !SKV4_CODEGEN_DIRECT_ROWS
                    cb_reserve_back(SKV4_CB_SCORE_TILES,1);
#endif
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
#if SKV4_PROFILE_PACKED_CLOCKS
                    skv_sum_FP_C_SCORE_ACQUIRE_CLEAR+=skv_tick()-tp_FP_C_SCORE_ACQUIRE_CLEAR;
                    uint32_t tp_FP_C_MATMUL_ISSUE=skv_tick();
#endif
                    for(uint32_t kt=0;kt<SKV4_TILES;++kt) matmul_tiles(SKV4_CB_QUERY,SKV4_CB_DECODED_KEYS,kt,kt,0);
#if !SKV4_CODEGEN_DIRECT_ROWS
                    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,
                        DST_ACCUM_MODE,fine_post_scale,0,VectorMode::None,
                        table_base + chunk * 128));
#else
                    copy_tile_to_dst_init_short_with_dt(SKV4_CB_DECODED_KEYS, SKV4_CB_SELECTED_TAGS);
                    copy_tile(SKV4_CB_SELECTED_TAGS, chunk, 1);
                    copy_tile(SKV4_CB_SCALES, chunk, 2);
                    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
                        fine_mask_scores, 0, VectorMode::None, local_live - chunk * 32));
                    reconfig_data_format_srca(SKV4_CB_SELECTED_TAGS, SKV4_CB_DECODED_KEYS);
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
                    skv_sum_FP_C_MATMUL_ISSUE+=skv_tick()-tp_FP_C_MATMUL_ISSUE;
                    uint32_t tp_FP_C_SCORE_DRAIN=skv_tick();
#endif
                    tile_regs_commit(); tile_regs_wait();
#if SKV4_PROFILE_PACKED_CLOCKS
                    skv_sum_FP_C_SCORE_DRAIN+=skv_tick()-tp_FP_C_SCORE_DRAIN;
                    uint32_t tp_FP_C_SCORE_PACK=skv_tick();
#endif
#if SKV4_CODEGEN_DIRECT_ROWS
                    init_head_row_pack(local_chunks * 32);
                    pack_untilize_dest<1, 1>(SKV4_CB_HEAD_ROWS, 1, chunk, 0);
                    pack_untilize_uninit(SKV4_CB_HEAD_ROWS);
                    pack_init(SKV4_CB_DECODED_KEYS);
                    tile_regs_release();
#else
                    pack_tile(0,SKV4_CB_SCORE_TILES);
                    tile_regs_release(); cb_push_back(SKV4_CB_SCORE_TILES,1);
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
                    skv_sum_FP_C_SCORE_PACK+=skv_tick()-tp_FP_C_SCORE_PACK;
#endif
                }
                cb_pop_front(SKV4_CB_DECODED_KEYS,SKV4_TILES);
            }
        }
    }
#if SKV4_CODEGEN_DIRECT_ROWS
    if (local_chunks) {
        cb_pop_front(SKV4_CB_SELECTED_TAGS, local_chunks);
        cb_pop_front(SKV4_CB_SCALES, local_chunks);
    }
    cb_push_back(SKV4_CB_HEAD_ROWS, 1);
#else
    cb_pop_front(SKV4_CB_SCALES,1);
#endif
    cb_pop_front(SKV4_CB_QUERY,SKV4_TILES);
#if SKV4_PROFILE_PACKED_CLOCKS
    DeviceTimestampedData("SKVA_FP_C_STARTUP",skv_sum_FP_C_STARTUP);
    DeviceTimestampedData("SKVA_FP_C_TABLE_WAIT",skv_sum_FP_C_TABLE_WAIT);
    DeviceTimestampedData("SKVA_FP_C_QUERY_WAIT",skv_sum_FP_C_QUERY_WAIT);
    DeviceTimestampedData("SKVA_FP_C_INPUT_WAIT",skv_sum_FP_C_INPUT_WAIT);
    DeviceTimestampedData("SKVA_FP_C_DECODE_ACQUIRE",skv_sum_FP_C_DECODE_ACQUIRE);
    DeviceTimestampedData("SKVA_FP_C_COPY_ISSUE",skv_sum_FP_C_COPY_ISSUE);
    DeviceTimestampedData("SKVA_FP_C_EXPAND_ISSUE",skv_sum_FP_C_EXPAND_ISSUE);
    DeviceTimestampedData("SKVA_FP_C_DECODE_DRAIN",skv_sum_FP_C_DECODE_DRAIN);
    DeviceTimestampedData("SKVA_FP_C_DECODE_PACK",skv_sum_FP_C_DECODE_PACK);
    DeviceTimestampedData("SKVA_FP_C_SCORE_ACQUIRE_CLEAR",skv_sum_FP_C_SCORE_ACQUIRE_CLEAR);
    DeviceTimestampedData("SKVA_FP_C_MATMUL_ISSUE",skv_sum_FP_C_MATMUL_ISSUE);
    DeviceTimestampedData("SKVA_FP_C_SCORE_DRAIN",skv_sum_FP_C_SCORE_DRAIN);
    DeviceTimestampedData("SKVA_FP_C_SCORE_PACK",skv_sum_FP_C_SCORE_PACK);
    DeviceTimestampedData("SKV_FP_COMPUTE_E", 0);
#if SKV4_PROFILE_WAIT_CLOCKS
#ifdef TRISC_MATH
    DeviceTimestampedData("FNW_WAIT",fw_wait);
    DeviceTimestampedData("FNW_ISSUE",fw_issue);
    DeviceTimestampedData("FNW_TAIL",fw_tail);
    DeviceTimestampedData("FNW_EXEC",fw_work);
    DeviceTimestampedData("FNW_TOTAL",fw_total);
    DeviceTimestampedData("FNW_COUNT",fw_count);
    DeviceTimestampedData("FNW_INITIAL_WAIT",fw_first_wait);
    DeviceTimestampedData("FNW_INITIAL_ISSUE",fw_first_issue);
    DeviceTimestampedData("FNW_INITIAL_TAIL",fw_first_tail);
    DeviceTimestampedData("FNW_EMPTY",fw_empty);
#endif
#endif
#endif
#if SKV4_CODEGEN_SELECT
    // Convert each locally sorted raw TopK coordinate to a global u16 Fine
    // position once, then keep [BF16 score | u16 position] fused through every
    // running and cohort-tree merge.
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
    const uint32_t chunks = cohort_chunks;
    const uint32_t tail = cohort_tail;
    const uint32_t base = cohort_base;
#else
    const uint32_t chunks = get_arg_val<uint32_t>(SKV4_ARG_RT_CHUNKS);
    const uint32_t tail = get_arg_val<uint32_t>(SKV4_ARG_RT_TAIL);
    const uint32_t base = get_arg_val<uint32_t>(SKV4_ARG_RT_BASE);
#endif
#else
    const uint32_t chunks = get_arg_val<uint32_t>(SKV4_ARG_RT_CHUNKS);
    const uint32_t tail = get_arg_val<uint32_t>(SKV4_ARG_RT_TAIL);
    const uint32_t base = get_arg_val<uint32_t>(SKV4_ARG_RT_BASE);
#endif
    const uint32_t cohort = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT);
    const uint32_t cohorts = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORTS);
#if SKV4_PROFILE_PACKED_CLOCKS
    { DeviceZoneScopedN("FINE_NATIVE_LOCAL");
#endif
    pack_reconfig_data_format(SKV4_CB_FRONTIER_VALUES);
#if SKV4_CODEGEN_DIRECT_ROWS
    pack_init(SKV4_CB_FRONTIER_VALUES);
#endif
    tile_regs_acquire();
    fine_sort_chunk(0, chunks == 1 ? tail : 512, false);
    MATH(SFPU_UNARY_INIT(unused));
    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
        DST_SYNC_MODE, DST_ACCUM_MODE, fine_fuse_positions0, 0,
        VectorMode::None, base));
    for (uint32_t chunk = 1; chunk < chunks; ++chunk) {
        // Tile 1 holds the next fused operand. Its live indices are
        // relative to this 512-entry run until the coordinate conversion.
        fine_sort_chunk(1, chunk + 1 == chunks ? tail : 512, true);
        MATH(SFPU_UNARY_INIT(unused));
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC_MODE, DST_ACCUM_MODE, fine_fuse_positions1, 0,
            VectorMode::None, base + chunk * 512));
        topk_xl_init<512, true>();
        topk_xl_merge<512, true>(0);
        topk_xl_rebuild<512, true>(0, false);
#endif
    }
#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE_PACKED_CLOCKS
    }
    { DeviceZoneScopedN("FINE_NATIVE_TREE");
#endif
    for (uint32_t stride = 1; stride < cohorts; stride *= 2) {
        if (cohort % (2 * stride)) break;
        if (cohort + stride >= cohorts) continue;
        cb_wait_front(SKV4_CB_MERGE_VALUES, 1);
        topk_xl_copy_tile_init(SKV4_CB_MERGE_VALUES);
        topk_xl_copy_tile<512>(SKV4_CB_MERGE_VALUES, 1, 0, 512);
        cb_pop_front(SKV4_CB_MERGE_VALUES, 1);
        topk_xl_init<512, true>();
        topk_xl_merge<512, true>(0);
        topk_xl_rebuild<512, true>(0, false);
    }
    if(cohort) {
        // Every sender has one parent. Perform the same ascending
        // rebuild before publishing so siblings can run in parallel.
        topk_xl_init<512, true>();
        topk_xl_rebuild<512, true>(0, true);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(SKV4_CB_FRONTIER_VALUES, 1);
    pack_reconfig_data_format(SKV4_CB_FRONTIER_VALUES);
    pack_tile(0, SKV4_CB_FRONTIER_VALUES);
    cb_push_back(SKV4_CB_FRONTIER_VALUES, 1);
    tile_regs_release();
    }
#if SKV4_PROFILE_PACKED_CLOCKS
}
#endif
#endif
"""
        )
    )


def writer(
    *,
    live_mask=15,
    direct_cids=False,
    select,
    shared_upper,
    external_tags,
    dynamic,
    dual_risc,
    profile,
    direct_rows=False,
    head_dim=256,
):
    """Construct this kernel from explicit semantic layout/schedule arguments."""
    if external_tags and (not select):
        raise ValueError("external tags require selection")
    if dynamic and (not external_tags):
        raise ValueError("dynamic count requires external tags")
    if dual_risc and (not (select and shared_upper)):
        raise ValueError("dual RISC requires shared upper and selection")
    if profile not in (
        "plain",
        "packed",
        "issue",
        "split",
        "fetch",
        "fetch_issue",
        "fetch_split",
        "cleanup",
    ):
        raise ValueError("unknown Fine diagnostic profile")
    if profile.startswith("fetch") and (not shared_upper or dual_risc):
        raise ValueError("fetch diagnostics require the isolated NCRISC control")
    if profile == "cleanup" and (not select):
        raise ValueError("cleanup clocks require the selector")
    return (
        f"#define SKV4_CODEGEN_DIRECT_ROWS {int(direct_rows)}\n"
        + kernel_layout(head_dim)
        + cpp_defines(CB)
        + semaphore_defines(SEM)
        + f"#define SKV4_CODEGEN_DIRECT_CIDS {int(direct_cids)}\n"
        + f"#define SKV4_CODEGEN_LIVE_MASK {live_mask}\n"
        + f"#define SKV4_CODEGEN_PADDED_ROWS {int(live_mask != 15)}\n"
        + fine_defines(
            "writer",
            select=select,
            dynamic=dynamic,
            dual_risc=dual_risc,
            direct_rows=direct_rows,
        )
        + profile_defines(
            profile=profile,
            select=select,
            external_tags=external_tags,
            dynamic=dynamic,
            shared_upper=shared_upper,
            dual_risc=dual_risc,
        )
        + (
            r"""#if SKV4_CODEGEN_SELECT
#if SKV4_PROFILE_PACKED_CLOCKS
#include "tools/profiler/kernel_profiler.hpp"
#include "tools/profiler/kernel_profiler.hpp"
#else
#if SKV4_PROFILE_CLEANUP_CLOCKS
#include "tools/profiler/kernel_profiler.hpp"
#endif
#endif
#else
#if SKV4_PROFILE_PACKED_CLOCKS
#include "tools/profiler/kernel_profiler.hpp"
#endif
#endif
#include "api/dataflow/dataflow_api.h"
#if SKV4_PROFILE_PACKED_CLOCKS
// fine-ingest-meter-v1
inline __attribute__((always_inline)) uint32_t skv_tick() {
    asm volatile("" ::: "memory");
    uint32_t t=*reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    asm volatile("" ::: "memory"); return t;
}
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_DUAL_RISC
uint32_t skv_sum_FN_SERVICE_WAIT;
#else
uint32_t skv_sum_FN_SCORE_WAIT;
#endif
#else
uint32_t skv_sum_FN_SCORE_WAIT;
#endif
uint32_t skv_sum_FN_SCORE_STORE;
#else
uint32_t skv_sum_FP_W_SCORE_WAIT;
uint32_t skv_sum_FP_W_SCORE_STORE;
#endif
#endif
"""
            + ENTRY
            + r"""
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_DUAL_RISC
    skv_sum_FN_SERVICE_WAIT=0;skv_sum_FN_SCORE_STORE=0;
#else
    skv_sum_FN_SCORE_WAIT=0;skv_sum_FN_SCORE_STORE=0;
#endif
#else
    skv_sum_FN_SCORE_WAIT=0;skv_sum_FN_SCORE_STORE=0;
#endif
#else
    DeviceTimestampedData("SKV_FP_WRITER_B", 0);
    skv_sum_FP_W_SCORE_WAIT=0;skv_sum_FP_W_SCORE_STORE=0;
#endif
#endif
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
    constexpr uint32_t MAX_LOCAL = get_compile_time_arg_val(SKV4_ARG_CT_N);
    constexpr uint32_t MAX_TOTAL = get_compile_time_arg_val(SKV4_ARG_CT_TOTAL);
#else
    constexpr uint32_t N = get_compile_time_arg_val(SKV4_ARG_CT_N);
    constexpr uint32_t TOTAL = get_compile_time_arg_val(SKV4_ARG_CT_TOTAL);
    constexpr uint32_t LIVE = get_compile_time_arg_val(SKV4_ARG_CT_LIVE);
#endif
#else
    constexpr uint32_t N = get_compile_time_arg_val(SKV4_ARG_CT_N);
    constexpr uint32_t TOTAL = get_compile_time_arg_val(SKV4_ARG_CT_TOTAL);
    constexpr uint32_t LIVE = get_compile_time_arg_val(SKV4_ARG_CT_LIVE);
#endif
    constexpr uint32_t P = get_compile_time_arg_val(SKV4_ARG_CT_P);
    constexpr uint32_t OUT = get_compile_time_arg_val(SKV4_ARG_CT_OUT);
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if !SKV4_CODEGEN_DYNAMIC
    constexpr uint32_t MAX_LOCAL = get_compile_time_arg_val(SKV4_ARG_CT_MAX_LOCAL);
#endif
#else
    constexpr uint32_t MAX_LOCAL = get_compile_time_arg_val(SKV4_ARG_CT_MAX_LOCAL);
#endif
#if SKV4_CODEGEN_DIRECT_ROWS
    constexpr auto ta = TensorAccessorArgs<SKV4_ARG_CT_ACCESSORS>();
#else
    constexpr auto sa = TensorAccessorArgs<SKV4_ARG_CT_ACCESSORS>();
    constexpr auto ta = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
#endif
    constexpr auto oa = TensorAccessorArgs<ta.next_compile_time_args_offset()>();
    constexpr auto ha = TensorAccessorArgs<oa.next_compile_time_args_offset()>();
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_DUAL_RISC
    constexpr auto ua = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
#if !SKV4_CODEGEN_DIRECT_ROWS
    const auto upper = TensorAccessor(ua, get_arg_val<uint32_t>(SKV4_ARG_RT_UPPER), 16 * SKV4_DIM);
#endif
#endif
#endif
#if !SKV4_CODEGEN_DIRECT_ROWS
    const auto scores = TensorAccessor(sa, get_arg_val<uint32_t>(SKV4_ARG_RT_SCORES), 2048);
#endif
    //4KiB pages spread the lookup across L1 banks. One giant row placed all
    //four cells on bank0 and collided with Stage1.6's static CBs at large pools.
    const auto tags = TensorAccessor(ta, get_arg_val<uint32_t>(SKV4_ARG_RT_TAGS), 4096);
    const auto output = TensorAccessor(oa, get_arg_val<uint32_t>(SKV4_ARG_RT_OUTPUT), 64);
    const auto heads = TensorAccessor(ha, get_arg_val<uint32_t>(SKV4_ARG_RT_HEADS), P * 4);
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if !SKV4_CODEGEN_DYNAMIC
    const uint32_t first = get_arg_val<uint32_t>(SKV4_ARG_RT_FIRST);
    const uint32_t base = get_arg_val<uint32_t>(SKV4_ARG_RT_BASE);
#endif
#else
    const uint32_t first = get_arg_val<uint32_t>(SKV4_ARG_RT_FIRST);
    const uint32_t base = get_arg_val<uint32_t>(SKV4_ARG_RT_BASE);
#endif
    const uint32_t cohort = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT);
    const uint32_t head = get_arg_val<uint32_t>(SKV4_ARG_RT_HEAD);
#if !SKV4_CODEGEN_DIRECT_CIDS
    const uint32_t root_x = get_arg_val<uint32_t>(SKV4_ARG_RT_ROOT_X);
    const uint32_t root_y = get_arg_val<uint32_t>(SKV4_ARG_RT_ROOT_Y);
#endif
    const uint32_t parent_x = get_arg_val<uint32_t>(SKV4_ARG_RT_PARENT_X);
    const uint32_t parent_y = get_arg_val<uint32_t>(SKV4_ARG_RT_PARENT_Y);
    const uint32_t parent_level = get_arg_val<uint32_t>(SKV4_ARG_RT_PARENT_LEVEL);
    const uint32_t scratch = get_write_ptr(SKV4_CB_SELECTOR_SCRATCH);
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
#if SKV4_CODEGEN_DIRECT_ROWS
    cb_wait_front(SKV4_CB_SCORE_ROUTE, 1);
    auto route = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_SCORE_ROUTE));
    const uint32_t LIVE = route[0], remap_base = route[1];
    const uint32_t FIRST_CHUNK = route[2], END_CHUNK = route[3], TOTAL_CHUNKS = route[4];
    const uint32_t WORKER = route[5], WORKERS = route[6], groups = route[7];
    const uint32_t score_slot = route[8];
#if !SKV4_CODEGEN_DIRECT_CIDS
    const uint32_t union_xy_base = SKV4_ARG_RT_SCORE_XY + route[9] * 14;
#endif
    cb_pop_front(SKV4_CB_SCORE_ROUTE, 1);
    const auto upper = TensorAccessor(ua, get_arg_val<uint32_t>(SKV4_ARG_RT_ALL_UPPER+score_slot), 16 * SKV4_DIM);
    const uint32_t N = (END_CHUNK - FIRST_CHUNK) * 32;
    const uint32_t TOTAL = (LIVE + 31) & ~31u;
#else
    // Read only the count header first. Writer independently derives the
    // same chunk partition as NCRISC, so no RISC-to-RISC control message.
    noc_async_read(tags.get_noc_addr(0), scratch, 64);
    noc_async_read_barrier();
    auto coarse_header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    const uint32_t LIVE = coarse_header[0];
    const uint32_t remap_base = coarse_header[3];
    const uint32_t TOTAL_CHUNKS = (LIVE + 31) / 32;
    const uint32_t WORKER = get_arg_val<uint32_t>(SKV4_ARG_RT_WORKER);
    const uint32_t WORKERS = get_arg_val<uint32_t>(SKV4_ARG_RT_WORKERS);
    const uint32_t FIRST_CHUNK = TOTAL_CHUNKS * WORKER / WORKERS;
    const uint32_t END_CHUNK = TOTAL_CHUNKS * (WORKER + 1) / WORKERS;
    const uint32_t first = FIRST_CHUNK;
    const uint32_t N = (END_CHUNK - FIRST_CHUNK) * 32;
    const uint32_t TOTAL = TOTAL_CHUNKS * 32;
    const uint32_t base = TOTAL_CHUNKS * (cohort * 4) / WORKERS * 32;
#endif
#endif
#endif
#if SKV4_CODEGEN_DYNAMIC
    // This RISC never advances the local CB pointer. The NCRISC publishes
    // each prefix through the upper-job CB before BRISC consumes it.
    auto masks = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(
        get_read_ptr(SKV4_CB_SELECTED_TAGS));
#else
    auto masks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
#endif
#if SKV4_CODEGEN_DIRECT_ROWS
    const uint32_t rows_addr = get_read_ptr(SKV4_CB_HEAD_ROWS);
#else
    const uint32_t rows_addr = scratch + MAX_LOCAL * 4;
    auto row_pairs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_addr);
#endif
#if !SKV4_CODEGEN_DYNAMIC
    for (uint32_t copied = 0; copied < N * 4;) {
#if SKV4_CODEGEN_EXTERNAL_TAGS
        const uint32_t offset = (get_arg_val<uint32_t>(SKV4_ARG_RT_TAG_HEADER) + first * 32) * 4 + copied;
#else
        const uint32_t offset = first * 32 * 4 + copied;
#endif
        const uint32_t page_left = 4096 - offset % 4096;
        const uint32_t bytes = N * 4 - copied < page_left ? N * 4 - copied : page_left;
        noc_async_read(tags.get_noc_addr(offset / 4096) + offset % 4096,
            scratch + copied, bytes);
        copied += bytes;
    }
    noc_async_read_barrier();
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
    { DeviceZoneScopedN("FINE_SCORE_ROUTE");
#endif
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_DUAL_RISC
#if SKV4_CODEGEN_DIRECT_CIDS
    const uint32_t upper_cache = get_write_ptr(SKV4_CB_UNION_SCRATCH);
#else
    const uint32_t upper_cache = get_write_ptr(SKV4_CB_UPPER_CACHE);
#endif
    uint32_t cached_upper_block = 0xffffffffu;
    constexpr uint32_t block_bytes = 8 * SKV4_DIM;
    uint32_t slot = 0;
    auto request_block = [&](uint32_t block, uint32_t offset) {
        noc_async_read(upper.get_noc_addr(block >> 1) + (block & 1u) * block_bytes,
                       upper_cache + offset, block_bytes);
    };
    auto service_upper = [&]() {
        const auto job = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_UPPER_JOB));
        const uint32_t target = job[0];
        const uint32_t input_chunk = job[1];
        const uint32_t count = job[2];
        const auto tags_in_job = masks + input_chunk * 32;
        // Every new block consumes one slot. With a cross-tile hit at
        // most 31 new blocks follow it, so that slot cannot wrap early.
        uint32_t source[32];
        for (uint32_t row = 0; row < count; ++row) {
            const uint32_t key = tags_in_job[row] & 0x0fffffffu;
            const uint32_t block = key >> 5;
            if (block != cached_upper_block) {
                slot = (slot + 1) & 31u;
                request_block(block, slot * block_bytes);
                cached_upper_block = block;
            }
            const uint32_t k = key & 31u;
            source[row] = upper_cache + slot * block_bytes + (k / 16) * 256 + (k % 16) * 8;
        }
        noc_async_read_barrier();
        // Isolate the scatter from the union owner's live registers.
        auto scatter = [&]() __attribute__((noinline)) {
            for (uint32_t row = 0; row < count; ++row) {
                const auto src = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(source[row]);
                auto out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    target + (row / 16) * 2048 + (row % 16) * 64 + 1024);
                // Gather the independent upper-plane words before using them.
                // Each four-word group comes from two pairs 32 words apart.
                constexpr uint32_t WORDS = SKV4_DIM / 16, BATCH = 8;
                #pragma GCC unroll 4
                for (uint32_t first = 0; first < WORDS; first += BATCH) {
                    uint32_t words[BATCH];
                    const uint32_t take = WORDS - first < BATCH ? WORDS - first : BATCH;
                    #pragma GCC unroll 8
                    for (uint32_t i = 0; i < take; ++i) {
                        const uint32_t j = first + i;
                        words[i] = src[(j / 4) * 128 + (j / 2 % 2) * 32 + j % 2];
                    }
                    #pragma GCC unroll 8
                    for (uint32_t i = 0; i < take; ++i) out[first+i] = words[i];
                }
            }
        };
        scatter();
        __sync_synchronize();
        cb_pop_front(SKV4_CB_UPPER_JOB, 1);
        cb_reserve_back(SKV4_CB_UPPER_DONE, 1);
        cb_push_back(SKV4_CB_UPPER_DONE, 1);
    };
#endif
#endif
#else
    constexpr uint32_t N = get_compile_time_arg_val(SKV4_ARG_CT_N), SCORE = get_compile_time_arg_val(SKV4_ARG_CT_SCORE);
    constexpr auto oa = TensorAccessorArgs<SKV4_ARG_CT_ACCESSORS>();
    constexpr uint32_t CB = SCORE ? 16 : 1, TILES = SCORE ? 1 : SKV4_TILES;
    const auto output = TensorAccessor(oa, get_arg_val<uint32_t>(SKV4_ARG_RT_OUTPUT), 2048);
#endif
#if SKV4_CODEGEN_DIRECT_ROWS
#if SKV4_PROFILE_PACKED_CLOCKS
    const uint32_t service_start = skv_tick();
#endif
    // Upper-plane jobs must progress until the last score reaches PACK.
    while (!cb_pages_available_at_front(SKV4_CB_HEAD_ROWS, 1)) {
        if (cb_pages_available_at_front(SKV4_CB_UPPER_JOB, 1)) service_upper();
    }
#if SKV4_PROFILE_PACKED_CLOCKS
    skv_sum_FN_SERVICE_WAIT += skv_tick() - service_start;
#endif
#else
    for (uint32_t chunk = 0; chunk < N / 32; ++chunk) {
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_DUAL_RISC
            uint32_t tp_FN_SERVICE_WAIT=skv_tick();
#else
            uint32_t tp_FN_SCORE_WAIT=skv_tick();
#endif
#else
            uint32_t tp_FN_SCORE_WAIT=skv_tick();
#endif
#else
        uint32_t tp_FP_W_SCORE_WAIT=skv_tick();
#endif
#endif
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_DUAL_RISC
        while (!cb_pages_available_at_front(SKV4_CB_SCORE_TILES, 1)) {
            if (cb_pages_available_at_front(SKV4_CB_UPPER_JOB, 1)) service_upper();
        }
#else
        cb_wait_front(SKV4_CB_SCORE_TILES, 1);
#endif
#else
        cb_wait_front(SKV4_CB_SCORE_TILES, 1);
#endif
#else
        cb_wait_front(CB, TILES);
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_DUAL_RISC
            skv_sum_FN_SERVICE_WAIT+=skv_tick()-tp_FN_SERVICE_WAIT;
#else
            skv_sum_FN_SCORE_WAIT+=skv_tick()-tp_FN_SCORE_WAIT;
#endif
#else
            skv_sum_FN_SCORE_WAIT+=skv_tick()-tp_FN_SCORE_WAIT;
#endif
            uint32_t tp_FN_SCORE_STORE=skv_tick();
#else
        skv_sum_FP_W_SCORE_WAIT+=skv_tick()-tp_FP_W_SCORE_WAIT;
        uint32_t tp_FP_W_SCORE_STORE=skv_tick();
#endif
#endif
#if SKV4_CODEGEN_SELECT
        const uint32_t address = get_read_ptr(SKV4_CB_SCORE_TILES);
        const auto tile_pairs = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(address);
        // Keep the diagnostic device-score tensor unchanged (unmasked).
        noc_async_write(address, scores.get_noc_addr(first + chunk), 2048);
        for (uint32_t j = 0; j < 32; j += 2) {
            const uint32_t pos = chunk * 32 + j;
            // Read each tag once for the whole GQA group. LIVE clipping also
            // masks a single valid low half in an odd final pair.
            const uint32_t eligible0 = first * 32 + pos < LIVE ? masks[pos] >> 28 : 0;
            const uint32_t eligible1 = first * 32 + pos + 1 < LIVE ? masks[pos + 1] >> 28 : 0;
            for (uint32_t h = 0; h < 4; ++h) {
                const uint32_t tile_pos = h * 16 + (j & 15u) + (j / 16) * 256;
                const uint32_t keep = ((0u - ((eligible0 >> h) & 1u)) & 0xffffu)
                    | ((0u - ((eligible1 >> h) & 1u)) << 16);
                row_pairs[(h * N + pos) >> 1] =
                    (tile_pairs[tile_pos >> 1] & keep) | (0xff80ff80u & ~keep);
            }
#else
        for (uint32_t t = 0; t < TILES; ++t) {
            noc_async_write(get_read_ptr(CB) + t * 2048,
                output.get_noc_addr((get_arg_val<uint32_t>(SKV4_ARG_RT_FIRST) + chunk) * TILES + t), 2048);
#endif
        }
        noc_async_write_barrier();
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_CODEGEN_SELECT
            skv_sum_FN_SCORE_STORE+=skv_tick()-tp_FN_SCORE_STORE;
#else
        skv_sum_FP_W_SCORE_STORE+=skv_tick()-tp_FP_W_SCORE_STORE;
#endif
#endif
#if SKV4_CODEGEN_SELECT
        cb_pop_front(SKV4_CB_SCORE_TILES, 1);
    }
#endif
#endif
#if SKV4_CODEGEN_SELECT
#if SKV4_CODEGEN_DIRECT_ROWS
    // Route contiguous score runs to the original cohort and K512 lane.
    // Static intervals can touch two cohorts. A rounded-empty intersection
    // must still notify every destination once for the fixed fan-in.
    const uint32_t group0 = WORKER * groups / WORKERS;
    const uint32_t last = ((WORKER + 1) * groups - 1) / WORKERS;
    const uint32_t destinations = last + 1 - group0;
    // Fixed XY stride even when a short codebook needs fewer cohorts.
    const uint32_t xy_base = SKV4_ARG_RT_SCORE_XY + score_slot * 14 + group0 * 2;
    auto score_xy = [&](uint32_t i) {
        const uint32_t pair = get_arg_val<uint32_t>(xy_base + i / 2);
        return (pair >> (16 * (i & 1))) & 65535;
    };
    uint32_t begin = FIRST_CHUNK;
    uint32_t group_start = TOTAL_CHUNKS * group0 / groups;
    for (uint32_t d = 0; d < destinations; ++d) {
        const uint32_t end = d+1 == destinations
            ? END_CHUNK : TOTAL_CHUNKS * (group0+1) / groups;
        for (uint32_t h = 0; h < 4; ++h) {
            const uint32_t xy = score_xy(d * 4 + h);
            uint32_t src = rows_addr + h * N * 2 + (begin - FIRST_CHUNK) * 64;
            uint32_t offset = begin - group_start;
            uint32_t left = end - begin;
            while (left) {
                const uint32_t slot = offset & 15;
                const uint32_t take = left < 16 - slot ? left : 16 - slot;
                const uint32_t dst = get_write_ptr(SKV4_CB_LOCAL_SCORE_TILES)
                    + (offset >> 4) * 2048 + slot * 64;
                noc_async_write(src, get_noc_addr(xy & 255, xy >> 8, dst), take * 64);
                src += take * 64;
                offset += take;
                left -= take;
            }
        }
        group_start = begin = end;
    }
    noc_async_write_barrier();
    cb_pop_front(SKV4_CB_HEAD_ROWS, 1);
    for (uint32_t i = 0; i < destinations * 4; ++i) {
        const uint32_t xy = score_xy(i);
        noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8,
            get_semaphore(SKV4_SEM_COHORT_SCORES_READY)), 1);
    }
#else
    for (uint32_t h = 0; h < 4; ++h) {
        const uint32_t x = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT_PEERS + h * 2);
        const uint32_t y = get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT_PEERS_Y + h * 2);
        // K512 consumes one half-filled physical tile per 512 scores. Split
        // only at those page boundaries; each span remains one bulk NoC.
        uint32_t src = rows_addr + h * N * 2;
        uint32_t offset = first * 32 - base;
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
        }
    }
    noc_async_write_barrier();
#if SKV4_CODEGEN_DIRECT_ROWS
    cb_pop_front(SKV4_CB_HEAD_ROWS, 1);
#endif
    for (uint32_t h = 0; h < 4; ++h) {
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT_PEERS + h * 2),
            get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT_PEERS_Y + h * 2), get_semaphore(SKV4_SEM_COHORT_SCORES_READY)), 1);
    }
#endif
#else
        cb_pop_front(CB, TILES);
    }
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_CODEGEN_SELECT
    }
    { DeviceZoneScopedN("FINE_FRONTIER_WAIT_SEND");
#else
    DeviceTimestampedData("SKVA_FP_W_SCORE_WAIT",skv_sum_FP_W_SCORE_WAIT);
    DeviceTimestampedData("SKVA_FP_W_SCORE_STORE",skv_sum_FP_W_SCORE_STORE);
    DeviceTimestampedData("SKV_FP_WRITER_E", 0);
#endif
#endif
#if SKV4_CODEGEN_SELECT
    cb_wait_front(SKV4_CB_FRONTIER_VALUES, 1);
#if SKV4_CODEGEN_DIRECT_CIDS
    // Each score producer fences its own remap writes. Only the final
    // frontier joins all producers of this selector, including remote
    // scorers. The root itself may have scored zero tiles.
    const uint32_t table = get_write_ptr(SKV4_CB_UNION_SCRATCH);
    if (!cohort) {
        for (uint32_t offset=0; offset<TOTAL*4;) {
            const uint32_t src=remap_base*4+offset;
            const uint32_t tail=4096-src%4096;
            const uint32_t bytes=TOTAL*4-offset<tail ? TOTAL*4-offset : tail;
            noc_async_read(tags.get_noc_addr(src/4096)+src%4096,table+offset,bytes);
            offset+=bytes;
        }
    }
#endif
    if (cohort) {
        // One bulk packet carries the native fused K512 frontier. The low
        // half already contains the global compact Fine position.
        noc_async_write(get_read_ptr(SKV4_CB_FRONTIER_VALUES), get_noc_addr(parent_x, parent_y,
            get_write_ptr(SKV4_CB_PEER_FRONTIERS) + parent_level * 2048), 2048);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(parent_x, parent_y,
            get_semaphore(SKV4_SEM_FRONTIER_LEVEL_0 + parent_level)), 1);
        cb_pop_front(SKV4_CB_FRONTIER_VALUES, 1);
    }
#else
    }
#endif
#if SKV4_CODEGEN_SELECT
    // Cohort helpers have already sent their parent notification.  Flush that
    // non-posted atomic before the early kernel exit can expose this core's L1
    // semaphore region to the next program.
    noc_async_atomic_barrier();
#if SKV4_PROFILE_PACKED_CLOCKS
    } // FINE_FRONTIER_WAIT_SEND
#endif
#if SKV4_CODEGEN_DIRECT_CIDS
    // The downstream KV bitmap deduplicates all tiles, including repeats
    // within this tile. Each root writes one disjoint P-entry row.
    if (!cohort) {
        static_assert(P%16==0 && P<=512 && OUT>=16+4*P);
        using Words = volatile tt_l1_ptr uint32_t*;
        const auto native=reinterpret_cast<Words>(get_read_ptr(SKV4_CB_FRONTIER_VALUES));
        const auto tags_in=reinterpret_cast<Words>(table);
        auto positions=reinterpret_cast<Words>(scratch);
        const uint32_t dest=table+MAX_TOTAL*4;
        auto cids=reinterpret_cast<Words>(dest);
        noc_async_read_barrier();
        for(uint32_t first=0;first<P;first+=8) {
            const uint32_t lane=(first/32)+(first%32)*16;
            uint32_t pos[8], entry[8];
            #pragma GCC unroll 8
            for(uint32_t j=0;j<8;++j) pos[j]=native[lane+16*j]&65535u;
            #pragma GCC unroll 8
            for(uint32_t j=0;j<8;++j) {
#if SKV4_CODEGEN_PADDED_ROWS
                positions[first+j]=(SKV4_CODEGEN_LIVE_MASK&(1u<<head)) ? pos[j] : 0xffffffffu;
#else
                positions[first+j]=pos[j];
#endif
                entry[j]=pos[j]<LIVE ? tags_in[pos[j]] : 0;
            }
            // Invalid positions and ineligible heads must still poison the
            // downstream status, even when another Q selected the same CID.
            #pragma GCC unroll 8
            for(uint32_t j=0;j<8;++j)
                cids[first+j]=(entry[j]&(1u<<(28+head))) ? entry[j]&0xfffffff : 0xffffffffu;
        }
        cb_pop_front(SKV4_CB_FRONTIER_VALUES,1);
        if (!head) {
            auto header=cids+P;
            for(uint32_t i=0;i<16;++i) header[i]=0;
#if SKV4_CODEGEN_PADDED_ROWS
            header[0]=__builtin_popcount(SKV4_CODEGEN_LIVE_MASK)*P;
#else
            header[0]=4*P;
#endif
            __sync_synchronize();
            noc_async_write(dest+P*4,output.get_noc_addr(0),64);
        }
        noc_async_write(scratch,heads.get_noc_addr(head),P*4);
        for(uint32_t i=0;i<P/16;++i)
            noc_async_write(dest+64*i,output.get_noc_addr(1+head*(P/16)+i),64);
        noc_async_write_barrier();
    }
    for(uint32_t sem=SKV4_SEM_COHORT_SCORES_READY;sem<=SKV4_SEM_UNION_OFFSETS_READY;++sem)
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem)),0);
#else
#if SKV4_CODEGEN_DIRECT_ROWS
    const uint32_t selectors = get_arg_val<uint32_t>(SKV4_ARG_RT_WORKERS);
    const uint32_t owners = selectors >= 16 ? 16 : (selectors >= 8 ? 8 : 4);
    auto union_xy = [&](uint32_t i) {
        const uint32_t pair = get_arg_val<uint32_t>(union_xy_base + i / 2);
        return (pair >> (16 * (i & 1))) & 65535;
    };
#else
    constexpr uint32_t owners = 4;
    auto union_xy = [&](uint32_t i) {
        return get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT_PEERS + 2 * i)
             | (get_arg_val<uint32_t>(SKV4_ARG_RT_COHORT_PEERS_Y + 2 * i) << 8);
    };
#endif
    const uint32_t owner = cohort * 4 + head;
    // A notification can arrive as soon as the first cohort finishes TopK.
    // Only clear semaphores on workers which will no longer receive any.
    if (owner >= owners)
        for (uint32_t sem = SKV4_SEM_COHORT_SCORES_READY; sem <= SKV4_SEM_UNION_OFFSETS_READY; ++sem)
            noc_semaphore_set(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem)), 0);
#if SKV4_PROFILE_PACKED_CLOCKS
    if (owner >= owners) {
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_DUAL_RISC
        DeviceTimestampedData("SKVA_FN_SERVICE_WAIT", skv_sum_FN_SERVICE_WAIT);
#else
        DeviceTimestampedData("SKVA_FN_SCORE_WAIT", skv_sum_FN_SCORE_WAIT);
#endif
#else
        DeviceTimestampedData("SKVA_FN_SCORE_WAIT", skv_sum_FN_SCORE_WAIT);
#endif
        DeviceTimestampedData("SKVA_FN_SCORE_STORE", skv_sum_FN_SCORE_STORE);
        return; }
    DeviceZoneScopedN("FINE_DISTRIBUTED_UNION");
#else
    if (owner >= owners) return;
#endif
    // The first four workers build the per-head bitmaps. The other owners
    // join after sending their own K512 frontiers to the roots.
#if SKV4_PROFILE_PACKED_CLOCKS
    DeviceTimestampedData("SKV_FN_DU_BITMAP_B", 0);
#endif
    /*@FN_DU_BITMAP_B*/
    const uint32_t union_scratch = get_write_ptr(SKV4_CB_UNION_SCRATCH);
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
    constexpr uint32_t MAX_BITMAP_PAGES = (MAX_TOTAL + 511) / 512;
    constexpr uint32_t BITMAP_BYTES = MAX_BITMAP_PAGES * 64;
    constexpr uint32_t MAX_OWNER_PAGES = (MAX_BITMAP_PAGES + 3) / 4;
#else
    constexpr uint32_t BITMAP_PAGES = (TOTAL + 511) / 512;
    constexpr uint32_t BITMAP_BYTES = BITMAP_PAGES * 64;
    constexpr uint32_t MAX_OWNER_PAGES = (BITMAP_PAGES + 3) / 4;
#endif
#else
    constexpr uint32_t BITMAP_PAGES = (TOTAL + 511) / 512;
    constexpr uint32_t BITMAP_BYTES = BITMAP_PAGES * 64;
    constexpr uint32_t MAX_OWNER_PAGES = (BITMAP_PAGES + 3) / 4;
#endif
    // A 16-byte L1 transaction covers 128 consecutive positions. Retain
    // the existing 64-byte aligned CB allocation for the four-owner case.
    const uint32_t blocks = (TOTAL + 127) / 128;
    const uint32_t used_bytes = blocks * 16;
    constexpr uint32_t MAX_SLICE_BYTES = MAX_OWNER_PAGES * 64;
    constexpr uint32_t MAX_OWNER_KEYS = MAX_OWNER_PAGES * 512;
    constexpr uint32_t REMOTE_OFF = BITMAP_BYTES;
    constexpr uint32_t LOOKUP_OFF = REMOTE_OFF + 4 * MAX_SLICE_BYTES;
    constexpr uint32_t LIST_OFF = (LOOKUP_OFF + MAX_OWNER_KEYS * 4 + 63) & ~63;
    constexpr uint32_t CONTROL_OFF =
        (LIST_OFF + (MAX_OWNER_KEYS + 16) * 4 + 63) & ~63;
    constexpr uint32_t OFFSETS_OFF = CONTROL_OFF + 4 * 64;
    constexpr uint32_t HEADER_OFF = OFFSETS_OFF + 64;
    uint32_t local_status = 0;
    if (!cohort) {
        auto positions = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        auto native = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_FRONTIER_VALUES));
        auto own_bitmap = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(union_scratch);
        // An empty lane still owns its share of the bitmap exchange.
#if SKV4_CODEGEN_PADDED_ROWS
        const bool active = SKV4_CODEGEN_LIVE_MASK & (1u << head);
#endif
#if SKV4_CODEGEN_DIRECT_ROWS
        // The count barrier releases LIST_OFF only after every owner
        // drained both maps. Use its first words for NCRISC's own map
        // and the same remote slice offsets as BRISC.
        static_assert(LIST_OFF + LOOKUP_OFF <= CONTROL_OFF);
        cb_reserve_back(SKV4_CB_UPPER_DONE, 1);
        auto req = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_UPPER_DONE));
        req[0] = P;
#if SKV4_CODEGEN_PADDED_ROWS
        if (!active) req[0] = 0;
#endif
        req[1] = used_bytes;
        req[2] = union_scratch + LIST_OFF;
        req[3] = get_read_ptr(SKV4_CB_FRONTIER_VALUES);
        req[4] = scratch;
        __sync_synchronize();
        cb_push_back(SKV4_CB_UPPER_DONE, 1);
        constexpr uint32_t columns = 16;
#else
        constexpr uint32_t columns = 32;
#endif
        for (uint32_t offset = 0; offset < used_bytes; offset += MEM_ZEROS_SIZE) {
            const uint32_t left = used_bytes - offset;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), union_scratch + offset,
                           left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        // Walk contiguous groups of native ranks. Scatter positions in the
        // original order. Bitmap updates commute even when a word repeats.
        for (uint32_t col = 0; col < columns; ++col) {
#if SKV4_CODEGEN_PADDED_ROWS
            if (!active) break;
#endif
            if (P == 256) {
                uint32_t ids[8];
                #pragma GCC unroll 8
                for (uint32_t row=0; row<8; ++row)
                    ids[row] = native[col*16 + row] & 0xffffu;
                #pragma GCC unroll 8
                for (uint32_t row=0; row<8; ++row)
                    positions[row*32 + col] = ids[row];
                // Two ranks can share a word. Retain the ordered read/modify/write.
                #pragma GCC unroll 8
                for (uint32_t row=0; row<8; ++row) {
                    const uint32_t i = ids[row];
                    if (i >= LIVE) local_status = 1;
                    else own_bitmap[i / 32] |= 1u << (i % 32);
                }
            } else {
                #pragma GCC unroll 8
                for (uint32_t row = 0; row < (P + 31) / 32; ++row) {
                    const uint32_t rank = row * 32 + col;
                    if (rank < P) {
                        const uint32_t i = native[col * 16 + row] & 0xffffu;
                        positions[rank] = i;
                        if (i >= LIVE) local_status = 1;
                        else own_bitmap[i / 32] |= 1u << (i % 32);
                    }
                }
            }
        }
#if SKV4_CODEGEN_DIRECT_ROWS
        cb_wait_front(SKV4_CB_UPPER_JOB, 1);
        local_status |= *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(SKV4_CB_UPPER_JOB));
        cb_pop_front(SKV4_CB_UPPER_JOB, 1);
#endif
        cb_pop_front(SKV4_CB_FRONTIER_VALUES, 1);
        __sync_synchronize();
        // The diagnostic result stays in scratch through the final barrier.
#if SKV4_CODEGEN_PADDED_ROWS
        if (!active)
            for (uint32_t i = 0; i < P; ++i) positions[i] = 0xffffffffu;
#endif
        noc_async_write(scratch, heads.get_noc_addr(head), P * 4);
    }
#if SKV4_PROFILE_PACKED_CLOCKS
    DeviceTimestampedData("SKV_FN_DU_BITMAP_E", 0);
#endif
    /*@FN_DU_BITMAP_E*/
    // One barrier after all four local bitmaps exist.  Root zero releases the
    // other roots; subsequent transfers are one bulk bitmap slice per peer.
#if SKV4_PROFILE_PACKED_CLOCKS
    DeviceTimestampedData("SKV_FN_DU_EXCHANGE_B", 0);
#endif
    /*@FN_DU_EXCHANGE_B*/
    if (!cohort)
        noc_semaphore_inc(get_noc_addr(root_x, root_y, get_semaphore(SKV4_SEM_UNION_BITMAPS_READY)), 1);
    if (!owner) {
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_UNION_BITMAPS_READY)), 4);
        for (uint32_t h = 1; h < owners; ++h) {
            const uint32_t xy = union_xy(h);
            noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_semaphore(SKV4_SEM_UNION_BITMAPS_READY)), 1);
        }
    } else {
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_UNION_BITMAPS_READY)), 1);
    }
    const uint32_t shift = owners == 16 ? 4 : (owners == 8 ? 3 : 2);
    const uint32_t page_first = blocks * owner >> shift;
    const uint32_t page_end = blocks * (owner + 1) >> shift;
    const uint32_t owner_pages = page_end - page_first;
    const uint32_t first_pos = page_first * 128;
    const uint32_t owner_keys =
        TOTAL - first_pos < owner_pages * 128 ? TOTAL - first_pos : owner_pages * 128;
    if (owner_pages) {
        for (uint32_t h = 0; h < 4; ++h) {
            if (h == owner) continue;
            const uint32_t xy = union_xy(h);
            const uint32_t from = union_scratch + page_first * 16;
            const uint32_t to = union_scratch + REMOTE_OFF + h * MAX_SLICE_BYTES;
            noc_async_read(get_noc_addr(xy & 255, xy >> 8, from), to, owner_pages * 16);
#if SKV4_CODEGEN_DIRECT_ROWS
            noc_async_read(get_noc_addr(xy & 255, xy >> 8, from + LIST_OFF),
                to + LIST_OFF, owner_pages * 16);
#endif
        }
    }
    // Load only this owner's contiguous tag slice, rather than all tags on one
    // root.  Slice starts are 512-byte aligned and retain narrow-transfer alignment.
    for (uint32_t copied = 0; copied < owner_keys * 4;) {
#if SKV4_CODEGEN_EXTERNAL_TAGS
#if SKV4_CODEGEN_DYNAMIC
        const uint32_t logical = (remap_base + first_pos) * 4 + copied;
#else
        const uint32_t logical = (get_arg_val<uint32_t>(SKV4_ARG_RT_TAG_HEADER) + first_pos) * 4 + copied;
#endif
#else
        const uint32_t logical = first_pos * 4 + copied;
#endif
        const uint32_t page_left = 4096 - logical % 4096;
        const uint32_t bytes = owner_keys * 4 - copied < page_left
            ? owner_keys * 4 - copied : page_left;
        noc_async_read(tags.get_noc_addr(logical / 4096) + logical % 4096,
            union_scratch + LOOKUP_OFF + copied, bytes);
        copied += bytes;
    }
    noc_async_read_barrier();
#if SKV4_PROFILE_PACKED_CLOCKS
    DeviceTimestampedData("SKV_FN_DU_EXCHANGE_E", 0);
#endif
    /*@FN_DU_EXCHANGE_E*/
    auto lookup = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(union_scratch + LOOKUP_OFF);
    // Visit positions in ascending order. Even an all-live bitmap cannot
    // advance the compact write cursor beyond the current tag.
#if SKV4_PROFILE_PACKED_CLOCKS
    DeviceTimestampedData("SKV_FN_DU_COUNT_B", 0);
#endif
    /*@FN_DU_COUNT_B*/
    const auto bitmap0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        owner == 0 ? union_scratch + page_first * 16
                  : union_scratch + REMOTE_OFF);
    const auto bitmap1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        owner == 1 ? union_scratch + page_first * 16
                  : union_scratch + REMOTE_OFF + MAX_SLICE_BYTES);
    const auto bitmap2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        owner == 2 ? union_scratch + page_first * 16
                  : union_scratch + REMOTE_OFF + 2 * MAX_SLICE_BYTES);
    const auto bitmap3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        owner == 3 ? union_scratch + page_first * 16
                  : union_scratch + REMOTE_OFF + 3 * MAX_SLICE_BYTES);
    uint32_t count = 0;
    for (uint32_t w = 0; w < owner_pages * 4; ++w) {
        uint32_t word0 = bitmap0[w], word1 = bitmap1[w];
        uint32_t word2 = bitmap2[w], word3 = bitmap3[w];
#if SKV4_CODEGEN_DIRECT_ROWS
        // Merge only the owner's slice, in parallel on all owners.
        constexpr uint32_t delta = LIST_OFF / 4;
        word0 |= bitmap0[w + delta];
        word1 |= bitmap1[w + delta];
        word2 |= bitmap2[w + delta];
        word3 |= bitmap3[w + delta];
#endif
        uint32_t remaining = word0 | word1 | word2 | word3;
        const uint32_t global = first_pos + w * 32;
        // A shared position loads its tag once, but retain both outcomes:
        // any eligible selecting head accepts it, while any forbidden
        // selecting head still sets the same error status as before.
        if (global + 32 > LIVE) {
            const uint32_t valid = global < LIVE ? (1u << (LIVE - global)) - 1 : 0;
            if (remaining & ~valid) local_status = 1;
            remaining &= valid;
        }
        while (remaining) {
            const uint32_t b = __builtin_ctz(remaining);
            const uint32_t local = w * 32 + b;
            const uint32_t tag = lookup[local];
            const uint32_t eligible_heads = tag >> 28;
            const uint32_t selected_heads =
                ((word0 >> b) & 1u) |
                (((word1 >> b) & 1u) << 1) |
                (((word2 >> b) & 1u) << 2) |
                (((word3 >> b) & 1u) << 3);
            if (selected_heads & ~eligible_heads & 15u)
                local_status = 1;
            if (selected_heads & eligible_heads)
                lookup[count++] = tag & 0x0fffffffu;
            remaining &= remaining - 1;
        }
    }
    auto control = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        union_scratch + CONTROL_OFF + owner * 16);
    control[0] = count;
    control[1] = local_status;
    __sync_synchronize();
    if (owner) {
        noc_async_write(reinterpret_cast<uint32_t>(control),
            get_noc_addr(root_x, root_y, union_scratch + CONTROL_OFF + owner * 16), 16);
        noc_async_write_barrier();
    }
    noc_semaphore_inc(get_noc_addr(root_x, root_y, get_semaphore(SKV4_SEM_UNION_COUNTS_READY)), 1);
    uint32_t prefix = 0;
    if (owner == 0) {
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_UNION_COUNTS_READY)), owners);
        uint32_t total = 0;
        uint32_t status = 0;
        for (uint32_t h = 0; h < owners; ++h) {
            auto c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                union_scratch + CONTROL_OFF + h * 16);
            // Each non-root receives exactly one value and resets it on
            // exit. Prefix zero also needs a positive ready notification.
            if (h) {
                const uint32_t xy = union_xy(h);
                noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8,
                    get_semaphore(SKV4_SEM_UNION_OFFSETS_READY)), total + 1);
            }
            total += c[0];
            status |= c[1];
        }
        auto header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            union_scratch + HEADER_OFF);
        for (uint32_t j = 0; j < 16; ++j) header[j] = 0xffffffff;
        header[0] = total;
        header[1] = status;
        __sync_synchronize();
        noc_async_write(reinterpret_cast<uint32_t>(header), output.get_noc_addr(0), 64);
    } else {
        auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            get_semaphore(SKV4_SEM_UNION_OFFSETS_READY));
        noc_semaphore_wait_min(ready, 1);
        prefix = *ready - 1;
    }
#if SKV4_PROFILE_PACKED_CLOCKS
    DeviceTimestampedData("SKV_FN_DU_COUNT_E", 0);
#endif
    /*@FN_DU_COUNT_E*/
    // The offset is known only after the count exchange. Align the compact
    // list for narrow NoC writes without walking the bitmap a second time.
#if SKV4_PROFILE_PACKED_CLOCKS
    DeviceTimestampedData("SKV_FN_DU_ENUM_B", 0);
#endif
    /*@FN_DU_ENUM_B*/
    auto list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        union_scratch + LIST_OFF) + (prefix & 15u);
    const uint32_t emitted = count;
    uint32_t index = 0;
    for (; index + 8 <= emitted; index += 8) {
        uint32_t values[8];
        #pragma GCC unroll 8
        for (uint32_t j=0; j<8; ++j) values[j] = lookup[index+j];
        #pragma GCC unroll 8
        for (uint32_t j=0; j<8; ++j) list[index+j] = values[j];
    }
    for (; index < emitted; ++index) list[index] = lookup[index];
#if SKV4_PROFILE_PACKED_CLOCKS
    DeviceTimestampedData("SKV_FN_DU_ENUM_E", 0);
#endif
    /*@FN_DU_ENUM_E*/
#if SKV4_PROFILE_PACKED_CLOCKS
    DeviceTimestampedData("SKV_FN_DU_EXPORT_B", 0);
#endif
    /*@FN_DU_EXPORT_B*/
    uint32_t copied = 0;
    const uint32_t logical_start = (16 + prefix) * 4;
    const uint32_t list_addr = reinterpret_cast<uint32_t>(list);
    while (copied < emitted * 4) {
        const uint32_t logical = logical_start + copied;
        const uint32_t bytes = emitted * 4 - copied < 64 - logical % 64
            ? emitted * 4 - copied : 64 - logical % 64;
        noc_async_write(list_addr + copied,
            output.get_noc_addr(logical / 64) + logical % 64, bytes);
        copied += bytes;
    }
    noc_async_write_barrier();
    // The distributed-union path issues several remote semaphore trains.
    // Device kernel completion does not implicitly flush non-posted atomics.
#if SKV4_PROFILE_PACKED_CLOCKS
    DeviceTimestampedData("SKV_FN_DU_REPLAY_CLEANUP_B", 0);
#else
#if SKV4_PROFILE_CLEANUP_CLOCKS
    DeviceTimestampedData("SKV_FN_DU_REPLAY_CLEANUP_B", 0);
#endif
#endif
    /*@FN_DU_REPLAY_CLEANUP_B*/
    noc_async_atomic_barrier();
    for (uint32_t sem = SKV4_SEM_COHORT_SCORES_READY; sem <= SKV4_SEM_UNION_OFFSETS_READY; ++sem)
        noc_semaphore_set(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem)), 0);
    /*@FN_DU_REPLAY_CLEANUP_E*/
#if SKV4_PROFILE_PACKED_CLOCKS
    DeviceTimestampedData("SKV_FN_DU_REPLAY_CLEANUP_E", 0);
    DeviceTimestampedData("SKV_FN_DU_EXPORT_E", 0);
#else
#if SKV4_PROFILE_CLEANUP_CLOCKS
    DeviceTimestampedData("SKV_FN_DU_REPLAY_CLEANUP_E", 0);
#endif
#endif
    /*@FN_DU_EXPORT_E*/
#endif
#if SKV4_PROFILE_PACKED_CLOCKS
#if SKV4_CODEGEN_SHARED_UPPER
#if SKV4_CODEGEN_DUAL_RISC
    DeviceTimestampedData("SKVA_FN_SERVICE_WAIT",skv_sum_FN_SERVICE_WAIT);
#else
    DeviceTimestampedData("SKVA_FN_SCORE_WAIT",skv_sum_FN_SCORE_WAIT);
#endif
#else
    DeviceTimestampedData("SKVA_FN_SCORE_WAIT",skv_sum_FN_SCORE_WAIT);
#endif
    DeviceTimestampedData("SKVA_FN_SCORE_STORE",skv_sum_FN_SCORE_STORE);
#endif
}
#endif
"""
        )
    )
