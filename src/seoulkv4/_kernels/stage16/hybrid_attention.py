"""Compute dense FP8 QK and consume the finished Stage II retrieval scores."""

from seoulkv4._spec import kernel_layout
from seoulkv4._kernels.codegen import attention
from seoulkv4._kernels.common.argument_abi import CompileABI, layout
from seoulkv4._kernels.common.refinement_abi import (
    InlineAttentionCB as InlineCB,
    RefinementCB as CB,
)
from seoulkv4._kernels.common.cb_layout import cpp_defines, direct_fp32_config

RC = CompileABI(layout("context", "handoff_bytes"), ("query", "ids", "dense", "values"))
RR = layout("query", "ids", "dense", "values", "slot", "head")
RC_GROW = CompileABI(layout("context", "handoff_bytes"), (*RC.tensors, "visible_end"))
RR_GROW = layout("query", "ids", "dense", "values", "slot", "head", "visible_end")
WC = CompileABI(layout("context"), ("values", "output"))
WR = layout("values", "output", "slot", "head")
RESIDENT_SLOT = layout("query_slot", "packet_slot")
OUTPUT_BLOCK = layout("block")
MESSAGE = layout("ids_l1", "rows_l1")

INCLUDES = r"""
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#define kernel_main unused_sparse_sdpa_entry
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sparse_sdpa_compute.cpp"
#undef kernel_main
"""

# Same streaming softmax recurrence as TT-Metal v0.77.0 sparse_sdpa_compute.cpp
# (Tenstorrent USA, Inc., Apache-2.0), with an independent retrieval chunk.
COMPUTE = r"""
#if SKV4_WIDE_ACCUMULATION
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

// Feed each local numerator and the partial denominator through one FP32
// ring. The corrected totals reach BF16 only once, before normalization.
template<uint32_t T>
__attribute__((noinline,noclone)) void accumulate_long_window(
        uint32_t part, uint32_t sum, uint32_t result, uint32_t total,
        bool previous, bool last) {
    static_assert(compute_kernel_lib::DEST_AUTO_LIMIT >= 7);
    constexpr uint32_t acc=SKV4_CB_EXCHANGE_TILES, corr=SKV4_CB_ATTENTION_CORRECTION;
    cb_wait_front(part,T);
    cb_wait_front(sum,1);
    if(previous) {
        cb_wait_front(acc,T+1);
        cb_wait_front(corr,1);
    }
    if(last) {
        cb_reserve_back(result,T);
        cb_reserve_back(total,1);
    } else {
        cb_reserve_back(acc,T+1);
        pack_reconfig_data_format(acc);
    }
    const uint32_t dest=last ? result : acc;
    PACK((llk_pack_init<ckernel::PackMode::Default,false,false,false>(dest,1)));
    // Dst 0..2 holds current tiles, 3..5 the running total and 6 the
    // rescaling column exp((old_max-new_max) * scale).
    for(uint32_t start=0;start<T+1;start+=3) {
        const uint32_t count=T+1-start<3 ? T+1-start : 3;
        tile_regs_acquire();
        copy_tile_to_dst_init_short(part);
        for(uint32_t i=0;i<count;++i) {
            const uint32_t t=start+i;
            copy_tile(t==T ? sum : part,t==T ? 0 : t,i);
        }
        if(previous) {
            copy_tile(corr,0,6);
            copy_tile_to_dst_init_short_with_dt(part,acc);
            for(uint32_t i=0;i<count;++i) copy_tile(acc,start+i,i+3);
            copy_tile_to_dst_init_short_with_dt(acc,part);
            sfpu_mul_bcast_col_init();
            for(uint32_t i=0;i<count;++i) sfpu_mul_bcast_col(i+3,6);
            add_binary_tile_init();
            for(uint32_t i=0;i<count;++i) add_binary_tile(i,i+3,i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for(uint32_t i=0;i<count;++i) {
            const uint32_t t=start+i;
            if(last && t==T) pack_tile<true>(i,total,0);
            else pack_tile<true>(i,dest,t);
        }
        tile_regs_release();
    }
    cb_pop_front(part,T);
    cb_pop_front(sum,1);
    if(previous) cb_pop_front(acc,T+1);
    if(last) {
        cb_push_back(result,T);
        cb_push_back(total,1);
    } else {
        cb_push_back(acc,T+1);
        pack_reconfig_data_format(part);
    }
}
#endif

// The Blackhole 8-bit tilizer reads the row stride back on TRISC to
// address the lower faces. Complete the asynchronous UNPACK configuration
// before that read, even when the entire input is already buffered.
template<uint32_t T, uint32_t input, uint32_t output>
inline void tilize_fp8_chunk() {
    namespace cfg = compute_kernel_lib::tilize_config;
    reconfig_data_format_srca(input);
    pack_reconfig_data_format(output);
    tilize_init(input,T,output);
    UNPACK((tensix_sync()));
    compute_kernel_lib::tilize<T,input,output,cfg::InitUninitMode::UninitOnly,
        cfg::WaitMode::WaitBlock,cfg::ReconfigureRegisterDatatypeMode::NoReconfigure>(4,128);
}

#if SKV4_CODEGEN_INLINE_ATTN
static void consume_attention() {
#else
void kernel_main() {
#endif
    constexpr uint32_t T=SKV4_TILES;
    constexpr uint32_t input=SKV4_CB_SPARSE_KV_RECORDS, v=SKV4_CB_LOCAL_FRONTIERS;
    constexpr uint32_t q=SKV4_CB_SPARSE_KV_TILES, k=SKV4_CB_DECODED_KEYS;
    constexpr uint32_t keys=SKV4_CB_PACKED_CANDIDATES, query=SKV4_CB_ATTENTION_QUERY_ROW;
    constexpr uint32_t scale=SKV4_CB_ATTENTION_SCALE, corr=SKV4_CB_ATTENTION_CORRECTION;
    constexpr uint32_t rate=get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::SCALE);
    constexpr uint32_t dst=compute_kernel_lib::DEST_AUTO_LIMIT;
    constexpr uint32_t scores=SKV4_CB_ATTENTION_QK;
    constexpr uint32_t supplied=SKV4_CB_SCORE_TILES;
    CircularBuffer old_max(SKV4_CB_ATTENTION_MAX_A),cur_max(SKV4_CB_ATTENTION_MAX_B);
    CircularBuffer old_sum(SKV4_CB_ATTENTION_SUM_A),cur_sum(SKV4_CB_ATTENTION_SUM_B);
    CircularBuffer old_out(SKV4_CB_ATTENTION_OUT_A),cur_out(SKV4_CB_ATTENTION_OUT_B);
#if SKV4_CODEGEN_INLINE_ATTN
    reconfig_full_operand(query,query);
    pack_reconfig_data_format(q);
    pack_init(q);
#else
    compute_kernel_hw_startup(query,q);
#endif
    compute_kernel_lib::tilize<T,query,q>(1,32);
    cb_wait_front(scale,1);
    cb_wait_front(q,T);
#if SKV4_DEFAULT_WINDOW
    constexpr uint32_t chunks=3;
#else
    constexpr uint32_t control=SKV4_CB_LIVE_CONTROL;
    cb_wait_front(control,1);
    const uint32_t dense=ckernel::read_tile_value(control,0,0);
    cb_pop_front(control,1);
    const uint32_t chunks=(dense+127)/128;
#if SKV4_WIDE_ACCUMULATION
    const bool wide=dense>SKV4_SHORT_DENSE_LIMIT;
#endif
#endif
    for(uint32_t chunk=0;chunk<=chunks;++chunk) {
        const bool retrieve=chunk==chunks;
        const uint32_t logits=retrieve ? supplied : scores;
        if(!retrieve) {
            tilize_fp8_chunk<T,input,v>();
            cb_wait_front(v,4*T);
        }
        cur_sum.reserve_back(1);
        cur_out.reserve_back(T);
        if(!retrieve) {
            tilize_fp8_chunk<T,keys,k>();
            cb_wait_front(k,4*T);
            reconfig_full_operand(k,q);
            pack_reconfig_data_format(scores);
            cb_reserve_back(scores,4);
            mm_no_mop_init_short(q,k,true,1,1,T);
            configure_row_pack_width(scores,1);
            for(uint32_t i=0;i<4;++i)
                blocked_matmul_and_pack<true,1,4>(q,k,scores,0,i*T,0,i,1,1,T,T,true);
            cb_push_back_hold_wr_ptr(scores,4);
            cb_pop_front(k,4*T);
            reconfig_data_format(scores,scale);
#if !SKV4_DEFAULT_WINDOW
            // A short dense chunk precedes the independent 100-score chunk.
            // Zero-filled K/V rows alone would still enter the denominator.
            if(chunk+1==chunks && dense%128) {
                constexpr uint32_t neg=SKV4_CB_ATTENTION_NEG_INF, mask=SKV4_CB_ATTENTION_MASK;
                cb_wait_front(scores,4);
                const uint32_t valid=dense%128;
                if(valid<=96) {
                    cb_wait_front(neg,1);
                    add_bcast_rows_init(scores,neg);
                    configure_single_tile_pack(scores);
                    for(uint32_t t=(valid+31)/32;t<4;++t)
                        add_bcast_row_mask_tile(scores,neg,t);
                    cb_pop_front(neg,1);
                }
                if(valid%32) {
                    cb_wait_front(mask,1);
                    add_bcast_rows_init(scores,mask);
                    configure_single_tile_pack(scores);
                    add_bcast_row_mask_tile(scores,mask,valid/32);
                    cb_pop_front(mask,1);
                }
                pack_to_unpack_sync();
            }
#endif
        } else {
            // The last 128 logits are already tiled with -inf in lanes 100:128.
            reconfig_full_operand(supplied,scale);
            pack_reconfig_data_format(supplied);
        }
        cb_wait_front(logits,4);
        exp_packthread_tile_init<true,rate,InputClamping::None>();
        cur_max.reserve_back(1);
        configure_single_tile_pack(cur_max.get_cb_id());
        if(retrieve)
            reduce_c_row_group<supplied,scale,4>(cur_max.get_cb_id(),old_max.get_cb_id(),0,chunk!=0,1,4);
        else
            reduce_c_row_group<scores,scale,4>(cur_max.get_cb_id(),old_max.get_cb_id(),0,chunk!=0,1,4);
        cur_max.push_back(1);
        sub_exp_block_bcast_cols<false,rate>(logits,cur_max.get_cb_id(),cur_sum.get_cb_id(),4,0,0,1,4);
        pack_to_unpack_sync();
        if(retrieve) {
            // Let max, exp and the partial sum run while both RISCs gather V.
            tilize_fp8_chunk<T,SKV4_CB_PACKED_MIDDLE,v>();
            cb_wait_front(v,4*T);
            reconfig_full_operand(v,logits);
            pack_reconfig_data_format(cur_out.get_cb_id());
        } else {
            reconfig_data_format(v,logits);
        }
        // Reuse each probability tile across adjacent columns of V. Keep
        // the four depth contributions in their original accumulation order.
        constexpr uint32_t width = T <= dst ? T : T / 2;
        static_assert(width <= dst && T % width == 0);
        mm_no_mop_init_short(logits,v,false,width,1,4);
        configure_row_pack_width(cur_out.get_cb_id(),width);
        for(uint32_t i=0;i<T;i+=width)
            blocked_matmul_and_pack<false,T,T>(logits,v,cur_out.get_cb_id(),0,i,0,i,width,1,4,4,true);
        pack_to_unpack_sync();
        reconfig_data_format_srca(logits);
#if SKV4_WIDE_ACCUMULATION
        if(wide) {
            if(chunk) {
                exp_packthread_tile_init<EXP_APPROX_MODE>();
                cb_reserve_back(corr,1);
                sub_exp_first_col_blocks<false,rate>(old_max.get_cb_id(),cur_max.get_cb_id(),corr,0,1);
                cb_push_back(corr,1);
                old_max.pop_front(1);
            }
            cur_sum.push_back(1);
            cur_out.push_back(T);
            cb_pop_front(logits,4);
            cb_pop_front(v,4*T);
            accumulate_long_window<T>(cur_out.get_cb_id(),cur_sum.get_cb_id(),
                old_out.get_cb_id(),old_sum.get_cb_id(),chunk!=0,retrieve);
            if(chunk) cb_pop_front(corr,1);
            swap_cb(old_max,cur_max);
            continue;
        }
#endif
        if(chunk) {
            exp_packthread_tile_init<EXP_APPROX_MODE>();
            cb_reserve_back(corr,1);
            sub_exp_first_col_blocks<false,rate>(old_max.get_cb_id(),cur_max.get_cb_id(),corr,0,1);
            cb_push_back(corr,1);
            PACK((llk_pack_init<ckernel::PackMode::Default,false,false,false>(cur_out.get_cb_id(),dst)));
            pack_reconfig_l1_acc(1);
            salad_correct_fused<1,T,dst>(old_out.get_cb_id(),old_sum.get_cb_id(),corr,
                cur_out.get_cb_id(),cur_sum.get_cb_id(),0,0,0);
            pack_reconfig_l1_acc(0);
            cb_pop_front(corr,1);
            old_out.pop_front(T);
            old_max.pop_front(1);
            old_sum.pop_front(1);
        }
        cur_sum.push_back(1);
        cur_out.push_back(T);
        cb_pop_front(logits,4);
        cb_pop_front(v,4*T);
        swap_cb(old_sum,cur_sum);
        swap_cb(old_max,cur_max);
        swap_cb(old_out,cur_out);
    }
    normalize_row_streaming<false,T,dst,SKV4_CB_ATTENTION_COLUMN_IDENTITY,
        SKV4_CB_ATTENTION_RECIPROCAL,SKV4_CB_ATTENTION_OUT_INTERMEDIATE,rate>(
            old_sum.get_cb_id(),old_out.get_cb_id(),1);
    old_max.pop_front(1);
    cb_pop_front(q,T);
}
"""
COMMON = r"""
constexpr uint32_t D=SKV4_DIM;
constexpr uint32_t SCRATCH=SKV4_CB_SHARED_SCRATCH;
constexpr uint32_t KEYS=SKV4_CB_PACKED_CANDIDATES;
constexpr uint32_t READY=SKV4_CB_QUERY_COEFFICIENTS;
constexpr uint32_t ACK=SKV4_CB_TOPK_MERGE_SCRATCH;
constexpr uint32_t RETRIEVED=SKV4_CB_PACKED_MIDDLE;

#if SKV4_DEFAULT_WINDOW
template<uint32_t CB, class Pages>
inline void dense_chunk(const Pages &pages, uint32_t first) {
    cb_reserve_back(CB,128);
    const uint32_t dst=get_write_ptr(CB);
    for(uint32_t page=0;page<64;++page)
        noc_async_read(pages.get_noc_addr(first/2+page),dst+2*D*page,2*D);
    noc_async_read_barrier();
    cb_push_back(CB,128);
}

#else
template<uint32_t CB, bool KEY, class Pages>
inline void dense_chunks(const Pages &pages, uint32_t slot, uint32_t context, uint32_t count) {
    for(uint32_t first=0;first<count;first+=128) {
        const uint32_t live=count-first<128 ? count-first : 128;
        cb_reserve_back(CB,128);
        const uint32_t dst=get_write_ptr(CB);
        for(uint32_t j=0;j<live;++j) {
            const uint32_t pos=first+j;
            const uint32_t row=KEY ? slot*SKV4_KEY_STRIDE+pos :
                slot*context+(pos<SKV4_SINK ? pos : SKV4_LOCAL_BEGIN+pos-SKV4_SINK);
            noc_async_read(pages.get_noc_addr(row/2)+(row%2)*D,dst+j*D,D);
        }
        if(live<128) {
            experimental::CB padding(CB);
            Noc noc;
            noc.async_write_zeros(padding,(128-live)*D,{.offset_bytes=live*D});
            noc.write_zeros_l1_barrier();
        }
        noc_async_read_barrier();
        cb_push_back(CB,128);
    }
}
#endif

template<uint32_t FIRST, class Pages>
inline void gather_values(const Pages &pages, uint32_t slot, uint32_t context,
                          uint32_t ids, uint32_t dst) {
    auto tokens=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids);
    for(uint32_t i=FIRST;i<FIRST+50;++i) {
        const uint32_t id=slot*context+tokens[i];
        noc_async_read(pages.get_noc_addr(id/2)+(id%2)*D,dst+i*D,D);
    }
}
"""

READER = r"""
#if SKV4_CODEGEN_INLINE_ATTN
static void consume_attention() {
#else
void kernel_main() {
#endif
    constexpr auto qa=TensorAccessorArgs<RC_ACCESSORS>();
    constexpr auto ia=TensorAccessorArgs<qa.next_compile_time_args_offset()>();
    constexpr auto da=TensorAccessorArgs<ia.next_compile_time_args_offset()>();
    constexpr auto ma=TensorAccessorArgs<da.next_compile_time_args_offset()>();
    const auto q=TensorAccessor(qa,get_arg_val<uint32_t>(RR_QUERY),2*D);
    [[maybe_unused]] const auto ids=TensorAccessor(ia,get_arg_val<uint32_t>(RR_IDS),get_compile_time_arg_val(RC_HANDOFF_BYTES));
    const auto dense=TensorAccessor(da,get_arg_val<uint32_t>(RR_DENSE),2*D);
    const auto values=TensorAccessor(ma,get_arg_val<uint32_t>(RR_VALUES),2*D);
    constexpr uint32_t N=get_compile_time_arg_val(RC_CONTEXT);
    const uint32_t slot=get_arg_val<uint32_t>(RR_SLOT),head=get_arg_val<uint32_t>(RR_HEAD);
    constexpr uint32_t query=SKV4_CB_ATTENTION_QUERY_ROW, supplied=SKV4_CB_SCORE_TILES;
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_AOV_Q_B",0);
#endif
    Noc noc;
    cb_reserve_back(query,32);
    experimental::CB qrows(query);
    noc.async_write_zeros(qrows,32*2*D,{.offset_bytes=0});
    noc.write_zeros_l1_barrier();
#if SKV4_CODEGEN_PACKETS_READY
    const uint32_t query_slot=get_arg_val<uint32_t>(RR_QUERY_SLOT);
    [[maybe_unused]] const uint32_t packet_slot=get_arg_val<uint32_t>(RR_PACKET_SLOT);
#else
    const uint32_t query_slot=slot,packet_slot=slot;
#endif
    noc_async_read(q.get_noc_addr(query_slot*4+head),get_write_ptr(query)+head*2*D,2*D);
    noc_async_read_barrier();
    cb_push_back(query,32);
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_AOV_Q_E",0);
#endif
    cb_reserve_back(SCRATCH,1);
    uint32_t scratch=get_write_ptr(SCRATCH);
#if SKV4_DEFAULT_WINDOW
    for(uint32_t chunk=0;chunk<3;++chunk)
        dense_chunk<KEYS>(dense,slot*384+chunk*128);
#else
#if SKV4_GROWING_WINDOW
    constexpr auto ea=TensorAccessorArgs<ma.next_compile_time_args_offset()>();
    const auto end=TensorAccessor(ea,get_arg_val<uint32_t>(RR_VISIBLE_END),64);
    noc_async_read(end.get_noc_addr(0),scratch,4);
    noc_async_read_barrier();
    const uint32_t count=SKV4_SINK+*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)-SKV4_LOCAL_BEGIN;
#else
    constexpr uint32_t count=SKV4_DENSE_COUNT;
#endif
    // Publish the same length to compute and BRISC before either starts streaming.
    constexpr uint32_t ctrl=SKV4_CB_LIVE_CONTROL, length=SKV4_CB_DECODE_SCRATCH;
    cb_reserve_back(ctrl,1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(ctrl))=count;
    cb_push_back(ctrl,1);
    cb_reserve_back(length,1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(length))=count;
    cb_push_back(length,1);
    const uint32_t tail=count%128;
    if(tail && tail<=96) {
        constexpr uint32_t neg=SKV4_CB_ATTENTION_NEG_INF;
        cb_reserve_back(neg,1);
        auto invalid=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(neg));
        for(uint32_t i=0;i<16;++i) invalid[i]=invalid[256+i]=NEG_INF;
        cb_push_back(neg,1);
    }
    if(tail%32) {
        constexpr uint32_t mask=SKV4_CB_ATTENTION_MASK;
        cb_reserve_back(mask,1);
        auto partial=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(mask));
        for(uint32_t i=0;i<32;++i) partial[(i/16)*256+i%16]=i<tail%32 ? 0 : NEG_INF;
        cb_push_back(mask,1);
    }
    dense_chunks<KEYS,true>(dense,slot,N,count);
#endif
    // Prepare both tails before waiting on the Stage II mailbox.
    cb_reserve_back(supplied,4);
    experimental::CB zero(supplied);
    noc.async_write_zeros(zero,8192,{.offset_bytes=0});
    cb_reserve_back(RETRIEVED,128);
    const uint32_t dst=get_write_ptr(RETRIEVED);
    experimental::CB padding(RETRIEVED);
    noc.async_write_zeros(padding,28*D,{.offset_bytes=100*D});
    noc.write_zeros_l1_barrier();
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_AOV_READY_B",0);
#endif
#if !SKV4_CODEGEN_PACKETS_READY
    auto ready=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SKV4_SEM_ATTENTION_IDS_READY));
    noc_semaphore_wait(ready,1);
    noc_semaphore_set(ready,0);
#endif
#if SKV4_PROFILE
    DeviceTimestampedData("SKV_AOV_READY_E",0);
#endif
#if SKV4_CODEGEN_INLINE_ATTN
    // Each rank root has exactly one consumer. The FIFO owns this packet
    // through the last gather on both RISCs, even for a short frontier.
    cb_wait_front(SKV4_LOCAL_PACKET,1);
    scratch=get_read_ptr(SKV4_LOCAL_PACKET);
#else
    noc_async_read(ids.get_noc_addr(packet_slot*4+head),scratch,768);
    noc_async_read_barrier();
#endif
    cb_reserve_back(READY,1);
    auto req=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(READY));
    req[MSG_IDS_L1]=scratch;
    req[MSG_ROWS_L1]=dst;
    cb_push_back(READY,1);
    // Eight contiguous 16-score faces go into this GQA head's logical row.
    const uint32_t row=get_write_ptr(supplied)+head*32;
    for(uint32_t face=0;face<8;++face)
        noc_async_read(get_noc_addr(scratch+512+face*32),row+(face/2)*2048+(face%2)*512,32);
    noc_async_read_barrier();
    cb_push_back(supplied,4);
    gather_values<0>(values,slot,N,scratch,dst);
    noc_async_read_barrier();
    cb_wait_front(ACK,1);
    cb_pop_front(ACK,1);
#if SKV4_CODEGEN_INLINE_ATTN
    cb_pop_front(SKV4_LOCAL_PACKET,1);
#endif
    cb_push_back(RETRIEVED,128);
}
"""

WRITER = r"""
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#if SKV4_CODEGEN_INLINE_ATTN
static void consume_attention() {
#else
void kernel_main() {
#endif
    constexpr auto va=TensorAccessorArgs<WC_ACCESSORS>();
    constexpr auto oa=TensorAccessorArgs<va.next_compile_time_args_offset()>();
    const auto values=TensorAccessor(va,get_arg_val<uint32_t>(WR_VALUES),2*D);
    const auto out=TensorAccessor(oa,get_arg_val<uint32_t>(WR_OUTPUT),2*D);
    const uint32_t slot=get_arg_val<uint32_t>(WR_SLOT),head=get_arg_val<uint32_t>(WR_HEAD);
    constexpr uint32_t N=get_compile_time_arg_val(WC_CONTEXT);
    constexpr uint32_t v=SKV4_CB_SPARSE_KV_RECORDS;
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        SKV4_CB_ATTENTION_SCALE, ckernel::PoolType::MAX, ckernel::ReduceDim::REDUCE_ROW, 1>();
    generate_bcast_col_scalar(CircularBuffer(SKV4_CB_ATTENTION_COLUMN_IDENTITY),0x3f803f80u);
#if SKV4_DEFAULT_WINDOW
    dense_chunk<v>(values,slot*N);
    dense_chunk<v>(values,slot*N+N-256);
    dense_chunk<v>(values,slot*N+N-128);
#else
    constexpr uint32_t length=SKV4_CB_DECODE_SCRATCH;
    cb_wait_front(length,1);
    const uint32_t count=*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(length));
    cb_pop_front(length,1);
    dense_chunks<v,false>(values,slot,N,count);
#endif
#if SKV4_CODEGEN_PACKETS_READY
    const uint32_t base=get_arg_val<uint32_t>(WR_BLOCK)*32*4;
#else
    constexpr uint32_t base=0;
#endif
    // Only [block, head, head] is a query result. Clear all padding before
    // the ID handoff so the native tensor has no uninitialized rows.
    static_assert(2 * D <= MEM_ZEROS_SIZE);
#if SKV4_CODEGEN_INLINE_ATTN && SKV4_CODEGEN_LIVE_MASK != 15
    // Only live heads have consumers. Share the unused columns evenly
    // between those writers and clear every off-diagonal element.
    constexpr uint32_t active=__builtin_popcount(SKV4_CODEGEN_LIVE_MASK);
    for(uint32_t col=head;col<4;col+=active)
        for(uint32_t row=0;row<32;++row)
            if(col!=head || row!=head)
                noc_async_write(MEM_ZEROS_BASE,out.get_noc_addr(base+row*4+col),2*D);
#else
    for (uint32_t row = 0; row < 32; ++row)
        if (row != head)
            noc_async_write(MEM_ZEROS_BASE, out.get_noc_addr(base + row * 4 + head), 2 * D);
#endif
    noc_async_write_barrier();
    cb_wait_front(READY,1);
    auto req=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(READY));
    gather_values<50>(values,slot,N,req[MSG_IDS_L1],req[MSG_ROWS_L1]);
    noc_async_read_barrier();
    cb_pop_front(READY,1);
    cb_reserve_back(ACK,1);
    cb_push_back(ACK,1);
    // Consume the final BF16 tiles in face order. Each top face has
    // one useful 16-element row for this worker's query head.
    constexpr uint32_t output=SKV4_CB_ATTENTION_OUT_INTERMEDIATE;
    cb_wait_front(output,SKV4_TILES);
    const uint32_t source = get_read_ptr(output) + head * 32;
    const uint64_t row = out.get_noc_addr(base + head * 4 + head);
#if SKV4_CODEGEN_LIVE_MASK != 15
    if (!(SKV4_CODEGEN_LIVE_MASK & (1u << head)))
        noc_async_write(MEM_ZEROS_BASE, row, 2 * D);
    else
#endif
    for (uint32_t t = 0; t < SKV4_TILES; ++t) {
        noc_async_write(source + t * 2048, row + t * 64, 32);
        noc_async_write(source + t * 2048 + 512, row + t * 64 + 32, 32);
    }
    noc_async_write_barrier();
    cb_pop_front(output,SKV4_TILES);
}
"""


SHORT_DENSE_LIMIT = 2048


def wide_accumulation(zones):
    return zones.dense_count + zones.padding > SHORT_DENSE_LIMIT


def default_window(zones, growing):
    return not growing and (zones.sink, zones.local, zones.padding) == (128, 256, 0)


def sources(
    dim,
    zones,
    *,
    growing=False,
    profile=False,
    live_mask=15,
    packets_ready=False,
    local_packet=None,
    ct_base=0,
    rt_base=0,
):
    rc, rr = (RC_GROW, RR_GROW) if growing else (RC, RR)
    from seoulkv4._spec import dense_pages

    wr = WR
    if packets_ready:
        rr = rr.then(RESIDENT_SLOT)
        wr = wr.then(OUTPUT_BLOCK)
    slots = InlineCB if local_packet is not None else CB
    defs = (
        kernel_layout(dim)
        + f"#define SKV4_CODEGEN_INLINE_ATTN {int(local_packet is not None)}\n"
        + (
            f"#define SKV4_LOCAL_PACKET {int(local_packet)}\n"
            if local_packet is not None
            else ""
        )
        + f"#define SKV4_CODEGEN_PACKETS_READY {int(packets_ready)}\n"
        + f"#define SKV4_CODEGEN_LIVE_MASK {live_mask}\n"
        + f"#define SKV4_WIDE_ACCUMULATION {int(wide_accumulation(zones))}\n"
        + f"#define SKV4_SHORT_DENSE_LIMIT {SHORT_DENSE_LIMIT}\n"
        + f"#define SKV4_DEFAULT_WINDOW {int(default_window(zones, growing))}\n"
        + f"#define SKV4_GROWING_WINDOW {int(growing)}\n"
        + f"#define SKV4_DENSE_COUNT {zones.dense_count}\n"
        + f"#define SKV4_SINK {zones.sink}\n"
        + f"#define SKV4_LOCAL_BEGIN {zones.local_begin}\n"
        + f"#define SKV4_KEY_STRIDE {2 * dense_pages(zones.dense_count + zones.padding)}\n"
    )
    dm = (
        attention._header(profile, cb=slots)
        + defs
        + MESSAGE.cpp_defines("MSG")
        + COMMON
    )
    return (
        dm
        + rc.cpp_defines("RC", base=ct_base)
        + rr.cpp_defines("RR", base=rt_base)
        + READER,
        cpp_defines(slots) + defs + INCLUDES + COMPUTE,
        dm
        + WC.cpp_defines("WC", base=ct_base)
        + wr.cpp_defines("WR", base=rt_base)
        + WRITER,
    )


def descriptors(
    tt,
    program,
    points,
    targets,
    old_roots,
    dense_k,
    zones,
    visible_end,
    profile,
    *,
    live_mask=15,
):
    """Use only the split builder's output handles and common SDPA formats."""
    from seoulkv4._spec import dense_pages

    desc = program["descriptor"]
    reader, compute, writer = desc.kernels
    bindings = program["attention_bindings"]
    context = zones.context
    dim = bindings["kv"].shape[-1] // 2
    growing = visible_end is not None
    pairs = dense_pages(zones.dense_count + zones.padding)
    heads = len(program["outputs"])
    if tuple(dense_k.shape) != (heads, 1, pairs, 2 * dim) or tuple(
        bindings["kv"].shape
    ) != (heads, 1, context // 2, 2 * dim):
        raise ValueError("inconsistent paired FP8 records for attention zones")
    rt_r, rt_c, rt_w = tt.RuntimeArgs(), tt.RuntimeArgs(), tt.RuntimeArgs()
    rc, rr = (RC_GROW, RR_GROW) if growing else (RC, RR)
    reads = dict(
        query=bindings["query"],
        ids=bindings["handoff"],
        dense=dense_k,
        values=bindings["kv"],
    )
    if growing:
        reads["visible_end"] = visible_end

    def addresses(tensors):
        return {name: t.buffer_address() for name, t in tensors.items()}

    for i, ((x, y), (ox, oy)) in enumerate(zip(points, old_roots, strict=True)):
        slot, head = divmod(i, 4)
        writes = dict(
            values=bindings["kv"],
            output=program["outputs"][slot],
        )
        rt_r[x][y] = rr.pack(**addresses(reads), slot=slot, head=head)
        rt_c[x][y] = list(compute.runtime_args[ox][oy])
        rt_w[x][y] = WR.pack(**addresses(writes), slot=slot, head=head)
    ct = (
        rc.pack(
            tt, tensors=reads, context=context, handoff_bytes=bindings["handoff_bytes"]
        ),
        list(compute.compile_time_args),
        WC.pack(tt, tensors=writes, context=context),
    )
    kernels = []
    for src, args, words, donor in zip(
        sources(dim, zones, growing=growing, profile=profile, live_mask=live_mask),
        (rt_r, rt_c, rt_w),
        ct,
        (reader, compute, writer),
        strict=True,
    ):
        config = donor.config
        if donor is compute and wide_accumulation(zones):
            config = direct_fp32_config(tt, tt.MathFidelity.HiFi2, CB.EXCHANGE_TILES)
        kernels.append(
            tt.KernelDescriptor(
                kernel_source=src,
                source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=targets,
                compile_time_args=words,
                runtime_args=args,
                config=config,
            )
        )

    return kernels, circular_buffers(tt, targets, dim, zones, growing)


def circular_buffers(tt, targets, dim, zones, growing, *, scratch=0):
    """The same ordered CB resources for both packet arrival protocols."""
    tiles = dim // 32

    def cb(idx, dtype, page, count):
        slot = InlineCB[idx.name] if scratch else idx
        descriptors = [
            tt.CBFormatDescriptor(
                buffer_index=int(slot), data_format=dtype, page_size=page
            )
        ]
        size = page * count
        if scratch and idx in (CB.PACKED_CANDIDATES, CB.SPARSE_KV_RECORDS):
            # The paired RISC has finished using its own rank workspace
            # before feeding dense 128-row chunks. The ring may wrap only
            # at a chunk boundary, including for extended local windows.
            chunk = 128 * page
            size = max(size, ((scratch + chunk - 1) // chunk) * chunk)
            descriptors.append(
                tt.CBFormatDescriptor(
                    buffer_index=int(idx == CB.SPARSE_KV_RECORDS),
                    data_format=tt.uint8,
                    page_size=size,
                )
            )
        return tt.CBDescriptor(
            total_size=size,
            core_ranges=targets,
            format_descriptors=descriptors,
        )

    formats = (
        (CB.ATTENTION_SCALE, 1),
        (CB.ATTENTION_QK, 4),
        (CB.ATTENTION_MAX_A, 1),
        (CB.ATTENTION_MAX_B, 1),
        (CB.ATTENTION_SUM_A, 1),
        (CB.ATTENTION_SUM_B, 1),
        (CB.ATTENTION_OUT_A, tiles),
        (CB.ATTENTION_OUT_B, tiles),
        (CB.ATTENTION_CORRECTION, 1),
        (CB.ATTENTION_OUT_INTERMEDIATE, tiles),
        (CB.ATTENTION_COLUMN_IDENTITY, 1),
        (CB.ATTENTION_RECIPROCAL, 1),
    )
    cbs = [cb(idx, tt.bfloat16, 2048, count) for idx, count in formats]
    tile = tt.tile_size(tt.bfloat8_b)
    cbs.extend(
        [
            cb(CB.ATTENTION_QUERY_ROW, tt.bfloat16, 2 * dim, 32),
            cb(CB.DECODED_KEYS, tt.bfloat8_b, tile, 4 * tiles),
            cb(CB.LOCAL_FRONTIERS, tt.bfloat8_b, tile, 4 * tiles),
            cb(CB.SPARSE_KV_RECORDS, tt.fp8_e4m3, dim, 384),
            cb(CB.SPARSE_KV_TILES, tt.bfloat16, 2048, tiles),
            cb(CB.SCORE_TILES, tt.bfloat16, 2048, 4),
            cb(CB.QUERY_COEFFICIENTS, tt.uint32, 16, 1),
            cb(CB.TOPK_MERGE_SCRATCH, tt.uint32, 16, 1),
            cb(CB.PACKED_CANDIDATES, tt.fp8_e4m3, dim, 384),
            cb(CB.PACKED_MIDDLE, tt.fp8_e4m3, dim, 128),
            cb(CB.SHARED_SCRATCH, tt.uint32, 768, 1),
        ]
    )
    if wide_accumulation(zones):
        cbs.append(cb(CB.EXCHANGE_TILES, tt.float32, 4096, 2 * (tiles + 1)))
    if not default_window(zones, growing):
        cbs.extend(
            [
                cb(CB.LIVE_CONTROL, tt.bfloat16, 16, 1),
                cb(CB.DECODE_SCRATCH, tt.uint32, 16, 1),
                cb(CB.ATTENTION_MASK, tt.bfloat16, 2048, 1),
                cb(CB.ATTENTION_NEG_INF, tt.bfloat16, 2048, 1),
            ]
        )
    return cbs
