"""Stream a KV list through the same SFPU and matrix operands as the resident join."""

from seoulkv4._spec import kernel_layout
from seoulkv4._kernels.common.cb_layout import cpp_defines
from seoulkv4._kernels.codegen.plane_tiles import COMPACT_PLANE, LEVEL_CONSTANTS
from seoulkv4._kernels.codegen.stage15 import DENSE_PREFIX_UNPACK, PREFIX_EXPAND
from seoulkv4._kernels.codegen.refinement_fusion import COMPUTE_HEADERS, HEAD_ROW_PACK
from seoulkv4._kernels.codegen.refinement_planes import LOW_NIBBLE, RESIDUAL_ROWS
from seoulkv4._kernels.stage16.seoulkv4_stage16_matrix import native_helpers


def sources(*, dim, bits, cb, q_rows, twin=False):
    defs = kernel_layout(dim) + cpp_defines(cb) + f"#define SKV4_CODEGEN_BITS {bits}\n"
    defs += f"#define SKV4_CODEGEN_Q_ROWS {q_rows}\n"
    defs += f"#define SKV4_CODEGEN_TWIN {int(twin)}\n"
    return (
        defs + RESIDUAL_ROWS,
        TRANSFER,
        defs
        + COMPUTE_HEADERS
        + "#define SKV4_CODEGEN_CONSTANT_LEVELS 1\n"
        + LEVEL_CONSTANTS
        + COMPACT_PLANE
        + DENSE_PREFIX_UNPACK
        + PREFIX_EXPAND
        + native_helpers()
        + LOW_NIBBLE
        + HEAD_ROW_PACK
        + COMPUTE,
    )


TRANSFER = r"""
    constexpr uint32_t PAGES=get_compile_time_arg_val(BUILD_CT_PAGES);
    constexpr uint32_t WORKERS=get_compile_time_arg_val(BUILD_CT_WORKERS);
    constexpr uint32_t HEADS=SKV4_CODEGEN_Q_ROWS;
    static_assert(HEADS%4==0 && HEADS<=32);
    [[maybe_unused]] constexpr uint32_t FACE_ROWS=HEADS<16 ? HEADS : 16;
    const uint32_t kv=get_arg_val<uint32_t>(BUILD_RT_KV);
    [[maybe_unused]] const uint32_t tile=get_arg_val<uint32_t>(BUILD_RT_TILE);
    const uint32_t lane=get_arg_val<uint32_t>(BUILD_RT_LANE);
    const uint32_t base=get_write_ptr(SKV4_CB_JOB+BUILD_SCRATCH);
    using Words = volatile tt_l1_ptr uint32_t*;
    noc_async_read(counts.get_noc_addr(kv),base,64);
#if BUILD_SCRATCH == 0
    cb_reserve_back(SKV4_CB_QUERY,SKV4_TILES);
    const uint32_t q_start=get_arg_val<uint32_t>(BUILD_RT_Q_START);
    // Every producer has the same interleaving and 2 KiB tile pitch.
    // Combine the live rows within each face before issuing the matmul.
    // One producer page supplies up to sixteen consecutive rows.
    const auto operand=TensorAccessor(query_args,get_arg_val<uint32_t>(BUILD_RT_OPERAND),2048);
    [[maybe_unused]] const auto second=TensorAccessor(query_args,get_arg_val<uint32_t>(BUILD_RT_SECOND),2048);
    for(uint32_t t=0;t<SKV4_TILES;++t) {
        const uint32_t dst=get_write_ptr(SKV4_CB_QUERY)+t*HEADS*64;
        const uint64_t src=operand.get_noc_addr(q_start+t);
        if constexpr(HEADS<16) {
            noc_async_read(src,dst,HEADS*32);
            noc_async_read(src+512,dst+HEADS*32,HEADS*32);
        } else {
            noc_async_read(src,dst,1024);
            if constexpr(HEADS>16) noc_async_read(second.get_noc_addr(q_start+t),dst+1024,1024);
        }
    }
#endif
    noc_async_read_barrier();
    const uint32_t n=*reinterpret_cast<Words>(base);
#if defined(SKV4_SCORE_COLUMNS)
    fused_live=n;
#endif
    const uint32_t chunks=(n+31)/32;
    const uint32_t start=chunks*lane/WORKERS, end=chunks*(lane+1)/WORKERS;
#if BUILD_SCRATCH == 0
    cb_push_back(SKV4_CB_QUERY,SKV4_TILES);
    cb_reserve_back(SKV4_CB_LIVE_CONTROL,1);
    uint32_t ctl=end-start;
#if defined(SKV4_SCORE_COLUMNS)
    ctl|=get_arg_val<uint32_t>(BUILD_RT_HELPER)<<16;
#endif
    *reinterpret_cast<Words>(get_write_ptr(SKV4_CB_LIVE_CONTROL))=ctl;
    cb_push_back(SKV4_CB_LIVE_CONTROL,1);
    [[maybe_unused]] constexpr uint32_t ROW=SKV4_PLANE;
#if SKV4_CODEGEN_BITS < 8
    const auto prefix=TensorAccessor(upper_args,get_arg_val<uint32_t>(BUILD_RT_PREFIX),SKV4_DIM);
    const uint32_t offset=get_arg_val<uint32_t>(BUILD_RT_OFFSET);
    ResidualRows<ROW,SKV4_CODEGEN_BITS==4> high;
#endif
#if SKV4_CODEGEN_BITS == 8
    constexpr uint32_t CACHE=get_compile_time_arg_val(BUILD_CT_CACHE);
#if SKV4_CODEGEN_Q_ROWS < 16
    constexpr uint32_t FACE=HEADS*64;
#endif
#endif
    for(uint32_t chunk=start;chunk<end;++chunk) {
        const uint32_t rows=n-chunk*32<32 ? n-chunk*32 : 32;
        cb_reserve_back(SKV4_CB_JOB,1);
        const uint32_t page=kv*PAGES+chunk;
        noc_async_read(ids.get_noc_addr(page),base+64,128);
#if SKV4_CODEGEN_BITS == 8
        noc_async_read(positions.get_noc_addr(page),base+192,128);
        auto pos=reinterpret_cast<Words>(base+192);
#endif
        noc_async_read_barrier();
        [[maybe_unused]] auto tokens=reinterpret_cast<Words>(base+64);
#if SKV4_CODEGEN_BITS == 2
        constexpr uint32_t input=SKV4_CB_PACKED_PREFIX, units=1;
#elif SKV4_CODEGEN_BITS == 4
        constexpr uint32_t input=SKV4_CODEGEN_TWIN ? SKV4_CB_PACKED_PREFIX : SKV4_CB_PACKED_CANDIDATES, units=1;
#else
        constexpr uint32_t input=SKV4_CB_PACKED_CANDIDATES, units=2;
#endif
        cb_reserve_back(input,units);
        const uint32_t dst=get_write_ptr(input);
#if SKV4_CODEGEN_BITS < 8
        constexpr uint32_t top_offset=SKV4_CODEGEN_BITS==4 ? ROW*16 : 0;
#endif
        // Share the IDs and reserved destination until the two reads
        // are complete. Use a separate half of row scratch on each RISC.
        reinterpret_cast<Words>(base)[4]=dst;
        cb_push_back(SKV4_CB_JOB,1);
        const uint32_t mine=SKV4_CODEGEN_BITS==2 && rows>16 ? 16 : rows;
        for(uint32_t i=0;i<mine;++i) {
#if SKV4_CODEGEN_BITS < 8
            const uint32_t id=tokens[i]-offset;
            high.issue(prefix.get_noc_addr(id/4)+(id%4)*ROW,i,dst+top_offset);
#else
            const uint32_t p=pos[i];
            // Global U15 position, independent of the worker that found it.
#if SKV4_CODEGEN_Q_ROWS >= 16
            // Each full face stores all 16 FP32 values for a candidate
            // together. Gather directly into the two halves of Dst input.
            #pragma GCC unroll 2
            for(uint32_t f=0;f<HEADS/16;++f) {
                const uint64_t part=cache.get_noc_addr((tile*4/16+f)*CACHE+p/32);
                noc_async_read(part+(p%32)*64,dst+f*2048+i*64,64);
            }
#else
            const uint64_t row=cache.get_noc_addr((tile*4/HEADS)*CACHE+p/32);
            noc_async_read(row+((p/16)&1u)*FACE,base+320+i*FACE,FACE);
#endif
#endif
        }
        noc_async_read_barrier();
#if SKV4_CODEGEN_BITS < 8
        high.finish(dst+top_offset,mine);
#elif SKV4_CODEGEN_Q_ROWS < 16
        auto partial=reinterpret_cast<Words>(dst);
        for(uint32_t i=0;i<rows;++i) {
            const auto src=reinterpret_cast<Words>(base+320+i*FACE)+(pos[i]&15u);
            const uint32_t col=(i/16)*256+(i%16);
            #pragma GCC unroll 16
            for(uint32_t h=0;h<HEADS;++h) partial[col+16*h]=src[16*h];
        }
#endif
        cb_wait_front(SKV4_CB_ACK,1);
        cb_pop_front(SKV4_CB_ACK,1);
        cb_push_back(input,units);
    }
#else
    constexpr uint32_t ROW=SKV4_PLANE;
#if SKV4_CODEGEN_BITS == 2
    const auto prefix=TensorAccessor(upper_args,get_arg_val<uint32_t>(BUILD_RT_PREFIX),SKV4_DIM);
    const uint32_t offset=get_arg_val<uint32_t>(BUILD_RT_OFFSET);
    ResidualRows<ROW,false,4096> plane;
#else
    const uint32_t key_base=kv*get_compile_time_arg_val(BUILD_CT_CONTEXT);
    ResidualRows<SKV4_CODEGEN_BITS==8 ? 2*ROW : ROW,SKV4_CODEGEN_BITS==4,4096> plane;
#endif
    // Only FP32 cache pages leave a fused scoring core before rank selection.
#if defined(SKV4_SCORE_COLUMNS) && SKV4_CODEGEN_BITS != 4
    constexpr uint32_t ahead=0;
#else
    constexpr uint32_t ahead=1;
#endif
    for(uint32_t step=0;step<end-start+ahead;++step) {
        if(step<end-start) {
            cb_wait_front(SKV4_CB_JOB,1);
            const uint32_t job=get_read_ptr(SKV4_CB_JOB);
            auto tokens=reinterpret_cast<Words>(job+64);
            const uint32_t dst=reinterpret_cast<Words>(job)[4];
            const uint32_t left=n-(start+step)*32, rows=left<32 ? left : 32;
#if SKV4_CODEGEN_BITS == 2
            // Read the second half of the prefix tile on the opposite NoC.
            const uint32_t count=rows>16 ? rows-16 : 0, dest=dst+16*ROW;
            for(uint32_t i=0;i<count;++i) {
                const uint32_t id=tokens[i+16]-offset;
                plane.issue(prefix.get_noc_addr(id/4)+(id%4)*ROW,i,dest);
            }
#elif SKV4_CODEGEN_BITS == 4
            const uint32_t count=rows, dest=dst;
            for(uint32_t i=0;i<count;++i) {
                const uint32_t key=key_base+tokens[i];
                plane.issue(mid.get_noc_addr(key/4)+(key%4)*ROW,i,dest);
            }
#else
            constexpr uint32_t PAGE=HEADS*128>SKV4_DIM*16 ? HEADS*128 : SKV4_DIM*16;
            const uint32_t count=rows, dest=dst+PAGE;
            for(uint32_t i=0;i<count;++i) {
                const uint32_t key=key_base+tokens[i];
                plane.issue(bottom.get_noc_addr(key/SKV4_ROWS4)+(key%SKV4_ROWS4)*2*ROW,i,dest);
            }
#endif
            noc_async_read_barrier();
            plane.finish(dest,count);
            cb_pop_front(SKV4_CB_JOB,1);
            cb_reserve_back(SKV4_CB_ACK,1);
            cb_push_back(SKV4_CB_ACK,1);
        }
#if !defined(SKV4_SCORE_COLUMNS) || SKV4_CODEGEN_BITS == 4
        if(step<ahead) continue;
        const uint32_t chunk=start+step-ahead;
#if !defined(SKV4_SCORE_COLUMNS)
        cb_wait_front(SKV4_CB_HEAD_SCORE_ROWS,1);
        const uint32_t src=get_read_ptr(SKV4_CB_HEAD_SCORE_ROWS);
        constexpr uint32_t PER_RUN=get_compile_time_arg_val(BUILD_CT_SCORE_CHUNKS);
        constexpr uint32_t STRIDE=get_compile_time_arg_val(BUILD_CT_SCORE_STRIDE);
        // The standalone score export has one run per logical Q. The
        // FP32 cache below retains the physical row stride for Stage II.
        constexpr uint32_t ACTIVE=get_compile_time_arg_val(BUILD_CT_ACTIVE);
        static_assert(ACTIVE>0 && ACTIVE<=HEADS);
        const uint32_t first_page=tile*4/HEADS*ACTIVE*STRIDE+chunk/PER_RUN;
        const uint32_t offset_in_run=chunk%PER_RUN*64;
        for(uint32_t h=0;h<ACTIVE;++h)
            noc_async_write(src+h*64,scores.get_noc_addr(first_page+h*STRIDE)+offset_in_run,64);
#endif
#if SKV4_CODEGEN_BITS == 4
        cb_wait_front(SKV4_CB_PARTIAL_CACHE,1);
        // Stage II reads one 64-byte row per full face group and token.
        for(uint32_t f=0;f<HEADS/FACE_ROWS;++f)
            noc_async_write(get_read_ptr(SKV4_CB_PARTIAL_CACHE)+f*FACE_ROWS*128,
                cache.get_noc_addr((tile*4/FACE_ROWS+f)*PAGES+chunk),FACE_ROWS*128);
#endif
        noc_async_write_barrier();
#if !defined(SKV4_SCORE_COLUMNS)
        cb_pop_front(SKV4_CB_HEAD_SCORE_ROWS,1);
#endif
#if SKV4_CODEGEN_BITS == 4
        cb_pop_front(SKV4_CB_PARTIAL_CACHE,1);
#endif
#endif
    }
#endif
"""


COMPUTE_HEADERS_LOCAL = r"""
#include "api/compute/transpose_dest.h"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void copy_cache_faces() {
    #pragma GCC unroll 8
    for(uint32_t i=0;i<SKV4_CODEGEN_Q_ROWS;++i) {
        const sfpi::vUInt value=sfpi::dst_reg[i].mode<sfpi::DataLayout::U32>();
        sfpi::dst_reg[32+i].mode<sfpi::DataLayout::U32>()=value;
    }
}
}
#endif
"""

SCORE_TILES = r"""
#if defined(SKV4_SCORE_COLUMNS)
inline uint32_t score_tiles() {
#else
void kernel_main() {
#endif
    constexpr uint32_t keys=SKV4_CB_DECODED_KEYS, q=SKV4_CB_QUERY;
    [[maybe_unused]] constexpr uint32_t output=SKV4_CB_HEAD_SCORE_ROWS, partial=SKV4_CB_PARTIAL_CACHE;
    constexpr uint32_t input=SKV4_CODEGEN_BITS==2 || (SKV4_CODEGEN_TWIN && SKV4_CODEGEN_BITS==4)
        ? SKV4_CB_PACKED_PREFIX : SKV4_CB_PACKED_CANDIDATES;
    constexpr uint32_t units=SKV4_CODEGEN_BITS==8 ? 2 : 1;
#if SKV4_CODEGEN_TWIN && SKV4_CODEGEN_BITS == 8
    // The preceding K512 sort leaves the packer on a UInt32 untilize run.
    // Keep the original hardware synchronization and reload both operands.
    reconfig_full_operand(input,q);
    pack_reconfig_data_format(keys);
    pack_init(keys);
#else
    compute_kernel_hw_startup(input,q,keys);
#endif
    MATH((llk_math_reconfig_remap(true)));
    cb_wait_front(SKV4_CB_LIVE_CONTROL,1);
    const uint32_t control=ckernel::read_tile_value(SKV4_CB_LIVE_CONTROL,0,0);
    const uint32_t chunks=control&0xffffu;
    cb_pop_front(SKV4_CB_LIVE_CONTROL,1);
    cb_wait_front(q,SKV4_TILES);
    MATH(SFPU_UNARY_INIT(unused));
    MATH(ckernel::sfpu::init_shared_levels<SKV4_CODEGEN_BITS>());
#if defined(SKV4_SCORE_COLUMNS)
    // One publication covers the full private CB, including empty columns.
    cb_reserve_back(output,SKV4_SCORE_COLUMNS);
#endif
    for(uint32_t c=0;c<chunks;++c) {
        cb_wait_front(input,units);
        copy_tile_to_dst_init_short_with_dt(keys,input);
        pack_reconfig_data_format(keys);
#if SKV4_CODEGEN_BITS == 2
        expand_prefix();
#elif SKV4_CODEGEN_BITS == 4
        expand_high<input,keys>(0);
#else
        expand_low();
#endif
        cb_wait_front(keys,SKV4_TILES);
#if SKV4_CODEGEN_BITS == 8
        tile_regs_acquire();
        copy_tile_to_dst_init_short_with_dt(keys,input);
        copy_tile(input,0,0);
#if SKV4_CODEGEN_Q_ROWS >= 16
        transpose_dest_init<true,false>();
        transpose_dest<true,false>(0);
#endif
        reconfig_full_operand<SrcOrder::Reverse>(q,keys);
        matmul_init(q,keys,1);
#else
        reconfig_data_format<SrcOrder::Reverse>(q,keys);
        matmul_init(q,keys,1);
        tile_regs_acquire();
        if(!c) {
            MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,
                s16_clear_score,0,VectorMode::None));
            reconfig_data_format<SrcOrder::Reverse>(q,keys);
        }
#endif
        for(uint32_t k=0;k<SKV4_TILES;++k) matmul_tiles(q,keys,k,k,0);
#if SKV4_CODEGEN_BITS == 4
#if SKV4_CODEGEN_Q_ROWS >= 16
        // Keep the unmodified score tile for BF16 selection and transpose
        // just the contents of each 16x16 face for later 64-byte gathers.
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,
            copy_cache_faces,0,VectorMode::None));
        transpose_dest_init<true,false>();
        transpose_dest<true,false>(1);
#endif
#endif
        tile_regs_commit(); tile_regs_wait();
#if SKV4_CODEGEN_BITS == 4
        cb_reserve_back(partial,1);
        pack_reconfig_data_format(partial);
        pack_init(partial);
        pack_tile(SKV4_CODEGEN_Q_ROWS>=16 ? 1 : 0,partial);
        cb_push_back(partial,1);
#endif
#if defined(SKV4_SCORE_COLUMNS)
        init_head_row_pack(SKV4_SCORE_COLUMNS*32);
        pack_untilize_dest<1,1>(output,1,c,0);
#else
        cb_reserve_back(output,1);
        init_head_row_pack(32);
        pack_untilize_dest<1,1>(output,1,0,0);
#endif
        pack_untilize_uninit(output);
        pack_init(keys);
        tile_regs_release();
#if !defined(SKV4_SCORE_COLUMNS)
        cb_push_back(output,1);
#endif
        cb_pop_front(keys,SKV4_TILES);
        cb_pop_front(input,units);
    }
    cb_pop_front(q,SKV4_TILES);
#if defined(SKV4_SCORE_COLUMNS)
    cb_push_back(output,SKV4_SCORE_COLUMNS);
    return control>>16;
#endif
}
"""


COMPUTE = COMPUTE_HEADERS_LOCAL + SCORE_TILES
RESUME = (
    "#undef SKV4_CODEGEN_BITS\n#define SKV4_CODEGEN_BITS 8\n"
    "#define score_tiles resume_tiles\n" + SCORE_TILES + "#undef score_tiles\n"
)
