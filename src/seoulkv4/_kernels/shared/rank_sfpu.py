"""Stable SFPU selection with ordered BF16 scores and source positions."""

from dataclasses import dataclass

from seoulkv4._build.dm import dataflow_program
from seoulkv4._kernels.codegen.refinement_fusion import COMPUTE_HEADERS
from seoulkv4._kernels.codegen.shared_rank import PREFIX_MARK
from seoulkv4._kernels.shared.pools import program, score_pages

# The sort sees a positive, normal FP32 bit pattern. Each key has 16
# comparison bits and 14 bits for a complemented position within a slab.
# The final rank order breaks cross-slab score ties in favor of earlier slabs.
TEAM = r"""
#if SKV4_CODEGEN_ASSISTS
    constexpr uint32_t ASSISTS=SKV4_CODEGEN_ASSISTS, SHARING=SKV4_CODEGEN_SHARING;
#if defined(SKV4_SELECT_COMPUTE)
    const uint32_t helper=role;
#else
    const uint32_t helper=get_arg_val<uint32_t>(BUILD_RT_HELPER);
#endif
#else
    [[maybe_unused]] constexpr uint32_t ASSISTS=0, SHARING=1, helper=0;
#endif
    // Assign a suffix to each helper, processing an adjacent head on the
    // same KV when sharing. All five processors use the same partition.
    [[maybe_unused]] const uint32_t copies=helper ? SHARING : 1;
    [[maybe_unused]] auto help_count=[=](uint32_t count) {
#if defined(SKV4_SELECT_COMPUTE) && SKV4_CODEGEN_TWIN
        if(solo) return uint32_t(0);
#endif
        return ASSISTS ? count/(ASSISTS*SHARING+1) : 0u;
    };
"""


SELECT = (
    r"""
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Keep signed zeros distinct. Load the pair as opaque UInt32 all the
// way to Dst. Float expansion would canonicalize the sign before sorting.
// Arithmetic shift broadcasts the sign bit. The shift and XOR
// turn negative BF16 into -(magnitude+1), including negative zero.
inline sfpi::vUInt ordered(sfpi::vUInt high) {
    const sfpi::vInt sign=sfpi::as<sfpi::vInt>(high)>>31;
    const sfpi::vUInt mag=sfpi::shft(high,-16)&0x7fffu;
    return sfpi::shft(mag^sign,14);
}
inline void local_key(uint32_t dst,uint32_t top) {
    // One vector addresses even or odd pair indices from four face rows.
    // The next vector starts two scores later, then advances to the next 128.
    const sfpi::vUInt lane=sfpi::as<sfpi::vUInt>(sfpi::vConstTileId);
    sfpi::vUInt tail=sfpi::vUInt(top+0x40000000u)-sfpi::shft(lane,1);
    #pragma GCC unroll 4
    for(uint32_t i=0;i<SKV4_CODEGEN_RUN/64;++i) {
        const sfpi::vUInt pair=sfpi::dst_reg[128+i].mode<sfpi::DataLayout::U32>();
        sfpi::dst_reg[dst+2*i].mode<sfpi::DataLayout::U32>()=ordered(sfpi::shft(pair,16))+tail;
        sfpi::dst_reg[dst+2*i+1].mode<sfpi::DataLayout::U32>()=ordered(pair)+tail-1u;
        tail-=i%2 ? 126u : 2u;
    }
}
}
#endif

#if defined(SKV4_SELECT_COMPUTE)
inline void select_tiles([[maybe_unused]] uint32_t role
#if SKV4_CODEGEN_TWIN
    ,[[maybe_unused]] bool solo=false
#endif
) {
#else
void kernel_main() {
#endif
    constexpr uint32_t ctl=2, input=3, K=SKV4_CODEGEN_RUN;
#if SKV4_CODEGEN_TWIN
    const uint32_t out=solo ? SKV4_CB_FINAL_RUN : 4;
#else
    constexpr uint32_t out=4;
#endif
    constexpr uint32_t WIDTH=K==2048 ? 2 : 1, STEPS=16384/K;
"""
    + TEAM
    + r"""
#if !defined(SKV4_SELECT_COMPUTE)
    compute_kernel_hw_startup(input,out);
#endif
#if SKV4_CODEGEN_ASSISTS
    if(helper) {
        pack_reconfig_data_format(6);
        pack_init(6);
    } else
#endif
    pack_untilize_dest_init<WIDTH,WIDTH,false,32,false,false>(out);
    cb_wait_front(ctl,1);
    const uint32_t chunks=ckernel::read_tile_value(ctl,0,0);
    cb_pop_front(ctl,1);
    for(uint32_t start=0;start<chunks;start+=STEPS) {
        const uint32_t span=chunks-start<STEPS ? chunks-start : STEPS;
        const uint32_t part=help_count(span);
        const uint32_t count=helper ? part : span-ASSISTS*part;
        if(!count) continue;
        for(uint32_t turn=0;turn<copies;++turn) {
            tile_regs_acquire();
            for(uint32_t c=0;c<count;++c) {
                const uint32_t dst=c ? WIDTH : 0;
                cb_wait_front(input,1);
                topk_xl_copy_tile_init(input);
                topk_xl_copy_tile<1024>(input,4,0,1024);
                cb_pop_front(input,1);
                MATH(SFPU_UNARY_INIT(unused));
                [[maybe_unused]] const uint32_t pos=helper ? span-helper*part+c : c;
                MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,
                    local_key,0,VectorMode::None,dst*32,16383-pos*K));
                topk_xl_init<K,true>();
                topk_xl_local_sort<K>(dst,c!=0 || (helper && count==1));
                if(c) {
                    topk_xl_merge<K,true>(0);
                    topk_xl_rebuild<K,true>(0,helper && c+1==count);
                }
            }
#if SKV4_CODEGEN_ASSISTS
            if(helper) {
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(6,WIDTH);
                for(uint32_t i=0;i<WIDTH;++i) pack_tile(i,6);
                cb_push_back(6,WIDTH);
                tile_regs_release();
                continue;
            }
            if(part) for(uint32_t i=0;i<ASSISTS;++i) {
                cb_wait_front(5,WIDTH);
                topk_xl_copy_tile_init(5);
                for(uint32_t j=0;j<WIDTH;++j)
                    topk_xl_copy_tile<1024>(5,WIDTH+j,j,1024);
                cb_pop_front(5,WIDTH);
                topk_xl_init<K,true>();
                topk_xl_merge<K,true>(0);
                topk_xl_rebuild<K,true>(0,false);
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(out,1);
            pack_untilize_dest<WIDTH,WIDTH>(out,1,0,0);
            cb_push_back(out,1);
            tile_regs_release();
        }
    }
    if(!helper) pack_untilize_uninit(out);
}
"""
)

COMPUTE = COMPUTE_HEADERS + SELECT

TRANSFER = (
    r"""
    constexpr uint32_t K=SKV4_CODEGEN_RUN;
    const uint32_t kv=get_arg_val<uint32_t>(BUILD_RT_KV);
    const uint32_t h=get_arg_val<uint32_t>(BUILD_RT_HEAD);
    const uint32_t base=get_write_ptr(BUILD_SCRATCH);
    using Words=volatile tt_l1_ptr uint32_t*;
"""
    + TEAM
    + r"""
#if defined(SKV4_SCORE_COLUMNS)
    const uint32_t n=fused_live;
#else
    noc_async_read(counts.get_noc_addr(kv),base,64);
    noc_async_read_barrier();
    const uint32_t n=*reinterpret_cast<Words>(base);
#endif
    [[maybe_unused]] const uint32_t chunks=(n+K-1)/K;
    [[maybe_unused]] constexpr uint32_t STEPS=16384/K, WIDTH=K==2048 ? 2 : 1;
#if SKV4_CODEGEN_ASSISTS
#if BUILD_SCRATCH != 0
    if(helper) {
        const uint32_t x0=get_arg_val<uint32_t>(BUILD_RT_X0);
        const uint32_t y0=get_arg_val<uint32_t>(BUILD_RT_Y0);
        const uint32_t x1=get_arg_val<uint32_t>(BUILD_RT_X1);
        const uint32_t y1=get_arg_val<uint32_t>(BUILD_RT_Y1);
        for(uint32_t start=0;start<chunks;start+=STEPS) {
            const uint32_t span=chunks-start<STEPS ? chunks-start : STEPS;
            if(!help_count(span)) continue;
            const uint32_t slot=(start/STEPS*ASSISTS+helper-1);
            const uint32_t dest=get_write_ptr(5)+slot*WIDTH*4096;
            for(uint32_t turn=0;turn<copies;++turn) {
                const uint32_t x=turn ? x1 : x0, y=turn ? y1 : y0;
                cb_wait_front(6,WIDTH);
                noc_async_write(get_read_ptr(6),get_noc_addr(x,y,dest),WIDTH*4096);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(x,y,get_semaphore(helper-1)),1);
                cb_pop_front(6,WIDTH);
            }
        }
        return;
    }
#endif
#endif
#if SKV4_CODEGEN_MASK_ONLY
    constexpr uint32_t TAKE=get_compile_time_arg_val(BUILD_CT_PREFIX);
    const uint32_t bitmap=base+64+K*4;
    // Split a stable two-way merge at the co-rank of K/2. Earlier
    // slabs own equal scores. Both streams are at least K entries long.
    auto finish_half=[&](Words best,Words packed,uint32_t slabs) {
        constexpr uint32_t begin=BUILD_SCRATCH==0 ? K/2 : 0, end=begin+K/2;
        auto work=reinterpret_cast<Words>(bitmap);
        auto bits=work+16;
        auto physical=[](uint32_t r) {
            return (r>>7) | ((r&15)<<6) | (r&16) | ((r&64)>>1) | ((r&32)<<5);
        };
        const uint32_t start=(slabs-1)*K;
        auto recent=[&](uint32_t r) {return packed[start+physical(r)];};
        auto prior=[](uint32_t x,uint32_t y) {return (x>>16)+32768u>=(y>>14);};
        uint32_t low=0, high=begin;
        while(low<high) {
            const uint32_t mid=(low+high)/2;
            if(prior(best[mid],recent(begin-1-mid))) low=mid+1;
            else high=mid;
        }
        uint32_t a=low, b=begin-low;
        uint32_t left=best[a], right=recent(b);
        for(uint32_t i=begin;i<end;++i) {
            const bool older=prior(left,right);
            constexpr uint32_t LIMIT=(TAKE/1024)*32+(TAKE%1024)/64;
            if(TAKE%64==0 ? (i&47u)<LIMIT : physical(i)<TAKE) {
                const uint32_t idx=65535u-(left&65535u);
                const uint32_t word=older ? packed[idx] : right;
                const uint32_t block=older ? idx/K : slabs-1;
                const uint32_t pos=block*16384+16383u-(word&16383u);
                if(pos<n) bits[pos/32]|=1u<<(pos&31);
                else work[0]=32;
            }
            if(i+1==end) break;
            if(older) left=best[++a];
            else right=recent(++b);
        }
    };
    auto mark_half=[&](Words packed,uint32_t first,uint32_t last) {
        auto work=reinterpret_cast<Words>(bitmap);
        auto bits=work+16;
        #pragma GCC unroll 8
        for(uint32_t i=first;i<last;++i) {
            const uint32_t pos=16383u-(packed[i]&16383u);
            if(pos>=n) { work[0]=32; continue; }
            bits[pos/32]|=1u<<(pos&31);
        }
    };
#endif
#if BUILD_SCRATCH == 0
    constexpr uint32_t ctl=2, input=3;
    cb_reserve_back(ctl,1);
    *reinterpret_cast<Words>(get_write_ptr(ctl))=chunks;
    cb_push_back(ctl,1);
    for(uint32_t start=0;start<chunks;start+=STEPS) {
        const uint32_t span=chunks-start<STEPS ? chunks-start : STEPS;
        const uint32_t part=help_count(span);
        const uint32_t offset=helper ? span-helper*part : 0;
        const uint32_t count=helper ? part : span-ASSISTS*part;
        for(uint32_t turn=0;turn<copies;++turn)
        for(uint32_t c=0;c<count;++c) {
            const uint32_t chunk=start+offset+c;
            const uint32_t source=h+turn;
            cb_reserve_back(input,1);
            const uint32_t addr=get_write_ptr(input);
            const uint32_t live=n-chunk*K<K ? n-chunk*K : K;
#if defined(SKV4_SCORE_COLUMNS)
            // Pull the next run directly from the producers' untilized rows.
            gather_scores(source,chunk*K/32,(live+31)/32,addr);
#if SKV4_EXPORT_SCORES
            constexpr uint32_t score_stride=get_compile_time_arg_val(BUILD_CT_SCORE_STRIDE);
            noc_async_write(addr,scores.get_noc_addr(source*score_stride+chunk),((live+31)/32)*64);
            noc_async_write_barrier();
#endif
#else
            constexpr uint32_t score_stride=get_compile_time_arg_val(BUILD_CT_SCORE_STRIDE);
            noc_async_read(scores.get_noc_addr(source*score_stride+chunk),addr,((live+31)/32)*64);
            noc_async_read_barrier();
#endif
            if(live<K) {
                // 0xffff has the smallest ordered key. Its larger source
                // index places padding after any live key with the same bits.
                if(live&1) reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr)[live]=65535;
                auto data=reinterpret_cast<Words>(addr);
                for(uint32_t i=(live+1)/2;i<K/2;++i) data[i]=0xffffffffu;
            }
            cb_push_back(input,1);
        }
#if SKV4_CODEGEN_ASSISTS
        if(!helper && part) for(uint32_t i=0;i<ASSISTS;++i) {
            cb_reserve_back(5,WIDTH);
            noc_semaphore_wait_min(reinterpret_cast<Words>(get_semaphore(i)),start/STEPS+1);
            __sync_synchronize();
            cb_push_back(5,WIDTH);
        }
#endif
    }
#if SKV4_CODEGEN_ASSISTS
    if(helper) return;
#endif
#if SKV4_CODEGEN_MASK_ONLY
    if(n>=K) {
        // The reader is idle during the last sort. Both RISCs can read
        // this immutable page. Only the writer pops it, after the join.
        cb_reserve_back(0,1);
        auto work=reinterpret_cast<Words>(bitmap);
        for(uint32_t i=0;i<16*(1+(n+511)/512);++i) work[i]=0;
        if(n<=16384) {
            cb_wait_front(4,1);
            mark_half(reinterpret_cast<Words>(get_read_ptr(4)),TAKE/2,TAKE);
        } else {
            const uint32_t slabs=(n+16383)/16384;
            cb_wait_front(1,1);
            __sync_synchronize();
            constexpr uint32_t workspace=get_compile_time_arg_val(BUILD_CT_WORKSPACE);
            auto best=reinterpret_cast<Words>(get_read_ptr(1)+workspace)+((slabs-2)&1u)*K;
            cb_wait_front(4,slabs);
            finish_half(best,reinterpret_cast<Words>(get_read_ptr(4)),slabs);
            cb_pop_front(1,1);
        }
        __sync_synchronize();
        cb_push_back(0,1);
    }
#endif
#endif
#if BUILD_SCRATCH != 0 || SKV4_CODEGEN_FINAL
    constexpr uint32_t PAGES=get_compile_time_arg_val(BUILD_CT_PAGES);
#if SKV4_CODEGEN_TWIN && SKV4_CODEGEN_FINAL
    constexpr uint32_t out=SKV4_CB_FINAL_RUN;
#else
    constexpr uint32_t out=4;
#endif
    constexpr uint32_t KEEP=get_compile_time_arg_val(BUILD_CT_KEEP);
    static_assert(KEEP<=K);
    const uint32_t used=n<KEEP ? n : KEEP;
    const uint32_t slabs=(n+16383)/16384;
    // A K512 run occupies the first two faces of a whole untilized page.
    static_assert(K==512 || K==2048);
    constexpr uint32_t STRIDE=K<1024 ? 1024 : K;
#if BUILD_SCRATCH == 0
    // Only split a complete result from one sorted slab. The reader
    // writes the high ranks directly into the writer's static scratch.
    if(slabs!=1 || used<KEEP) return;
    cb_reserve_back(0,1);
    const uint32_t loc=get_write_ptr(1)+64;
#else
    const uint32_t loc=base+64;
#endif
    auto positions=reinterpret_cast<Words>(loc);
#if SKV4_CODEGEN_FINAL
    static_assert(KEEP==100);
    constexpr uint32_t cut=KEEP/2;
    const uint32_t first=BUILD_SCRATCH==0 ? cut : 0;
    const uint32_t end=BUILD_SCRATCH==0 || slabs!=1 || used<KEEP ? used : cut;
#if SKV4_CODEGEN_TWIN
    // NCRISC handles the upper ranks on a full single slab. BRISC
    // publishes the packet only after joining both ID gathers.
#if BUILD_SCRATCH == 1
    cb_reserve_back(SKV4_CB_LOCAL_PACKET,1);
#endif
    const uint32_t packet=get_write_ptr(SKV4_CB_LOCAL_PACKET);
    const uint32_t tmp=loc+512;
#else
    const uint32_t packet=loc+512, tmp=packet+768;
#endif
    auto tokens=reinterpret_cast<Words>(packet);
    auto logits=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(packet+512);
#endif
    auto emit=[&](uint32_t rank,uint32_t slab,uint32_t word) {
        const uint32_t pos=slab*16384+16383u-(word&16383u);
        positions[rank]=pos;
#if SKV4_CODEGEN_FINAL
        // Undo the positive FP32 offset and sign ordering in integer space.
        const uint32_t key=word>>14;
        logits[rank]=uint16_t(key ^ ((key&65536u) ? 0u : 0x7fffu));
        noc_async_read(ids.get_noc_addr(kv*PAGES+pos/32)+(pos&16)*4,tmp+rank*64,64);
#endif
    };
#if SKV4_CODEGEN_MASKS
    static_assert(KEEP==K);
    constexpr uint32_t MASK_STRIDE=1+(PAGES+15)/16;
    constexpr uint32_t PREFIX=get_compile_time_arg_val(BUILD_CT_PREFIX);
    const uint32_t masks_start=loc+K*4;
    auto work=reinterpret_cast<Words>(masks_start);
    auto bits=work+16;
    const uint32_t pages=(n+511)/512;
    for(uint32_t i=0;i<(pages+1)*16;++i) work[i]=0;
#endif
    // Inverse of the untilized run permutation.
    auto physical=[](uint32_t r) {
        if constexpr(K==512) return (r>>5)|((r&15)<<5)|(r&16);
        return (r>>7) | ((r&15)<<6) | (r&16) | ((r&64)>>1) | ((r&32)<<5);
    };
#if SKV4_CODEGEN_MASK_ONLY
    if(slabs<=1) {
        if(slabs) {
            cb_wait_front(out,1);
            const auto packed=reinterpret_cast<Words>(get_read_ptr(out));
            // No cross-slab merge: the committed order already matches
            // the prefix lanes. Short frontiers skip the padded positions.
            if(used==K) {
                mark_half(packed,0,TAKE/2);
                cb_wait_front(0,1);
                auto other=reinterpret_cast<Words>(get_read_ptr(0)+64+K*4);
                work[0]|=other[0];
                #pragma GCC unroll 8
                for(uint32_t i=16;i<(pages+1)*16;++i) work[i]|=other[i];
                cb_pop_front(0,1);
            } else {
                uint32_t marked=0;
                for(uint32_t i=0;i<K && marked<PREFIX;++i) {
                    const uint32_t pos=16383u-(packed[i]&16383u);
                    if(pos>=n) continue;
                    ++marked;
                    bits[pos/32]|=1u<<(pos&31);
                }
                if(marked!=(used<PREFIX ? used : PREFIX)) work[0]=32;
            }
            cb_pop_front(out,1);
        }
    } else
#endif
    {
        for(uint32_t i=used;i<KEEP;++i) positions[i]=0xffffffffu;
        if(slabs) {
            cb_wait_front(out,1);
            auto packed=reinterpret_cast<Words>(get_read_ptr(out));
            if(slabs==1) {
#if SKV4_CODEGEN_FINAL
                for(uint32_t i=first;i<end;++i) emit(i,0,packed[physical(i)]);
#else
                uint32_t i=0;
                // Adjacent ranks have a constant stride inside each group
                // of 16. Separate the eight loads from their dependent stores.
                for(;i+8<=used;i+=8) {
                    const uint32_t base_lane=physical(i);
                    uint32_t words[8];
                    #pragma GCC unroll 8
                    for(uint32_t j=0;j<8;++j) words[j]=packed[base_lane+(K==2048 ? 64 : 32)*j];
                    #pragma GCC unroll 8
                    for(uint32_t j=0;j<8;++j) emit(i+j,0,words[j]);
                }
                for(;i<used;++i) emit(i,0,packed[physical(i)]);
#endif
            } else {
                // Combine successive pages while the SFPU sorts later slabs.
                // Compress the ordered key to 16 bits. In a score tie, the
                // smaller physical offset wins between slabs, and consuming
                // each stream in order resolves ties within a slab.
                constexpr uint32_t MAX_SLABS=(PAGES+511)/512;
                static_assert(MAX_SLABS*STRIDE<=65536);
                constexpr uint32_t workspace=get_compile_time_arg_val(BUILD_CT_WORKSPACE);
                auto best=reinterpret_cast<Words>(base+workspace);
                auto next=best+KEEP;
                auto expand=[&](Words dst,uint32_t s) {
                    constexpr uint32_t batch=KEEP%8==0 ? 8 : 4;
                    static_assert(KEEP%batch==0);
                    for(uint32_t i=0;i<KEEP;i+=batch) {
                        const uint32_t lane=s*STRIDE+physical(i);
                        uint32_t words[batch];
                        #pragma GCC unroll 8
                        for(uint32_t j=0;j<batch;++j)
                            words[j]=packed[lane+(K==2048 ? 64 : 32)*j];
                        #pragma GCC unroll 8
                        for(uint32_t j=0;j<batch;++j) {
                            const uint32_t slot=lane+(K==2048 ? 64 : 32)*j;
                            dst[i+j]=(((words[j]<<2)^0x80000000u)&0xffff0000u)|(65535-slot);
                        }
                    }
                };
                expand(best,0);
#if SKV4_CODEGEN_MASK_ONLY
                const uint32_t limit=slabs-1;
#else
                const uint32_t limit=slabs;
#endif
                for(uint32_t s=1;s<limit;++s) {
                    cb_wait_front(out,s+1);
                    expand(positions,s);
                    auto older=best, recent=positions;
                    uint32_t left=*older, right=*recent;
                    for(uint32_t i=0;i+1<KEEP;++i) {
                        if(left>right) { next[i]=left; left=*++older; }
                        else { next[i]=right; right=*++recent; }
                    }
                    next[KEEP-1]=left>right ? left : right;
                    auto tmp_page=best;
                    best=next;
                    next=tmp_page;
                }
#if SKV4_CODEGEN_MASK_ONLY
                cb_reserve_back(1,1);
                __sync_synchronize();
                cb_push_back(1,1);
                cb_wait_front(out,slabs);
                finish_half(best,packed,slabs);
                cb_wait_front(0,1);
                __sync_synchronize();
                auto other=reinterpret_cast<Words>(get_read_ptr(0)+64+K*4);
                work[0]|=other[0];
                #pragma GCC unroll 8
                for(uint32_t i=16;i<(pages+1)*16;++i) work[i]|=other[i];
                cb_pop_front(0,1);
#else
                for(uint32_t i=0;i<KEEP;++i) {
                    const uint32_t slot=65535-(best[i]&65535u);
                    emit(i,slot/STRIDE,packed[slot]);
                }
#endif
            }
#if !SKV4_CODEGEN_FINAL
            cb_pop_front(out,slabs);
#endif
        }
#if SKV4_CODEGEN_FINAL
        // An upstream sticky error can leave a short or empty input. Preserve
        // the safe dummy IDs consumed before the host observes that error.
        noc_async_read_barrier();
        for(uint32_t i=first;i<end;++i)
            tokens[i]=reinterpret_cast<Words>(tmp+i*64)[positions[i]&15];
#if BUILD_SCRATCH == 0
        __sync_synchronize();
        cb_push_back(0,1);
#else
        if(end<used) {
            cb_wait_front(0,1);
            __sync_synchronize();
            cb_pop_front(0,1);
        }
        if(slabs) cb_pop_front(out,slabs);
        for(uint32_t i=used;i<128;++i) {
            tokens[i]=i<KEEP ? 0 : 0xffffffffu;
            logits[i]=0xff80u;
        }
        noc_async_write(packet,result.get_noc_addr(h),768);
#if SKV4_CODEGEN_TWIN
        __sync_synchronize();
        cb_push_back(SKV4_CB_LOCAL_PACKET,1);
#endif
#endif
#elif !SKV4_CODEGEN_MASK_ONLY
        noc_async_write(loc,result.get_noc_addr(h),KEEP*4);
#endif
#if SKV4_CODEGEN_MASKS
#if !SKV4_CODEGEN_MASK_ONLY
"""
    + PREFIX_MARK
    + r"""
#endif
#endif
    }
#if SKV4_CODEGEN_MASKS
    for(uint32_t page=0;page<=pages;++page) {
        noc_async_write(masks_start+page*64,masks.get_noc_addr(h*MASK_STRIDE+page),64);
        if((page&127)==127) noc_async_write_barrier();
    }
#endif
    noc_async_write_barrier();
#endif
"""
)


def rank_teams(heads, group, workers):
    """Give each head up to two helpers, sharing one between paired heads when needed."""
    if workers < heads:
        raise ValueError("rank selection needs one root per head")
    spare = workers - heads
    dedicated = min(2, spare // heads)
    if dedicated or group % 2 or spare * 2 < heads:
        return dedicated, 1
    return 1, 2


@dataclass(frozen=True)
class RankPlan:
    tensors: dict
    pages: dict
    preamble: str
    scalars: dict
    scratch: int
    define: str
    assists: int
    sharing: int
    compute_cbs: list


def plan(tt, device, layout, pool, scores, result, masks, prefix, *, budget=110):
    grid = device.compute_with_storage_grid_size()
    n = layout.n_heads
    assists, sharing = (
        rank_teams(n, layout.group, min(budget, grid.x * grid.y))
        if scores.bits != 8
        else (0, 1)
    )
    slabs = (pool.pages + 511) // 512
    final = scores.bits == 8
    # Keep the complete Stage 1.5 physical frontier. Both later cutoffs
    # fit within a single K512 run per slab, including all ties by position.
    stride, run = score_pages(scores.bits, pool.stride)
    define = f"#define SKV4_CODEGEN_RUN {run}\n"
    define += f"#define SKV4_CODEGEN_ASSISTS {assists}\n#define SKV4_CODEGEN_SHARING {sharing}\n"
    keep = 2048 if masks is not None else 100 if final else result.shape[-1]
    tensors = dict(counts=pool.counts)
    pages = dict(counts=64)
    if scores.rows is not None:
        tensors["scores"] = scores.rows
        pages["scores"] = run * 2
    if result is not None:
        tensors["result"] = result
        pages["result"] = keep * 4
    scratch = 64 + keep * 4
    if final:
        pages.update(ids=128, result=768)
        tensors["ids"] = pool.ids
        scratch = 64 + 512 + 768 + keep * 64
    if masks is not None:
        tensors["masks"] = masks
        pages["masks"] = 64
        scratch += 64 * (1 + (pool.pages + 15) // 16)
    workspace = scratch
    if slabs > 1:
        scratch += ((8 * keep + 63) // 64) * 64
    extra = []
    if assists:
        width = max(1, run // 1024)
        extra = [
            # A distinct page per slab avoids acknowledgement traffic.
            (5, tt.uint32, 4096, slabs * assists * width),
            (6, tt.uint32, 4096, width * 2),
        ]
    return RankPlan(
        tensors=tensors,
        pages=pages,
        preamble=(
            define + f"#define SKV4_CODEGEN_MASK_ONLY {int(result is None)}\n"
            f"#define SKV4_CODEGEN_MASKS {int(masks is not None)}\n"
            f"#define SKV4_CODEGEN_FINAL {int(final)}\n"
        ),
        scalars=dict(
            pages=pool.pages,
            prefix=prefix,
            keep=keep,
            score_stride=stride,
            workspace=workspace,
        ),
        scratch=scratch,
        define=define,
        assists=assists,
        sharing=sharing,
        compute_cbs=[
            (2, tt.bfloat16, 16, 1),
            (3, tt.uint32, 4096, 4),
            (4, tt.uint32, max(1024, run) * 4, slabs),
            *extra,
        ],
    )


def build(tt, device, layout, config: RankPlan):
    """Run the same rank implementation separately on injected scores."""
    assists, sharing = config.assists, config.sharing
    grid = device.compute_with_storage_grid_size()
    n = layout.n_heads
    heads = [dict(kv=i // layout.group, head=i) for i in range(n)]
    if assists:
        for root in heads:
            root.update(helper=0, x0=0, y0=0, x1=0, y1=0)

        def xy(i):
            return device.worker_core_from_logical_core(
                tt.CoreCoord(i % grid.x, i // grid.x)
            )

        for h in range(0, n, sharing):
            a, b = xy(h), xy(h + sharing - 1)
            for i in range(assists):
                heads.append(
                    dict(
                        kv=h // layout.group,
                        head=h,
                        helper=i + 1,
                        x0=a.x,
                        y0=a.y,
                        x1=b.x,
                        y1=b.y,
                    )
                )
    local = dataflow_program(
        tt,
        device,
        TRANSFER,
        config.tensors,
        pages=config.pages,
        preamble=config.preamble,
        scalars=config.scalars,
        jobs=heads,
        writer_jobs=heads,
        scratch=config.scratch,
        compute=config.define + COMPUTE,
        compute_cbs=config.compute_cbs,
        compute_uses_jobs=bool(assists),
        dst_full_sync=True,
    )
    io, desc = local
    if assists:
        desc = tt.ProgramDescriptor(
            kernels=desc.kernels,
            cbs=desc.cbs,
            semaphores=[
                tt.SemaphoreDescriptor(
                    id=i, core_ranges=desc.kernels[0].core_ranges, initial_value=0
                )
                for i in range(assists)
            ],
        )
    return program(tt, io, desc)
