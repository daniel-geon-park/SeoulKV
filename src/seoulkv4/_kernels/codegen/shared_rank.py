"""Stable per-page BF16 selection and KV-wide compaction on data movement RISCs."""

# Build a stable list per occupied BF16 value. Only the 2,048-word
# directory is cleared on each page. A set bit owns a valid list head.
RANK_PAGE = r"""
template<uint32_t K, uint32_t PAGE, bool EMIT=false>
inline uint32_t select_page(uint32_t first, uint32_t live, uint32_t prior,
        volatile tt_l1_ptr uint16_t* values, volatile tt_l1_ptr uint32_t* positions,
        volatile tt_l1_ptr uint32_t* work, uint32_t lane=0) {
    constexpr uint32_t HEAD=(K+31)/32*32;
    constexpr uint32_t KEYS=1u<<16, WORDS=KEYS/32;
    static_assert(PAGE%32==0);
    // The first HEAD words hold the packet on the final page, separate
    // from the links. A single-page run needs no retained position copy.
    auto link=work+HEAD, carry=link+PAGE+HEAD;
    auto present=carry+HEAD, start=present+WORDS;
    const uint32_t n=prior+live, used=n<K ? n : K;
    for(uint32_t i=0;i<WORDS;++i) present[i]=0;
    // Prepend in reverse input order. Earlier pages win all ties and
    // equal scores from the current page retain increasing positions.
    auto push=[&](uint32_t slot) {
        const uint32_t word=values[slot];
        const uint32_t key=word ^ ((word&0x8000u) ? 0u : 0x7fffu);
        const uint32_t w=key>>5, flag=1u<<(key&31), bits=present[w];
        link[slot]=(bits&flag) ? start[key] : 0xffffffffu;
        start[key]=slot;
        present[w]=bits|flag;
    };
    for(uint32_t i=live;i>0;--i) push(HEAD+i-1);
    for(uint32_t i=prior;i>0;--i) push(i-1);
    if constexpr(EMIT)
        for(uint32_t i=0;i<prior;++i) carry[i]=positions[i];
    uint32_t rank=0;
    for(uint32_t w=0;w<WORDS && rank<used;++w) {
        uint32_t bits=present[w];
        while(bits && rank<used) {
            const uint32_t key=w*32+__builtin_ctz(bits);
            bits &= bits-1;
            uint32_t slot=start[key];
            do {
                if constexpr(EMIT) {
                    work[rank]=(key<<16)|(lane*HEAD+rank);
                    positions[rank]=slot<HEAD ? carry[slot] : first+slot-HEAD;
                } else {
                    values[rank]=key ^ ((key&0x8000u) ? 0u : 0x7fffu);
                    carry[rank]=slot<HEAD ? positions[slot] : first+slot-HEAD;
                }
                ++rank;
                slot=link[slot];
            } while(slot!=0xffffffffu && rank<used);
        }
    }
    if constexpr(!EMIT)
        for(uint32_t i=0;i<used;++i) positions[i]=carry[i];
    return used;
}
"""

LOCAL_SELECT = r"""
    constexpr uint32_t PAGE=get_compile_time_arg_val(BUILD_CT_PAGE);
    constexpr uint32_t K=get_compile_time_arg_val(BUILD_CT_KEEP);
    constexpr uint32_t PAGES=get_compile_time_arg_val(BUILD_CT_PAGES);
    constexpr uint32_t HEAD=(K+31)/32*32;
    const uint32_t kv=get_arg_val<uint32_t>(BUILD_RT_KV);
    const uint32_t h=get_arg_val<uint32_t>(BUILD_RT_HEAD);
    const uint32_t base=get_write_ptr(BUILD_SCRATCH), val=base+64, loc=val+(HEAD+PAGE)*2;
    auto values=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(val);
    auto positions=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(loc);
    auto work=positions+HEAD;
    noc_async_read(counts.get_noc_addr(kv),base,64);
    noc_async_read_barrier();
    const uint32_t n=*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    constexpr uint32_t FAN=get_compile_time_arg_val(BUILD_CT_FAN);
    const uint32_t lane=get_arg_val<uint32_t>(BUILD_RT_LANE);
    const uint32_t rows=(n+31)/32;
    const uint32_t begin=rows*lane/FAN*32;
    const uint32_t limit=rows*(lane+1)/FAN*32;
    const uint32_t stop=limit<n ? limit : n;
    uint32_t used=0;
    for(uint32_t first=begin;first<stop;first+=PAGE) {
        const uint32_t live=stop-first<PAGE ? stop-first : PAGE;
        for(uint32_t i=0;i<live;i+=32) {
            noc_async_read(scores.get_noc_addr(h*PAGES+(first+i)/32),val+(HEAD+i)*2,64);
            if(i%4096==4064) noc_async_read_barrier();
        }
        noc_async_read_barrier();
        if(first+live==stop)
            used=select_page<K,PAGE,true>(first,live,used,values,positions,work,lane);
        else
            used=select_page<K,PAGE>(first,live,used,values,positions,work);
    }
    // Sorted, disjoint intervals. The low half of a key addresses a
    // temporary run, never the original pool (which can exceed 65535).
    static_assert(FAN>0 && FAN<=8 && FAN*HEAD<65536);
    for(uint32_t i=used;i<HEAD;++i) {
        work[i]=0xffffffffu;
        positions[i]=0xffffffffu;
    }
    const uint32_t row=h*FAN+lane;
    noc_async_write(loc,run_pos.get_noc_addr(row),HEAD*4);
    noc_async_write(loc+HEAD*4,run_keys.get_noc_addr(row),HEAD*4);
    noc_async_write_barrier();
"""


PREFIX_MARK = r"""
    auto mark=[&](uint32_t pos) {
        if(pos>=n) { work[0]=32; return; }
        bits[pos/32]|=1u<<(pos&31);
    };
    if(used==K && PREFIX%64==0) {
        // Each complete group of 64 physical lanes fixes logical rank
        // bits 5 and 0..3. Visit those ranks in contiguous memory order.
        constexpr uint32_t LIMIT=(PREFIX/1024)*32+(PREFIX%1024)/64;
        for(uint32_t begin=0;begin<K;begin+=16) {
            constexpr uint32_t mask=0x2fu;
            const uint32_t field=begin&mask;
            if(field>=LIMIT) continue;
            const uint32_t count=LIMIT-field<16 ? LIMIT-field : 16;
            #pragma GCC unroll 8
            for(uint32_t i=0;i<count;++i) mark(positions[begin+i]);
        }
    } else {
        // A partial frontier compacts invalid physical lanes first.
        uint32_t marked=0;
        for(uint32_t i=0;i<K && marked<PREFIX;++i) {
            const uint32_t rank=((i&15)<<7)|(i&16)|((i&32)<<1)|((i>>6)&15)|((i>>10)<<5);
            if(rank>=used) continue;
            ++marked;
            mark(positions[rank]);
        }
    }
"""

SELECT = (
    r"""
    constexpr uint32_t K=get_compile_time_arg_val(BUILD_CT_KEEP);
    [[maybe_unused]] constexpr uint32_t PAGES=get_compile_time_arg_val(BUILD_CT_PAGES);
    constexpr uint32_t FAN=get_compile_time_arg_val(BUILD_CT_FAN);
    constexpr uint32_t HEAD=(K+31)/32*32;
    const uint32_t kv=get_arg_val<uint32_t>(BUILD_RT_KV);
    const uint32_t h=get_arg_val<uint32_t>(BUILD_RT_HEAD);
    const uint32_t base=get_write_ptr(BUILD_SCRATCH), val=base+64, loc=val+HEAD*2;
    const uint32_t keys=loc+HEAD*4, offsets=keys+FAN*HEAD*4;
    using Words=volatile tt_l1_ptr uint32_t*;
    auto positions=reinterpret_cast<Words>(loc);
    auto words=reinterpret_cast<Words>(keys);
    auto source=reinterpret_cast<Words>(offsets);
    noc_async_read(counts.get_noc_addr(kv),base,64);
    for(uint32_t f=0;f<FAN;++f) {
        const uint32_t row=h*FAN+f;
        noc_async_read(run_keys.get_noc_addr(row), keys+f*HEAD*4, HEAD*4);
        noc_async_read(run_pos.get_noc_addr(row), offsets+f*HEAD*4, HEAD*4);
    }
    noc_async_read_barrier();
    const uint32_t n=*reinterpret_cast<Words>(base);
    const uint32_t used=n<K ? n : K;
    uint32_t front[FAN];
    for(uint32_t f=0;f<FAN;++f) front[f]=words[f*HEAD];
    // A tie goes to the earlier run, then the earlier rank in that run.
    // A full run can only be exhausted on the final output rank.
    for(uint32_t i=0;i<used;++i) {
        uint32_t pick=front[0];
        #pragma GCC unroll 8
        for(uint32_t f=1;f<FAN;++f) if(front[f]<pick) pick=front[f];
        const uint32_t offset=pick&65535u;
        positions[i]=source[offset];
#if SKV4_CODEGEN_FINAL
        const uint32_t key=pick>>16;
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(val)[i]=key ^ ((key&0x8000u) ? 0u : 0x7fffu);
#endif
        if(i+1<used) front[offset/HEAD]=words[offset+1];
    }
#if SKV4_CODEGEN_MASKS
    auto work=words;
#endif
#if SKV4_CODEGEN_FINAL
    auto values=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(val);
    // Gather the selected IDs and unscaled logits as one 768-byte packet.
    // An earlier error produces zero work. Supply safe addresses until the
    // host observes the sticky error, so no consumer can read out of bounds.
    const uint32_t packet=loc+HEAD*4, tmp=packet+768;
    auto tokens=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(packet);
    auto logits=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(packet+512);
    static_assert(K==100 && HEAD==128);
    for(uint32_t i=0;i<used;++i)
        noc_async_read(ids.get_noc_addr(kv*PAGES+positions[i]/32),tmp+i*128,128);
    noc_async_read_barrier();
    for(uint32_t i=0;i<HEAD;++i) {
        tokens[i]=i<used ? *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            tmp+i*128+(positions[i]%32)*4) : (i<K ? 0 : 0xffffffffu);
        logits[i]=i<used ? values[i] : 0xff80u;
    }
    noc_async_write(packet,result.get_noc_addr(h),768);
#else
    for(uint32_t i=used;i<K;++i) positions[i]=0xffffffffu;
    noc_async_write(loc,result.get_noc_addr(h),K*4);
#if SKV4_CODEGEN_MASKS
    // Each selector emits its own bitmap in A coordinates. Reuse the
    // radix workspace only after merging every live page.
    constexpr uint32_t PREFIX=get_compile_time_arg_val(BUILD_CT_PREFIX);
    constexpr uint32_t MASK_STRIDE=1+(PAGES+15)/16;
    static_assert(K==2048);
    auto bits=work+16;
    const uint32_t pages=(n+511)/512;
    for(uint32_t i=0;i<(pages+1)*16;++i) work[i]=0;
"""
    + PREFIX_MARK
    + r"""
    const uint32_t masks_start=loc+HEAD*4;
    for(uint32_t page=0;page<=pages;++page) {
        noc_async_write(masks_start+page*64,masks.get_noc_addr(h*MASK_STRIDE+page),64);
        if((page&127)==127) noc_async_write_barrier();
    }
#endif
#endif
    noc_async_write_barrier();
"""
)


# Stage 1.6 preserves the first (query, rank) within each source shard.
FILTER_SHARDS = r"""
    constexpr uint32_t GROUP=get_compile_time_arg_val(BUILD_CT_GROUP);
    constexpr uint32_t K=get_compile_time_arg_val(BUILD_CT_KEEP);
    constexpr uint32_t SHARDS=4;
    const uint32_t kv=get_arg_val<uint32_t>(BUILD_RT_KV);
    const uint32_t h=get_arg_val<uint32_t>(BUILD_RT_LANE);
    const uint32_t base=get_write_ptr(BUILD_SCRATCH);
    using Words=volatile tt_l1_ptr uint32_t*;
    const uint32_t src=base+64, dst=src+GROUP*K*4;
    auto meta=reinterpret_cast<Words>(base);
    auto order=reinterpret_cast<Words>(src);
    auto own=order+h*K;
    auto chosen=reinterpret_cast<Words>(dst);
    auto seen=reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst+SHARDS*K*4);
    noc_async_read(counts.get_noc_addr(kv),base,64);
    for(uint32_t i=0;i<=h;++i)
        noc_async_read(frontier.get_noc_addr(kv*GROUP+i),src+i*K*4,K*4);
    noc_async_read_barrier();
    const uint32_t n=meta[0], live=n<K ? n : K;
    uint32_t error=meta[1];
    // Only our own valid positions are queried. Initialize those bytes,
    // then mark every position belonging to any earlier Q in this KV.
    for(uint32_t i=0;i<live;++i) {
        const uint32_t pos=own[i];
        if(pos<n) seen[pos]=0;
        else error|=32;
    }
    if(n) {
        #pragma GCC unroll 8
        for(uint32_t i=0;i<h*K;++i) {
            const uint32_t pos=order[i];
            if(pos<n) seen[pos]=1;
        }
    }
    uint32_t lengths[SHARDS]={};
    const uint32_t a=(n+3)/4, b=(n/4)*2+(n%4<2 ? n%4 : 2), c=n-n/4;
    if(!error) for(uint32_t i=0;i<live;++i) {
        const uint32_t pos=own[i];
        if(seen[pos]) continue;
        seen[pos]=1;
        const uint32_t s=(pos>=a)+(pos>=b)+(pos>=c);
        chosen[s*K+lengths[s]++]=pos;
    }
    const uint32_t part=kv*GROUP+h;
    for(uint32_t s=0;s<SHARDS;++s) {
        meta[4+s]=lengths[s];
        if(lengths[s])
            noc_async_write(dst+s*K*4,pieces.get_noc_addr(part*SHARDS+s),((lengths[s]+15)/16)*64);
    }
    meta[1]=error;
    noc_async_write(base,parts.get_noc_addr(part),64);
    noc_async_write_barrier();
"""


PACK_SHARDS = r"""
    constexpr uint32_t PAGES=get_compile_time_arg_val(BUILD_CT_PAGES);
    constexpr uint32_t STRIDE=get_compile_time_arg_val(BUILD_CT_STRIDE);
    constexpr uint32_t GROUP=get_compile_time_arg_val(BUILD_CT_GROUP);
    constexpr uint32_t K=get_compile_time_arg_val(BUILD_CT_KEEP);
    constexpr uint32_t WORKERS=get_compile_time_arg_val(BUILD_CT_WORKERS);
    constexpr uint32_t SHARDS=4, MAX_ROWS=(STRIDE+WORKERS-1)/WORKERS*32;
    const uint32_t kv=get_arg_val<uint32_t>(BUILD_RT_KV);
    const uint32_t lane=get_arg_val<uint32_t>(BUILD_RT_LANE);
    const uint32_t base=get_write_ptr(BUILD_SCRATCH);
    using Words=volatile tt_l1_ptr uint32_t*;
    const uint32_t headers=base+64, src=headers+GROUP*64;
    const uint32_t pos_addr=src+K*4, token_addr=pos_addr+MAX_ROWS*4;
    const uint32_t data=token_addr+128;
    auto meta=reinterpret_cast<Words>(base);
    auto info=reinterpret_cast<Words>(headers);
    auto part=reinterpret_cast<Words>(src);
    auto chosen=reinterpret_cast<Words>(pos_addr);
    auto tokens=reinterpret_cast<Words>(token_addr);
    // Only the publisher consumes the sticky output status. No peer may
    // observe an underflow published by this same invocation.
    if(!lane) noc_async_read(next_counts.get_noc_addr(kv),base,64);
    for(uint32_t h=0;h<GROUP;++h)
        noc_async_read(parts.get_noc_addr(kv*GROUP+h),headers+h*64,64);
    noc_async_read_barrier();
    const uint32_t n=info[0];
    uint32_t error=0, lengths[SHARDS]={};
    for(uint32_t h=0;h<GROUP;++h) {
        error|=info[16*h+1];
        for(uint32_t s=0;s<SHARDS;++s) lengths[s]+=info[16*h+4+s];
    }
    uint32_t total=0;
    for(uint32_t s=0;s<SHARDS;++s) total+=lengths[s];
    if(total>STRIDE*32) error|=64;
    const uint32_t pages=(total+31)/32;
    const uint32_t begin=pages*lane/WORKERS*32, end=pages*(lane+1)/WORKERS*32;
    // Stitch in shard, head, rank order. Each worker writes whole pages
    // and reads only the overlapping sections of the contributing lists.
    if(!error && begin<end) {
        uint32_t start=0;
        for(uint32_t s=0;s<SHARDS && start<end;++s) {
            if(start+lengths[s]<=begin) { start+=lengths[s]; continue; }
            for(uint32_t h=0;h<GROUP && start<end;++h) {
                const uint32_t size=info[h*16+4+s];
                const uint32_t stop=start+size;
                if(size && stop>begin) {
                    const uint32_t lo=begin>start ? begin-start : 0;
                    const uint32_t hi=stop>end ? end-start : size;
                    const uint32_t aligned=lo/16*16;
                    const uint32_t index=(kv*GROUP+h)*SHARDS+s;
                    noc_async_read(pieces.get_noc_addr(index)+aligned*4,src,((hi-aligned+15)/16)*64);
                    noc_async_read_barrier();
                    for(uint32_t j=lo;j<hi;++j) chosen[start+j-begin]=part[j-aligned];
                }
                start=stop;
            }
        }
        for(uint32_t i=begin;i<end;i+=32) {
            auto row=chosen+(i-begin);
            const uint32_t used=total-i<32 ? total-i : 32;
            for(uint32_t j=0;j<used;++j) {
                const uint32_t p=row[j];
                noc_async_read(ids.get_noc_addr(kv*PAGES+p/32)+(p&16)*4,data+j*64,64);
            }
            noc_async_read_barrier();
            for(uint32_t j=0;j<used;++j)
                tokens[j]=*reinterpret_cast<Words>(data+j*64+(row[j]&15)*4);
            for(uint32_t j=used;j<32;++j) { tokens[j]=0xffffffffu; row[j]=0xffffffffu; }
            const uint32_t page=kv*STRIDE+i/32;
            noc_async_write(token_addr,next_ids.get_noc_addr(page),128);
            noc_async_write(pos_addr+(i-begin)*4,positions.get_noc_addr(page),128);
            noc_async_write_barrier();
        }
    }
    if(!lane) {
        error|=meta[1];
        if(total<get_compile_time_arg_val(BUILD_CT_MINIMUM)) error|=128;
        meta[0]=error ? 0 : total; meta[1]=error; meta[2]=n; meta[3]=total;
        for(uint32_t s=0;s<SHARDS;++s) meta[4+s]=lengths[s];
        noc_async_write(base,next_counts.get_noc_addr(kv),64);
        noc_async_write_barrier();
    }
"""

GATHER_PREFIX = r"""
    constexpr uint32_t PAGES=get_compile_time_arg_val(BUILD_CT_PAGES);
    constexpr uint32_t GROUP=get_compile_time_arg_val(BUILD_CT_GROUP);
    constexpr uint32_t WORKERS=get_compile_time_arg_val(BUILD_CT_WORKERS);
    constexpr uint32_t STRIDE=(PAGES+WORKERS-1)/WORKERS;
    constexpr uint32_t MASK_STRIDE=1+(PAGES+15)/16;
    // The first word can start at offset 15 within its 64-byte page.
    constexpr uint32_t MAX_MASK=(STRIDE+30)/16;
    constexpr uint32_t BATCH=32;
    const uint32_t kv=get_arg_val<uint32_t>(BUILD_RT_KV);
    const uint32_t lane=get_arg_val<uint32_t>(BUILD_RT_LANE);
    const uint32_t part=kv*WORKERS+lane;
    const uint32_t base=get_write_ptr(BUILD_SCRATCH);
    using Words=volatile tt_l1_ptr uint32_t*;
    auto meta=reinterpret_cast<Words>(base);
    const uint32_t tmp=base+128;
    const uint32_t mark=tmp+GROUP*(MAX_MASK+1)*64;
    const uint32_t data=mark+MAX_MASK*64;
    const uint32_t dest=data+BATCH*128;
    auto seen=reinterpret_cast<Words>(mark);
    auto src=reinterpret_cast<Words>(tmp);
    auto tokens=reinterpret_cast<Words>(dest);
    noc_async_read(counts.get_noc_addr(kv),base,64);
    noc_async_read(next_counts.get_noc_addr(kv),base+64,64);
    noc_async_read_barrier();
    const uint32_t n=meta[0], words=(n+31)/32;
    uint32_t error=meta[1]|meta[17];
    // Each worker owns a contiguous interval of 32-ID rows. Only the
    // read-only mask pages at the interval boundaries may overlap.
    const uint32_t begin=words*lane/WORKERS, end=words*(lane+1)/WORKERS;
    const uint32_t length=end-begin, first_mask=begin/16;
    const uint32_t span=length ? (end+15)/16-first_mask : 0;
    if(n) {
        for(uint32_t h=0;h<GROUP;++h) {
            const uint32_t start=(kv*GROUP+h)*MASK_STRIDE;
            const uint32_t ptr=tmp+h*(MAX_MASK+1)*64;
            // Lane zero checks all selector errors, even on small inputs
            // where it owns no complete row.
            if(!lane) noc_async_read(masks.get_noc_addr(start),ptr,64);
            for(uint32_t p=0;p<span;++p)
                noc_async_read(masks.get_noc_addr(start+1+first_mask+p),ptr+(1+p)*64,64);
            if((h&7)==7) noc_async_read_barrier();
        }
        noc_async_read_barrier();
        for(uint32_t w=0;w<length;++w) seen[w]=0;
        for(uint32_t h=0;h<GROUP;++h) {
            auto packet=src+h*(MAX_MASK+1)*16;
            if(!lane) error|=packet[0];
            auto mask=packet+16+(begin&15);
            for(uint32_t w=0;w<length;++w) seen[w]|=mask[w];
        }
    }
    uint32_t total=0;
    auto flush=[&](uint32_t page) {
        noc_async_write(dest,pieces.get_noc_addr(part*STRIDE+page),128);
        noc_async_write_barrier();
    };
    for(uint32_t first=0;first<length;first+=BATCH) {
        const uint32_t limit=length-first<BATCH ? length-first : BATCH;
        for(uint32_t i=0;i<limit;++i) {
            if(seen[first+i])
                noc_async_read(ids.get_noc_addr(kv*PAGES+begin+first+i),data+i*128,128);
        }
        noc_async_read_barrier();
        for(uint32_t i=0;i<limit;++i) {
            uint32_t bits=seen[first+i];
            auto row=reinterpret_cast<Words>(data+i*128);
            while(bits) {
                tokens[total&31]=row[__builtin_ctz(bits)];
                bits &= bits-1;
                if((++total&31)==0) flush((total-1)/32);
            }
        }
    }
    if(total&31) {
        for(uint32_t i=total&31;i<32;++i) tokens[i]=0xffffffffu;
        flush(total/32);
    }
    // The packer sums column two. Count the source length exactly once.
    meta[0]=total; meta[1]=error; meta[2]=lane ? 0 : n; meta[3]=total;
    noc_async_write(base,parts.get_noc_addr(part),64);
    noc_async_write_barrier();
"""
