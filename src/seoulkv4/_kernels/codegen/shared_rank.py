"""Stable per-page BF16 selection and KV-wide compaction on data movement RISCs."""

# The retained list precedes a later page. Stable radix passes thus resolve
# equal BF16 keys by global source position across every possible page cut.
# Only the temporary index within [prior, page] is 16-bit.
RANK_PAGE = r"""
template<uint32_t K, uint32_t PAGE>
inline uint32_t select_page(uint32_t first, uint32_t live, uint32_t prior,
        volatile tt_l1_ptr uint16_t* values, volatile tt_l1_ptr uint32_t* positions,
        volatile tt_l1_ptr uint32_t* work) {
    constexpr uint32_t HEAD=(K+31)/32*32;
    static_assert(PAGE%32==0 && PAGE+HEAD<=65536);
    auto sorted=work, temp=sorted+PAGE+HEAD, carry=temp+PAGE+HEAD;
    auto lo=carry+HEAD, hi=lo+256;
    const uint32_t n=prior+live;
    for(uint32_t i=0;i<256;++i) { lo[i]=0; hi[i]=0; }
    for(uint32_t i=0;i<n;++i) {
        const uint32_t slot=i<prior ? i : HEAD+i-prior;
        const uint32_t word=values[slot];
        const uint32_t key=word ^ ((word&0x8000u) ? 0u : 0x7fffu);
        sorted[i]=(key<<16)|slot;
        ++lo[key&255u]; ++hi[key>>8];
    }
    uint32_t a=0,b=0;
    for(uint32_t i=0;i<256;++i) {
        const uint32_t x=lo[i],y=hi[i];
        lo[i]=a; hi[i]=b; a+=x; b+=y;
    }
    for(uint32_t i=0;i<n;++i) {
        const uint32_t word=sorted[i];
        temp[lo[(word>>16)&255u]++]=word;
    }
    for(uint32_t i=0;i<n;++i) {
        const uint32_t word=temp[i];
        const uint32_t rank=hi[word>>24]++;
        if(rank<K) sorted[rank]=word;
    }
    const uint32_t used=n<K ? n : K;
    for(uint32_t i=0;i<used;++i) {
        const uint32_t pair=sorted[i], key=pair>>16, slot=pair&65535u;
        values[i]=key ^ ((key&0x8000u) ? 0u : 0x7fffu);
        carry[i]=slot<HEAD ? positions[slot] : first+slot-HEAD;
    }
    for(uint32_t i=0;i<used;++i) positions[i]=carry[i];
    return used;
}
"""

SELECT = r"""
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
    uint32_t used=0;
    for(uint32_t first=0;first<n;first+=PAGE) {
        const uint32_t live=n-first<PAGE ? n-first : PAGE;
        for(uint32_t i=0;i<live;i+=32) {
            noc_async_read(scores.get_noc_addr(h*PAGES+(first+i)/32),val+(HEAD+i)*2,64);
            if(i%4096==4064) noc_async_read_barrier();
        }
        noc_async_read_barrier();
        used=select_page<K,PAGE>(first,live,used,values,positions,work);
    }
#if SKV4_CODEGEN_FINAL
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
#endif
    noc_async_write_barrier();
"""


# U15 follows the original K2048 untilized physical lane order. Apply that
# permutation once to global ranks, never separately to each input page.
UNION = r"""
    constexpr uint32_t PAGES=get_compile_time_arg_val(BUILD_CT_PAGES);
    constexpr uint32_t STRIDE=get_compile_time_arg_val(BUILD_CT_STRIDE);
    constexpr uint32_t K=get_compile_time_arg_val(BUILD_CT_KEEP);
    constexpr uint32_t GROUP=get_compile_time_arg_val(BUILD_CT_GROUP);
    constexpr uint32_t PREFIX=get_compile_time_arg_val(BUILD_CT_PREFIX);
    constexpr uint32_t WORDS=(PAGES+15)/16*16;
    const uint32_t kv=get_arg_val<uint32_t>(BUILD_RT_KV);
    const uint32_t base=get_write_ptr(BUILD_SCRATCH);
    using Words=volatile tt_l1_ptr uint32_t*;
    const uint32_t ranks=base+128, mark=ranks+K*4;
    const uint32_t batch=mark+WORDS*4;
    const uint32_t src=batch+128, tmp=src+128;
    auto meta=reinterpret_cast<Words>(base);
    auto order=reinterpret_cast<Words>(ranks);
    auto seen=reinterpret_cast<Words>(mark);
    auto chosen=reinterpret_cast<Words>(batch);
    auto tokens=reinterpret_cast<Words>(src);
    noc_async_read(counts.get_noc_addr(kv),base,64);
    noc_async_read(next_counts.get_noc_addr(kv),base+64,64);
    noc_async_read_barrier();
    const uint32_t n=meta[0];
    uint32_t error=meta[1]|meta[17];
    const uint32_t live_words=(n+31)/32;
    for(uint32_t i=0;i<live_words;++i) seen[i]=0;
#if SKV4_CODEGEN_BY_SHARD
    // Stage II owns one sublist per balanced source shard. Inside that
    // list the first (query head, rank) wins, independent of timing.
    constexpr uint32_t SHARDS=4;
    auto by_shard=reinterpret_cast<Words>(tmp+32*128);
    uint32_t lengths[SHARDS]={};
    uint32_t boundaries[SHARDS];
    for(uint32_t i=0;i<SHARDS;++i)
        boundaries[i]=(n/SHARDS)*(i+1)+(i<n%SHARDS ? i+1 : n%SHARDS);
#endif
    if(n) for(uint32_t h=0;h<GROUP;++h) {
        noc_async_read(frontier.get_noc_addr(kv*GROUP+h),ranks,K*4);
        noc_async_read_barrier();
        uint32_t used=0;
        for(uint32_t i=0;i<K && used<PREFIX;++i) {
#if SKV4_CODEGEN_BY_SHARD
            const uint32_t rank=i;
#else
            static_assert(K==2048);
            const uint32_t rank=((i&15)<<7)|(i&16)|((i&32)<<1)|((i>>6)&15)|((i>>10)<<5);
#endif
            if(rank>=n) continue;
            ++used;
            const uint32_t pos=order[rank];
            if(pos>=n) { error|=32; continue; }
            const uint32_t bit=1u<<(pos&31);
            if(seen[pos/32]&bit) continue;
            seen[pos/32]|=bit;
#if SKV4_CODEGEN_BY_SHARD
            uint32_t s=0;
            while(s+1<SHARDS && pos>=boundaries[s]) ++s;
            by_shard[s*GROUP*K+lengths[s]++]=pos;
#endif
        }
    }
    uint32_t total=0, used=0;
    auto flush = [&]() {
        if (total/32>=STRIDE) { error|=64; used=0; return; }
        for(uint32_t i=0;i<used;++i)
            noc_async_read(ids.get_noc_addr(kv*PAGES+chosen[i]/32),tmp+i*128,128);
        noc_async_read_barrier();
        for(uint32_t i=0;i<used;++i)
            tokens[i]=*reinterpret_cast<Words>(tmp+i*128+(chosen[i]%32)*4);
        for(uint32_t i=used;i<32;++i) {
            tokens[i]=0xffffffffu; chosen[i]=0xffffffffu;
        }
        const uint32_t page=kv*STRIDE+total/32;
        noc_async_write(src,next_ids.get_noc_addr(page),128);
#if SKV4_CODEGEN_BY_SHARD
        noc_async_write(batch,positions.get_noc_addr(page),128);
#endif
        noc_async_write_barrier();
        total+=used; used=0;
    };
#if SKV4_CODEGEN_BY_SHARD
    for(uint32_t s=0;s<SHARDS;++s) for(uint32_t i=0;i<lengths[s];++i) {
        chosen[used++]=by_shard[s*GROUP*K+i];
        if(used==32) flush();
    }
#else
    for(uint32_t w=0;w<live_words;++w) {
        uint32_t bits=seen[w];
        while(bits) {
            chosen[used++]=w*32+__builtin_ctz(bits);
            bits&=bits-1;
            if (used==32) flush();
        }
    }
#endif
    if(used) flush();
    if(total<get_compile_time_arg_val(BUILD_CT_MINIMUM)) error|=128;
    meta[0]=error ? 0 : total; meta[1]=error; meta[2]=n; meta[3]=total;
#if SKV4_CODEGEN_BY_SHARD
    for(uint32_t s=0;s<SHARDS;++s) meta[4+s]=lengths[s];
#endif
    noc_async_write(base,next_counts.get_noc_addr(kv),64);
    noc_async_write_barrier();
"""
