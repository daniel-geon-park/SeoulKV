"""KV-wide physical prefix and source shard compaction."""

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

# Stage 1.6 preserves the first (query, rank) within each source shard.
FILTER_SHARDS = r"""
    constexpr uint32_t GROUP=get_compile_time_arg_val(BUILD_CT_GROUP);
    constexpr uint32_t K=get_compile_time_arg_val(BUILD_CT_KEEP);
    constexpr uint32_t SHARDS=4;
    const uint32_t kv=get_arg_val<uint32_t>(BUILD_RT_KV);
    const uint32_t h=get_arg_val<uint32_t>(BUILD_RT_LANE);
    constexpr uint32_t CAP=GROUP/2+1;
#if SKV4_CODEGEN_SPLIT
    const uint32_t part_id=get_arg_val<uint32_t>(BUILD_RT_PART);
    const uint32_t paired=get_arg_val<uint32_t>(BUILD_RT_SLICES)-1;
    const uint32_t first=part_id ? h/2 : 0, last=paired && !part_id ? h/2 : h;
#else
    const uint32_t first=0, last=h;
#endif
    const uint32_t middle=(first+last+1)/2;
    // Both RISCs initialize only the positions used by this head.
    // The writer also partitions the survivors and issues the output.
#if BUILD_SCRATCH == 0
    cb_reserve_back(0,1);
    const uint32_t begin=first, heads=middle-begin;
#else
    const uint32_t begin=middle, heads=last-begin;
#endif
    const uint32_t base=get_write_ptr(BUILD_SCRATCH);
    using Words=volatile tt_l1_ptr uint32_t*;
    const uint32_t src=base+64, dst=src+CAP*K*4;
    auto meta=reinterpret_cast<Words>(base);
    auto order=reinterpret_cast<Words>(src);
    auto own=order+heads*K;
    auto seen=reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst+SHARDS*K*4);
    noc_async_read(counts.get_noc_addr(kv),base,64);
    noc_async_read(frontier.get_noc_addr(kv*GROUP+h),src+heads*K*4,K*4);
    noc_async_read_barrier();
    // Initialize our own positions while the preceding packets arrive.
    for(uint32_t i=0;i<heads;++i)
        noc_async_read(frontier.get_noc_addr(kv*GROUP+begin+i),src+i*K*4,K*4);
    const uint32_t n=meta[0], live=n<K ? n : K;
    uint32_t error=meta[1];
    // Only our own valid positions are queried. Initialize those bytes,
    // then mark every position belonging to any earlier Q in this KV.
    const auto init=[&](uint32_t pos){
        if(pos<n) seen[pos]=0;
        else error|=32;
    };
    uint32_t cursor=0;
    for(;cursor+8<=live;cursor+=8) {
        uint32_t ids[8];
        #pragma GCC unroll 8
        for(uint32_t j=0;j<8;++j) ids[j]=own[cursor+j];
        #pragma GCC unroll 8
        for(uint32_t j=0;j<8;++j) init(ids[j]);
    }
    for(;cursor<live;++cursor) init(own[cursor]);
    noc_async_read_barrier();
    // Padding 0xffffffff maps outside the live range. Every actual
    // position is checked at its source before PACK_SHARDS can use it.
    constexpr uint32_t MARKS=get_compile_time_arg_val(BUILD_CT_MARKS);
    static_assert((MARKS & (MARKS-1))==0 && K%8==0);
    for(uint32_t i=0;i<heads*K;i+=8) {
        uint32_t indices[8];
        #pragma GCC unroll 8
        for(uint32_t j=0;j<8;++j) indices[j]=order[i+j];
        #pragma GCC unroll 8
        for(uint32_t j=0;j<8;++j) seen[indices[j]&(MARKS-1)]=1;
    }
#if BUILD_SCRATCH == 0
    meta[1]=error;
    cb_push_back(0,1);
#else
    cb_wait_front(0,1);
    const uint32_t other=get_read_ptr(0);
    const auto previous=reinterpret_cast<volatile tt_l1_ptr uint8_t*>(other+64+(CAP+SHARDS)*K*4);
    error|=reinterpret_cast<Words>(other)[1];
#if SKV4_CODEGEN_SPLIT
    // Every worker has the same scratch base. A helper publishes one
    // byte per original rank followed by a signal after the write barrier.
    const uint32_t message=dst+SHARDS*K*4+MARKS;
    auto flags=reinterpret_cast<volatile tt_l1_ptr uint8_t*>(message+64);
    if(part_id) {
        *reinterpret_cast<Words>(message)=error;
        if(!error) {
            uint32_t i=0;
            for(;i+8<=live;i+=8) {
                uint32_t indices[8];
                #pragma GCC unroll 8
                for(uint32_t j=0;j<8;++j) indices[j]=own[i+j];
                #pragma GCC unroll 8
                for(uint32_t j=0;j<8;++j) flags[i+j]=seen[indices[j]]|previous[indices[j]];
            }
            for(;i<live;++i) flags[i]=seen[own[i]]|previous[own[i]];
        }
        __sync_synchronize();
        const uint32_t x=get_arg_val<uint32_t>(BUILD_RT_X), y=get_arg_val<uint32_t>(BUILD_RT_Y);
        noc_async_write(message,get_noc_addr(x,y,message),K+64);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x,y,get_semaphore(SKV4_SEM_FILTER_READY)),1);
        cb_pop_front(0,1);
        return;
    }
    if(paired) {
        noc_semaphore_wait(reinterpret_cast<Words>(get_semaphore(SKV4_SEM_FILTER_READY)),1);
        __sync_synchronize();
        error|=*reinterpret_cast<Words>(message);
    }
#endif
    auto chosen=reinterpret_cast<Words>(dst);
    uint32_t lengths[SHARDS]={};
    const uint32_t a=(n+3)/4, b=(n/4)*2+(n%4<2 ? n%4 : 2), c=n-n/4;
    if(!error) for(uint32_t i=0;i<live;++i) {
        const uint32_t pos=own[i];
#if SKV4_CODEGEN_SPLIT
        if(paired && flags[i]) continue;
#endif
        if(seen[pos]|previous[pos]) continue;
        seen[pos]=1;
        const uint32_t s=(pos>=a)+(pos>=b)+(pos>=c);
        chosen[s*K+lengths[s]++]=pos;
    }
    cb_pop_front(0,1);
    const uint32_t part=kv*GROUP+h;
    for(uint32_t s=0;s<SHARDS;++s) {
        meta[4+s]=lengths[s];
        if(lengths[s])
            noc_async_write(dst+s*K*4,pieces.get_noc_addr(part*SHARDS+s),((lengths[s]+15)/16)*64);
    }
    meta[1]=error;
    noc_async_write(base,parts.get_noc_addr(part),64);
    noc_async_write_barrier();
#endif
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
