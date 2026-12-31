"""Bounded metadata batches. A posting is owned by its first selected CID."""

TILE_MASK = r"""
    constexpr uint32_t BYTES=get_compile_time_arg_val(BUILD_CT_MASK_BYTES);
    const uint32_t tile=get_arg_val<uint32_t>(BUILD_RT_TILE);
    const uint32_t slot=get_arg_val<uint32_t>(BUILD_RT_SLOT);
    const uint32_t nc=get_arg_val<uint32_t>(BUILD_RT_NC);
    const uint32_t nf=get_arg_val<uint32_t>(BUILD_RT_FINE_PAGES);
    const auto list=TensorAccessor(fine_args,get_arg_val<uint32_t>(BUILD_RT_SOURCE),64);
    const auto status=TensorAccessor(errors_args,get_arg_val<uint32_t>(BUILD_RT_CHECK),64);
    const uint32_t base=get_write_ptr(BUILD_SCRATCH), tmp=base+BYTES;
    using Words=volatile tt_l1_ptr uint32_t*;
    auto meta=reinterpret_cast<Words>(base);
    auto packet=reinterpret_cast<Words>(tmp);
    auto bitmap=meta+16;
    noc_async_read(status.get_noc_addr(slot),base,64);
    constexpr uint32_t SLICES=get_compile_time_arg_val(BUILD_CT_SLICES);
    const uint32_t slice=tile%SLICES;
    const uint32_t first=(nf-1)*slice/SLICES, last=(nf-1)*(slice+1)/SLICES;
    noc_async_read(list.get_noc_addr(0),tmp,64);
    for(uint32_t i=first;i<last;++i)
        noc_async_read(list.get_noc_addr(i+1),tmp+(i-first+1)*64,64);
    // Clear complete destination pages, including the last partial word.
    // These reads can overlap the incoming Fine lists and query status.
    for(uint32_t off=64;off<BYTES;off+=MEM_ZEROS_SIZE) {
        const uint32_t span=BYTES-off<MEM_ZEROS_SIZE ? BYTES-off : MEM_ZEROS_SIZE;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE),base+off,span);
    }
    noc_async_read_barrier();
    const uint32_t total=packet[0];
    uint32_t error=meta[1];
    if(packet[1] || total>(nf-1)*16) error|=1;
    else if(total>first*16) {
        const uint32_t n=(total<last*16 ? total : last*16)-first*16;
        auto mark=[&](uint32_t cid) {
            if(cid>=nc) { error|=2; return; }
            bitmap[cid>>5]|=1u<<(cid&31u);
        };
        uint32_t i=0;
        for(;i+8<=n;i+=8) {
            uint32_t ids[8];
            #pragma GCC unroll 8
            for(uint32_t j=0;j<8;++j) ids[j]=packet[16+i+j];
            #pragma GCC unroll 8
            for(uint32_t j=0;j<8;++j) mark(ids[j]);
        }
        for(;i<n;++i) mark(packet[16+i]);
    }
    meta[1]=error;
    noc_async_write(base,masks.get_noc_addr(tile),BYTES);
    noc_async_write_barrier();
"""


# A directory page owns 512 adjacent centroids, then its count and status.
# A posting worker still needs the entire KV mask for nonlocal mate tests.
DIRECTORY = r"""
    constexpr uint32_t BLOCKS=get_compile_time_arg_val(BUILD_CT_BLOCKS);
#if BUILD_SCRATCH == 1
    constexpr uint32_t PAGES=get_compile_time_arg_val(BUILD_CT_DIRECTORY_PAGES);
#endif
    constexpr uint32_t WORKERS=get_compile_time_arg_val(BUILD_CT_WORKERS);
    const uint32_t kv=get_arg_val<uint32_t>(BUILD_RT_KV);
    const uint32_t nc=get_arg_val<uint32_t>(BUILD_RT_NC);
    const uint32_t lane=get_arg_val<uint32_t>(BUILD_RT_LANE);
    const uint32_t base=get_write_ptr(BUILD_SCRATCH);
    static_assert(BLOCKS%2==0);
    constexpr uint32_t HALF=BLOCKS/2;
    const uint32_t input=base+BLOCKS*64, data=input+HALF*64;
    using Words=volatile tt_l1_ptr uint32_t*;
    auto masks_in=reinterpret_cast<Words>(input);
    // Every posting worker checks every live directory page. Spread
    // the validation words over the first pages, exactly once in total.
    const uint32_t live=(nc+511)/512;
    if(lane>=live) return;
#if BUILD_SCRATCH == 0
    cb_reserve_back(0,1);
#else
    auto status=reinterpret_cast<Words>(base);
    const uint32_t readers=live<WORKERS ? live : WORKERS;
    for(uint32_t b=lane;b<BLOCKS;b+=readers)
        noc_async_read(masks.get_noc_addr(kv*BLOCKS+b),base+b*64,64);
#endif
    // Both NoCs reduce a disjoint half of the Q masks. One local CB
    // handoff covers even codebooks with several pages owned by a lane.
    for(uint32_t page=lane;page<live;page+=WORKERS) {
        const uint32_t start=kv*BLOCKS+BUILD_SCRATCH*HALF;
        for(uint32_t b=0;b<HALF;++b)
            noc_async_read(masks.get_noc_addr(start+b)+(page+1)*64,input+b*64,64);
        noc_async_read_barrier();
        auto result=reinterpret_cast<Words>(data+(page/WORKERS)*128);
        for(uint32_t w=0;w<16;++w) {
            uint32_t bits=0;
            #pragma GCC unroll 16
            for(uint32_t b=0;b<HALF;++b) bits|=masks_in[b*16+w];
            result[w]=bits;
        }
    }
#if BUILD_SCRATCH == 0
    cb_push_back(0,1);
#else
    cb_wait_front(0,1);
    const uint32_t other=get_read_ptr(0)+(data-base);
    for(uint32_t page=lane;page<live;page+=WORKERS) {
        const uint32_t offset=page/WORKERS*128;
        auto first=reinterpret_cast<Words>(other+offset);
        auto result=reinterpret_cast<Words>(data+offset);
        uint32_t error=0, count=0;
        if(page==lane)
            for(uint32_t b=lane;b<BLOCKS;b+=readers) error|=status[b*16+1];
        for(uint32_t w=0;w<16;++w) {
            const uint32_t bits=page*512+w*32<nc ? (first[w]|result[w]) : 0;
            result[w]=bits;
            const uint32_t pairs=bits-((bits>>1)&0x55555555u);
            const uint32_t fours=(pairs&0x33333333u)+((pairs>>2)&0x33333333u);
            const uint32_t bytes=(fours+(fours>>4))&0x0f0f0f0fu;
            count+=(bytes*0x01010101u)>>24;
        }
        result[16]=count;
        result[17]=error;
        noc_async_write(data+offset,directory.get_noc_addr(kv*PAGES+page),128);
    }
    noc_async_write_barrier();
    cb_pop_front(0,1);
#endif
"""


INGEST = r"""
    constexpr uint32_t PAGES=get_compile_time_arg_val(BUILD_CT_DIRECTORY_PAGES);
    constexpr uint32_t STRIDE = get_compile_time_arg_val(BUILD_CT_STRIDE);
    constexpr uint32_t CAP = get_compile_time_arg_val(BUILD_CT_CAPACITY);
    constexpr uint32_t ROWS = get_compile_time_arg_val(BUILD_CT_ROWS);
    constexpr uint32_t PAGE = get_compile_time_arg_val(BUILD_CT_PAGE);
    constexpr uint32_t WORKERS = get_compile_time_arg_val(BUILD_CT_WORKERS);
    const uint32_t kv = get_arg_val<uint32_t>(BUILD_RT_KV);
    const uint32_t worker=get_arg_val<uint32_t>(BUILD_RT_LANE);
    [[maybe_unused]] const uint32_t part=kv*WORKERS+worker;
    const uint32_t nc = get_arg_val<uint32_t>(BUILD_RT_NC);
    const uint32_t lo = get_arg_val<uint32_t>(BUILD_RT_LO);
    const uint32_t hi = get_arg_val<uint32_t>(BUILD_RT_HI);
    const uint32_t nr = get_arg_val<uint32_t>(BUILD_RT_RECORD_PAGES);
#if BUILD_SCRATCH == 0
    cb_reserve_back(0,1);
#endif
    const uint32_t base = get_write_ptr(BUILD_SCRATCH);
    using Words = volatile tt_l1_ptr uint32_t*;
    auto meta = reinterpret_cast<Words>(base);
    noc_async_read(counts.get_noc_addr(kv), base, 64);
    const uint32_t words=(nc+31)/32;
    const uint32_t bitmap_addr=base+128, chunks=(words+15)/16;
    auto bitmap=reinterpret_cast<Words>(bitmap_addr);
    for(uint32_t page=0;page<chunks;++page)
        noc_async_read(directory.get_noc_addr(kv*PAGES+page),bitmap_addr+page*128,128);
    noc_async_read_barrier();
    uint32_t error=meta[1], selected=0;
    for(uint32_t page=0;page<chunks;++page) {
        error|=bitmap[page*32+17];
        selected+=bitmap[page*32+16];
        bitmap[page*32+16]=selected;
    }
    auto limit=[&](uint32_t i){return bitmap[i*32+16];};
    auto mask=[&](uint32_t w){return bitmap[(w/16)*32+w%16];};
    const uint32_t tmp=bitmap_addr+16384;

    constexpr uint32_t BATCH=32;
    const uint32_t dp = tmp, rp = dp + BATCH*64;
    const uint32_t op = rp + BATCH*512;
    static_assert(CAP==STRIDE*ROWS);
    auto desc = reinterpret_cast<Words>(dp);
    auto out = reinterpret_cast<Words>(op);
    uint32_t cid[BATCH];
    uint32_t n=0, clusters=0, fill=0;
    auto flush = [&]() {
        for (uint32_t i=0;i<fill;++i) {
            const uint32_t record = desc[16*i+(cid[i]&15u)];
            const uint32_t length = record&255u;
            if (!length) continue;
            const uint32_t addr=(record>>8)*64, bytes=((length+7)/8)*64;
            if (length>64 || addr/PAGE>=nr || addr%PAGE+bytes>PAGE) {
                error |= 4; continue;
            }
            noc_async_read(records.get_noc_addr(addr/PAGE)+addr%PAGE, rp+i*512, bytes);
        }
        noc_async_read_barrier();
        if (error) return;
        for (uint32_t i=0;i<fill;++i) {
            const uint32_t c=cid[i], length=desc[16*i+(c&15u)]&255u;
            auto items = reinterpret_cast<Words>(rp+i*512);
            for (uint32_t j=0;j<length;++j) {
                const uint32_t token=items[j*2], mate=items[j*2+1];
                if (token<lo || token>=hi || mate==c || (mate>=nc && mate!=0xffffffffu)) {
                    error |= 8; continue;
                }
                if (mate<c && (mask(mate>>5) & (1u<<(mate&31u)))) continue;
                if(n<CAP) out[n]=token;
                ++n;
            }
        }
    };
    const uint32_t begin=selected*worker/WORKERS, stop=selected*(worker+1)/WORKERS;
    const uint32_t mid_rank=(begin+stop)/2;
#if BUILD_SCRATCH == 0
    const uint32_t first=mid_rank, end=stop;
#else
    const uint32_t first=begin, end=mid_rank;
#endif
    uint32_t left=0, right=chunks;
    while(left<right) {
        const uint32_t mid=left+(right-left)/2;
        if(limit(mid)<=first) left=mid+1;
        else right=mid;
    }
    uint32_t rank=left ? limit(left-1) : 0;
    for (uint32_t w=left*16;w<words && rank<end && !error;++w) {
        uint32_t word=mask(w);
        while(word && rank<end) {
            const uint32_t c=w*32+__builtin_ctz(word);
            word &= word-1;
            if(rank++<first) continue;
            cid[fill]=c;
            noc_async_read(descriptors.get_noc_addr(c/16),dp+fill*64,64);
            ++fill; ++clusters;
            if (fill==BATCH) {
                noc_async_read_barrier(); flush(); fill=0;
            }
        }
    }
    noc_async_read_barrier();
    if (fill) flush();
    if (n>CAP || clusters!=end-first) error |= 16;
#if BUILD_SCRATCH == 0
    meta[0]=n; meta[1]=error; meta[2]=clusters;
    cb_push_back(0,1);
#else
    // The reader owns the later half in global CID order.
    cb_wait_front(0,1);
    const uint32_t remote=get_read_ptr(0);
    const auto previous=reinterpret_cast<Words>(remote);
    const auto tail=reinterpret_cast<Words>(remote+op-base);
    const uint32_t count=previous[0];
    clusters+=previous[2]; error|=previous[1];
    if(n+count>CAP) error|=16;
    if(!error) {
        #pragma GCC unroll 8
        for(uint32_t i=0;i<count;++i) out[n+i]=tail[i];
        n+=count;
        for(uint32_t i=n;i%ROWS;++i) out[i]=0xffffffffu;
        for(uint32_t i=0;i<n;i+=ROWS) {
            noc_async_write(op+i*4,pieces.get_noc_addr(part*STRIDE+i/ROWS),ROWS*4);
            if((i/ROWS&127)==127) noc_async_write_barrier();
        }
    }
    cb_pop_front(0,1);
    meta[0]=error ? 0 : n; meta[1]=error; meta[2]=clusters; meta[3]=n;
    noc_async_write(base, parts.get_noc_addr(part),64);
    noc_async_write_barrier();
#endif
"""


COMPACT = r"""
    constexpr uint32_t WORKERS=get_compile_time_arg_val(BUILD_CT_WORKERS);
    constexpr uint32_t CAP=get_compile_time_arg_val(BUILD_CT_CAPACITY);
    constexpr uint32_t MINIMUM=get_compile_time_arg_val(BUILD_CT_MINIMUM);
    constexpr uint32_t STRIDE=get_compile_time_arg_val(BUILD_CT_STRIDE);
    constexpr uint32_t PART_PAGES=get_compile_time_arg_val(BUILD_CT_PART_PAGES);
    const uint32_t kv=get_arg_val<uint32_t>(BUILD_RT_KV);
    const uint32_t lane=get_arg_val<uint32_t>(BUILD_RT_LANE);
    const uint32_t base=get_write_ptr(BUILD_SCRATCH);
    using Words=volatile tt_l1_ptr uint32_t*;
    auto summary=reinterpret_cast<Words>(base);
    auto meta=reinterpret_cast<Words>(base+64);
    constexpr uint32_t PIPE=16;
    const uint32_t src=base+64+WORKERS*64, dst=src+PIPE*128;
    auto input=reinterpret_cast<Words>(src);
    auto output=reinterpret_cast<Words>(dst);
    static_assert(WORKERS>0 && WORKERS<=110);
    for(uint32_t i=0;i<WORKERS;++i)
        noc_async_read(parts.get_noc_addr(kv*WORKERS+i),base+64+i*64,64);
    noc_async_read_barrier();
    uint32_t error=0, n=0, clusters=0;
    for(uint32_t i=0;i<WORKERS;++i) {
        error|=meta[i*16+1];
        n+=meta[i*16];
        meta[i*16]=n;
        clusters+=meta[i*16+2];
    }
    if(n<MINIMUM) error|=get_compile_time_arg_val(BUILD_CT_TOO_FEW);
    if(n>CAP) error|=get_compile_time_arg_val(BUILD_CT_TOO_MANY);
    if(!error) {
        const uint32_t total=(n+31)/32;
        const uint32_t first=total*lane/WORKERS, end=total*(lane+1)/WORKERS;
        // Each worker owns an aligned output interval. Read each source
        // page once for that interval, even when it feeds two outputs.
        const uint32_t stop=n<end*32 ? n : end*32;
        uint32_t pos=first*32, low=0, high=WORKERS;
        while(low<high) {
            const uint32_t mid=(low+high)/2;
            if(meta[mid*16]<=pos) low=mid+1;
            else high=mid;
        }
        uint32_t part=low, page=first, used=0;
        while(pos<stop) {
            // Keep up to a page of carry across bursts. Each burst
            // contributes at most PIPE complete output pages.
            uint32_t ranges[PIPE], reads=0;
            while(pos<stop && reads<PIPE) {
                while(pos>=meta[part*16]) ++part;
                const uint32_t row=pos-(part ? meta[(part-1)*16] : 0);
                const uint32_t limit=meta[part*16];
                uint32_t take=32-(row&31);
                if(take>limit-pos) take=limit-pos;
                if(take>stop-pos) take=stop-pos;
                noc_async_read(pieces.get_noc_addr((kv*WORKERS+part)*PART_PAGES+row/32),
                               src+reads*128,128);
                ranges[reads++]=(row&31)+(take<<5);
                pos+=take;
            }
            noc_async_read_barrier();
            for(uint32_t i=0;i<reads;++i) {
                const uint32_t start=i*32+(ranges[i]&31), count=ranges[i]>>5;
                #pragma GCC unroll 8
                for(uint32_t j=0;j<count;++j) output[used+j]=input[start+j];
                used+=count;
            }
            if(pos==stop) while(used&31) output[used++]=0xffffffffu;
            const uint32_t issued=used/32;
            for(uint32_t i=0;i<issued;++i)
                noc_async_write(dst+i*128,ids.get_noc_addr(kv*STRIDE+page+i),128);
            noc_async_write_barrier();
            used%=32;
            for(uint32_t i=0;i<used;++i) output[i]=output[issued*32+i];
            page+=issued;
        }
    }
    if(!lane) {
        summary[0]=error ? 0 : n;
        summary[1]=error;
        summary[2]=clusters;
        summary[3]=n;
        for(uint32_t i=4;i<16;++i) summary[i]=0;
        noc_async_write(base,counts.get_noc_addr(kv),64);
        noc_async_write_barrier();
    }
"""
