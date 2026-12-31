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
    for(uint32_t i=0;i<nf;++i) noc_async_read(list.get_noc_addr(i),tmp+i*64,64);
    for(uint32_t w=0;w<(nc+31)/32;++w) bitmap[w]=0;
    noc_async_read_barrier();
    const uint32_t n=packet[0];
    uint32_t error=meta[1];
    if(packet[1] || n>(nf-1)*16) error|=1;
    else for(uint32_t i=0;i<n;++i) {
        const uint32_t cid=packet[16+i];
        if(cid>=nc) { error|=2; continue; }
        bitmap[cid>>5]|=1u<<(cid&31u);
    }
    meta[1]=error;
    noc_async_write(base,masks.get_noc_addr(tile),BYTES);
    noc_async_write_barrier();
"""


# A directory page owns 512 adjacent centroids, then its count and status.
# A posting worker still needs the entire KV mask for nonlocal mate tests.
DIRECTORY = r"""
    constexpr uint32_t BLOCKS=get_compile_time_arg_val(BUILD_CT_BLOCKS);
    constexpr uint32_t PAGES=get_compile_time_arg_val(BUILD_CT_DIRECTORY_PAGES);
    constexpr uint32_t WORKERS=get_compile_time_arg_val(BUILD_CT_WORKERS);
    const uint32_t kv=get_arg_val<uint32_t>(BUILD_RT_KV);
    const uint32_t nc=get_arg_val<uint32_t>(BUILD_RT_NC);
    const uint32_t lane=get_arg_val<uint32_t>(BUILD_RT_LANE);
    const uint32_t base=get_write_ptr(BUILD_SCRATCH);
    const uint32_t input=base+BLOCKS*64, data=input+BLOCKS*64;
    using Words=volatile tt_l1_ptr uint32_t*;
    auto status=reinterpret_cast<Words>(base);
    auto masks_in=reinterpret_cast<Words>(input);
    auto result=reinterpret_cast<Words>(data);
    for(uint32_t b=0;b<BLOCKS;++b)
        noc_async_read(masks.get_noc_addr(kv*BLOCKS+b),base+b*64,64);
    noc_async_read_barrier();
    uint32_t error=0;
    for(uint32_t b=0;b<BLOCKS;++b) error|=status[b*16+1];
    for(uint32_t page=lane;page<(nc+511)/512;page+=WORKERS) {
        for(uint32_t b=0;b<BLOCKS;++b)
            noc_async_read(masks.get_noc_addr(kv*BLOCKS+b)+(page+1)*64,input+b*64,64);
        noc_async_read_barrier();
        uint32_t count=0;
        for(uint32_t w=0;w<16;++w) {
            uint32_t bits=0;
            if(page*512+w*32<nc) {
                #pragma GCC unroll 16
                for(uint32_t b=0;b<BLOCKS;++b) bits|=masks_in[b*16+w];
            }
            result[w]=bits;
            const uint32_t pairs=bits-((bits>>1)&0x55555555u);
            const uint32_t fours=(pairs&0x33333333u)+((pairs>>2)&0x33333333u);
            const uint32_t bytes=(fours+(fours>>4))&0x0f0f0f0fu;
            count+=(bytes*0x01010101u)>>24;
        }
        result[16]=count;
        result[17]=error;
        noc_async_write(data,directory.get_noc_addr(kv*PAGES+page),128);
        noc_async_write_barrier();
    }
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
    const uint32_t part=kv*WORKERS+worker;
    const uint32_t nc = get_arg_val<uint32_t>(BUILD_RT_NC);
    const uint32_t lo = get_arg_val<uint32_t>(BUILD_RT_LO);
    const uint32_t hi = get_arg_val<uint32_t>(BUILD_RT_HI);
    const uint32_t nr = get_arg_val<uint32_t>(BUILD_RT_RECORD_PAGES);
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
    static_assert(128+16384+BATCH*(64+512)+ROWS*4 <= 65536);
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
                if (n<CAP) {
                    out[n%ROWS]=token;
                    if ((n+1)%ROWS==0) {
                        noc_async_write(op,pieces.get_noc_addr(part*STRIDE+n/ROWS),ROWS*4);
                        noc_async_write_barrier();
                    }
                }
                ++n;
            }
        }
    };
    const uint32_t first=selected*worker/WORKERS, end=selected*(worker+1)/WORKERS;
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
    if (!error && n%ROWS) {
        for (uint32_t i=n%ROWS;i<ROWS;++i) out[i]=0xffffffffu;
        noc_async_write(op,pieces.get_noc_addr(part*STRIDE+n/ROWS),ROWS*4);
        noc_async_write_barrier();
    }
    meta[0]=error ? 0 : n; meta[1]=error; meta[2]=clusters; meta[3]=n;
    noc_async_write(base, parts.get_noc_addr(part),64);
    noc_async_write_barrier();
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
    const uint32_t src=base+64+WORKERS*64, dst=src+128;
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
        clusters+=meta[i*16+2];
    }
    if(n<MINIMUM) error|=get_compile_time_arg_val(BUILD_CT_TOO_FEW);
    if(n>CAP) error|=get_compile_time_arg_val(BUILD_CT_TOO_MANY);
    if(!error) {
        const uint32_t total=(n+31)/32;
        const uint32_t first=total*lane/WORKERS, end=total*(lane+1)/WORKERS;
        uint32_t part=0, start=0, limit=meta[0];
        for(uint32_t page=first;page<end;++page) {
            uint32_t pos=page*32, used=0;
            while(used<32 && pos<n) {
                while(pos>=limit && part+1<WORKERS) {
                    start=limit;
                    ++part;
                    limit+=meta[part*16];
                }
                const uint32_t row=pos-start;
                noc_async_read(pieces.get_noc_addr((kv*WORKERS+part)*PART_PAGES+row/32),src,128);
                noc_async_read_barrier();
                uint32_t count=32-(row&31);
                if(count>limit-pos) count=limit-pos;
                if(count>32-used) count=32-used;
                for(uint32_t i=0;i<count;++i) output[used+i]=input[(row&31)+i];
                pos+=count;
                used+=count;
            }
            for(uint32_t i=used;i<32;++i) output[i]=0xffffffffu;
            noc_async_write(dst,ids.get_noc_addr(kv*STRIDE+page),128);
            noc_async_write_barrier();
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
