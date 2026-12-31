"""Bounded metadata batches. A posting is owned by its first selected CID."""

INGEST = r"""
    constexpr uint32_t BLOCKS = get_compile_time_arg_val(BUILD_CT_BLOCKS);
    constexpr uint32_t SLOTS = get_compile_time_arg_val(BUILD_CT_SLOTS);
    constexpr uint32_t STRIDE = get_compile_time_arg_val(BUILD_CT_STRIDE);
    constexpr uint32_t CAP = get_compile_time_arg_val(BUILD_CT_CAPACITY);
    constexpr uint32_t ROWS = get_compile_time_arg_val(BUILD_CT_ROWS);
    constexpr uint32_t PAGE = get_compile_time_arg_val(BUILD_CT_PAGE);
    constexpr uint32_t MINIMUM = get_compile_time_arg_val(BUILD_CT_MINIMUM);
    const uint32_t kv = get_arg_val<uint32_t>(BUILD_RT_KV);
    const uint32_t nc = get_arg_val<uint32_t>(BUILD_RT_NC);
    const uint32_t lo = get_arg_val<uint32_t>(BUILD_RT_LO);
    const uint32_t hi = get_arg_val<uint32_t>(BUILD_RT_HI);
    const uint32_t nf = get_arg_val<uint32_t>(BUILD_RT_FINE_PAGES);
    const uint32_t nr = get_arg_val<uint32_t>(BUILD_RT_RECORD_PAGES);
    const uint32_t base = get_write_ptr(BUILD_SCRATCH);
    using Words = volatile tt_l1_ptr uint32_t*;
    auto meta = reinterpret_cast<Words>(base);
    noc_async_read(counts.get_noc_addr(kv), base, 64);
    const uint32_t bitmap_addr = base + 128;
    auto bitmap = reinterpret_cast<Words>(bitmap_addr);
    const uint32_t words = (nc+31)/32;
    const uint32_t tmp = bitmap_addr + 8192;
    auto packet = reinterpret_cast<Words>(tmp);
    for (uint32_t i = 0; i < words; ++i) bitmap[i] = 0;
    noc_async_read_barrier();
    // No later submission may hide an earlier failure in the queue.
    uint32_t error = meta[1];
    for (uint32_t block=0; block<BLOCKS; ++block) {
        const uint32_t tile = kv*BLOCKS + block;
        const auto status = TensorAccessor(errors0_args,
            get_arg_val<uint32_t>(BUILD_RT_ERRORS0 + tile/SLOTS), 64);
        const auto list = TensorAccessor(fine0_args,
            get_arg_val<uint32_t>(BUILD_RT_FINE0 + block), 64);
        noc_async_read(status.get_noc_addr(tile % SLOTS), base+64, 64);
        // P <= 512 and four rows per tile, plus one 64-byte header.
        for (uint32_t i=0; i<nf; ++i)
            noc_async_read(list.get_noc_addr(i), tmp + i*64, 64);
        noc_async_read_barrier();
        error |= meta[17];
        const uint32_t n = packet[0];
        if (packet[1] || n > (nf-1)*16) { error |= 1; continue; }
        for (uint32_t i=0; i<n; ++i) {
            const uint32_t cid=packet[16+i];
            if (cid >= nc) { error |= 2; continue; }
            bitmap[cid>>5] |= 1u << (cid&31u);
        }
    }

    constexpr uint32_t BATCH=32;
    const uint32_t dp = tmp + 129*64, rp = dp + BATCH*64;
    const uint32_t op = rp + BATCH*512;
    static_assert(128+8192+129*64+BATCH*(64+512)+ROWS*4 <= 65536);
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
                if (mate<c && (bitmap[mate>>5] & (1u<<(mate&31u)))) continue;
                if (n<CAP) {
                    out[n%ROWS]=token;
                    if ((n+1)%ROWS==0) {
                        noc_async_write(op,ids.get_noc_addr(kv*STRIDE+n/ROWS),ROWS*4);
                        noc_async_write_barrier();
                    }
                }
                ++n;
            }
        }
    };
    for (uint32_t w=0;w<words && !error;++w) {
        uint32_t word=bitmap[w];
        while(word) {
            const uint32_t c=w*32+__builtin_ctz(word);
            word &= word-1;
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
    if (n<MINIMUM || n>CAP) error |= 16;
    if (!error && n%ROWS) {
        for (uint32_t i=n%ROWS;i<ROWS;++i) out[i]=0xffffffffu;
        noc_async_write(op,ids.get_noc_addr(kv*STRIDE+n/ROWS),ROWS*4);
        noc_async_write_barrier();
    }
    meta[0]=error ? 0 : n; meta[1]=error; meta[2]=clusters; meta[3]=n;
    noc_async_write(base, counts.get_noc_addr(kv),64);
    noc_async_write_barrier();
"""
