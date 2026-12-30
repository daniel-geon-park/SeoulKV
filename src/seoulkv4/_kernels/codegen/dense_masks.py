"""Fine's rank-balanced reader for the Coarse nibble directory."""

# Worker cuts use survivor ranks, not fixed centroid ranges. Adjacent workers
# may read the same boundary block but never issue residuals for the same rank.
ENUMERATE = r"""
    if (LIVE) {
        const uint32_t blocks = directory[1];
        const uint32_t tag_start = directory[3];
        const auto block = directory + 16;
        auto locate = [&](uint32_t rank) {
            uint32_t lo = 0, hi = blocks;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                if (block[2 * mid + 1] <= rank) lo = mid + 1;
                else hi = mid;
            }
            return lo;
        };
        const uint32_t left = locate(FIRST);
        const uint32_t right = locate(FIRST + LIVE - 1) + 1;
        const uint32_t begin = block[2 * left];
        const uint32_t end = right < blocks ? block[2 * right] : (directory[2] + 31) & ~31u;
        uint32_t skip = FIRST - (left ? block[2 * left - 1] : 0);
        const uint32_t mask_data = directory_addr + SKV4_DIRECTORY_WORDS * 4;
        // Both ends are multiples of 32 centroids (16-byte NoC alignment).
        for (uint32_t copied = 0; copied < (end - begin) / 2;) {
            const uint32_t offset = SKV4_DIRECTORY_WORDS * 4 + begin / 2 + copied;
            const uint32_t room = 4096 - offset % 4096;
            const uint32_t left_bytes = (end - begin) / 2 - copied;
            const uint32_t bytes = left_bytes < room ? left_bytes : room;
            noc_async_read(ids.get_noc_addr(offset / 4096) + offset % 4096,
                           mask_data + copied, bytes);
            copied += bytes;
        }
        noc_async_read_barrier();
        const auto words = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(mask_data);
        uint32_t word = 0;
        uint32_t index = 0;
        // Skip whole words on the first partial block. Threshold ties are
        // already resolved by Coarse, so only a nonzero nibble matters.
        auto count_tags = [](uint32_t value) {
            const uint32_t bits = (((value & 0x77777777u) + 0x77777777u) | value) & 0x88888888u;
            return uint32_t(__builtin_popcount(bits));
        };
        // With at least 32 survivors to skip, at least four complete words
        // remain. Read them together and count their live nibbles in parallel.
        while (skip >= 32) {
            const uint32_t a = words[index], b = words[index+1];
            const uint32_t c = words[index+2], d = words[index+3];
            index += 4;
            skip -= count_tags(a) + count_tags(b) + count_tags(c) + count_tags(d);
        }
        while (skip) {
            word = words[index++];
            const uint32_t n = count_tags(word);
            if (n <= skip) {
                skip -= n;
                word = 0;
            } else {
                for (; skip; --skip) word &= ~(15u << (__builtin_ctz(word) & ~3u));
                break;
            }
        }
        auto next_tag = [&]() {
            while (!word) word = words[index++];
            const uint32_t shift = __builtin_ctz(word) & ~3u;
            const uint32_t key = begin + (index - 1) * 8 + shift / 4;
            const uint32_t tag = key | ((word >> shift) << 28);
            word &= ~(15u << shift);
            return tag;
        };

        uint32_t issued = 0;
#if SKV4_CODEGEN_DUAL_RISC
        // Start the first GDDR tile as soon as IDs are available. BRISC can
        // fetch the upper plane while NCRISC walks the rest of the masks.
        cb_reserve_back(SKV4_CB_PACKED_KEY_PLANES, 1);
        const uint32_t first_tile = get_write_ptr(SKV4_CB_PACKED_KEY_PLANES);
        const uint32_t first_live = LIVE < 32 ? LIVE : 32;
        if (first_live < 32) {
            static_assert(4096 % MEM_ZEROS_SIZE == 0);
            for (uint32_t i = 0; i < 4096; i += MEM_ZEROS_SIZE)
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), first_tile+i, MEM_ZEROS_SIZE);
            noc_async_read_barrier();
        }
        for (; issued < first_live; ++issued) {
            const uint32_t tag = next_tag();
            selected[issued] = tag;
            const uint32_t key = tag & 0x0fffffffu;
            gather.issue(lower, key, issued);
        }
        cb_reserve_back(SKV4_CB_UPPER_JOB, 1);
        auto job = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_UPPER_JOB));
        job[0] = first_tile;
        job[1] = 0;
        job[2] = first_live;
        __sync_synchronize();
        cb_push_back(SKV4_CB_UPPER_JOB, 1);
#endif
        for (; issued < LIVE; ++issued) selected[issued] = next_tag();
        for (; issued < LOCAL_PADDED; ++issued) selected[issued] = 0;

        // The union owners remap winning ranks at the end of Fine.
        // Publish once, in page-sized bursts, before releasing the scorer.
        __sync_synchronize();
        for (uint32_t copied = 0; copied < LOCAL_PADDED * 4;) {
            const uint32_t offset = (tag_start + FIRST) * 4 + copied;
            const uint32_t room = 4096 - offset % 4096;
            const uint32_t bytes = LOCAL_PADDED * 4 - copied < room ? LOCAL_PADDED * 4 - copied : room;
            noc_async_write(ip + copied,
                ids.get_noc_addr(offset / 4096) + offset % 4096, bytes);
            copied += bytes;
        }
    }
"""
