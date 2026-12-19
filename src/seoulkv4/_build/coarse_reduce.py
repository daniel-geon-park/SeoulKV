"""Worker-private centroid partials as sparse membership times BF16 keys."""

from enum import IntEnum

from seoulkv4._kernels.common.cb_layout import cpp_defines


class PartialCB(IntEnum):
    MEMBERS = 2
    KEYS = 3
    SUMS = 4
    PASSES = 5


def buffers(tt, dim=256):
    # Equal-size batches keep ring wrap aligned, including 3+3 at D=192.
    tiles = dim // 32
    batch = tiles // ((tiles + 3) // 4)
    return (
        (PartialCB.MEMBERS, tt.bfloat16, 2048, 4),
        (PartialCB.KEYS, tt.bfloat16, 2048, 4 * batch),
        (PartialCB.SUMS, tt.float32, 4096, batch),
        (PartialCB.PASSES, tt.uint32, 4096, 4),
    )


HEADER = cpp_defines(PartialCB) + """
#define BANKS ((SKV4_TILES + 3) / 4)
#define BANK_WIDTH (SKV4_TILES / BANKS)
"""

DATAFLOW = HEADER + r"""
constexpr uint32_t count = get_compile_time_arg_val(BUILD_CT_COUNT);
constexpr uint32_t start = get_compile_time_arg_val(BUILD_CT_CFIRST);
const uint32_t worker = get_arg_val<uint32_t>(BUILD_RT_WORKER);
const uint32_t first = get_arg_val<uint32_t>(BUILD_RT_FIRST);
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
const uint32_t buf = base + count * 64;
auto cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
constexpr uint32_t membership = SKV4_CB_MEMBERS, in = SKV4_CB_KEYS, out = SKV4_CB_SUMS;
for (uint32_t c = 0; c < count; ++c) cnt[c*16] = 0;
#if COARSE_PACKED_IDS
// One 64-byte page per tile. The first half holds IDs. Build a tag in
// the second half with a group number and a 5-bit collision pass.
const uint32_t tiles = (last+31)/32 - first/32;
auto tags = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(buf);
auto lengths = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + tiles*64);
for (uint32_t t = 0; t < tiles; ++t)
    noc_async_read(get_noc_addr(first/32+t, labels), buf+t*64, 64);
noc_async_read_barrier();
for (uint32_t t = 0; t < tiles; ++t) {
    const uint32_t begin = (first/32+t)*32;
    const uint32_t lo = first > begin ? first-begin : 0;
    const uint32_t hi = last < begin+32 ? last-begin : 32;
    uint8_t repeats[128] = {};
    uint32_t longest[4] = {};
    for (uint32_t r = lo; r < hi; ++r) {
        const uint32_t c = tags[t*64+r];
        const uint32_t pass = repeats[c]++;
        tags[t*64+32+r] = (c / 32) * 32 + pass;
        if (longest[c/32] <= pass) longest[c/32] = pass+1;
        ++cnt[c*16];
    }
    for (uint32_t g = 0; g < 4; ++g) lengths[4*t+g] = longest[g];
}
#else
auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
#endif
for (uint32_t group = 0; group < count; group += 32) {
    // Four FP32 Dst tiles cover 128 coordinates. The two halves use the
    // same membership, but only the first half contributes to row counts.
    for (uint32_t bank = 0; bank < SKV4_TILES; bank += BANK_WIDTH) {
        for (uint32_t b = first/32; b < (last+31)/32; ++b) {
            const uint32_t lo = first > b*32 ? first - b*32 : 0;
            const uint32_t hi = last < b*32+32 ? last - b*32 : 32;
            cb_reserve_back(in, BANK_WIDTH);
#if !COARSE_PACKED_IDS
            for (uint32_t r = lo; r < hi; ++r)
                noc_async_read(get_noc_addr(b*32+r, labels), buf+r*64, 64);
#endif
            for (uint32_t t = 0; t < BANK_WIDTH; ++t)
                noc_async_read(get_noc_addr(b*SKV4_TILES+bank+t, keys), get_write_ptr(in)+t*2048, 2048);
            noc_async_read_barrier();
            // The matrix engine rounds colliding terms within a dot product.
            // Give every center at most one key per pass, in row order.
#if COARSE_PACKED_IDS
            const uint32_t tile = b - first/32;
            const uint32_t passes = lengths[4*tile + group/32];
#else
            uint32_t pass[32], repeats[32] = {}, passes = 0;
            for (uint32_t r = lo; r < hi; ++r) {
                const uint32_t c = ids[r*16] - start - group;
                if (c >= 32) {
                    pass[r] = 32;
                    continue;
                }
                pass[r] = repeats[c]++;
                if (passes < repeats[c]) passes = repeats[c];
                if (bank == 0) ++cnt[(group+c)*16];
            }
#endif
            cb_reserve_back(SKV4_CB_PASSES, 1);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(SKV4_CB_PASSES))[0] = passes;
            cb_push_back(SKV4_CB_PASSES, 1);
            cb_push_back(in, BANK_WIDTH);
            for (uint32_t i = 0; i < passes; ++i) {
                cb_reserve_back(membership, 1);
                const uint32_t mask = get_write_ptr(membership);
                for (uint32_t j = 0; j < 2048; j += MEM_ZEROS_SIZE)
                    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), mask+j, MEM_ZEROS_SIZE);
                noc_async_read_barrier();
                auto a = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(mask);
                for (uint32_t r = lo; r < hi; ++r) {
#if COARSE_PACKED_IDS
                    if (tags[tile*64+32+r] != group+i) continue;
                    const uint32_t c = tags[tile*64+r] & 31u;
#else
                    if (pass[r] != i) continue;
                    const uint32_t c = ids[r*16] - start - group;
#endif
                    a[(c/16*2+r/16)*256 + (c%16)*16 + r%16] = 0x3f80;
                }
                cb_push_back(membership, 1);
            }
        }
        cb_wait_front(out, BANK_WIDTH);
        // Each contiguous FP32 face row is a single 64-byte transfer.
        const uint32_t packed = get_read_ptr(out);
        for (uint32_t t = 0; t < BANK_WIDTH; ++t) {
            for (uint32_t f = 0; f < 4; ++f) {
                const uint32_t off = (bank+t)*128 + (f%2)*64;
                const uint32_t page = worker*count + group + (f/2)*16;
                for (uint32_t r = 0; r < 16; ++r)
                    noc_async_write(packed+t*4096+f*1024+r*64, get_noc_addr(page+r, sums, off), 64);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(out, BANK_WIDTH);
    }
}
for (uint32_t c = 0; c < count; ++c)
    noc_async_write(base+c*64, get_noc_addr(worker*count+c, counts), 64);
noc_async_write_barrier();
"""

COMPUTE = HEADER + r"""
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t a = SKV4_CB_MEMBERS, b = SKV4_CB_KEYS, c = SKV4_CB_SUMS;
    compute_kernel_hw_startup<SrcOrder::Reverse>(a, b, c);
    matmul_init(a, b);
    const uint32_t first = get_arg_val<uint32_t>(BUILD_RT_FIRST);
    const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
    const uint32_t groups = get_arg_val<uint32_t>(BUILD_RT_GROUPS);
    for (uint32_t half = 0; half < groups*BANKS; ++half) {
        cb_reserve_back(c, BANK_WIDTH);
        tile_regs_acquire();
        for (uint32_t i = first/32; i < (last+31)/32; ++i) {
            cb_wait_front(SKV4_CB_PASSES, 1);
            const uint32_t passes = read_tile_value(SKV4_CB_PASSES, 0, 0);
            cb_pop_front(SKV4_CB_PASSES, 1);
            cb_wait_front(b, BANK_WIDTH);
            for (uint32_t j = 0; j < passes; ++j) {
                cb_wait_front(a, 1);
                for (uint32_t t = 0; t < BANK_WIDTH; ++t) matmul_tiles(a, b, 0, t, t);
                cb_pop_front(a, 1);
            }
            cb_pop_front(b, BANK_WIDTH);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < BANK_WIDTH; ++t) pack_tile(t, c);
        tile_regs_release();
        cb_push_back(c, BANK_WIDTH);
    }
}
"""
