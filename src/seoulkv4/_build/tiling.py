"""Row-major BF16 to 32-by-32 operand tiles, shared by both Lloyd levels."""

TILE_OPERANDS = r"""
constexpr uint32_t row_bytes = 512, tile_bytes = 2048, tiles_per_block = 8;
const auto src = TensorAccessor(rows_args, get_arg_val<uint32_t>(BUILD_RT_SRC), row_bytes);
const auto dst = TensorAccessor(tiles_args, get_arg_val<uint32_t>(BUILD_RT_DST), tile_bytes);
const uint32_t n = get_arg_val<uint32_t>(BUILD_RT_ROWS_COUNT);
const uint32_t base = get_write_ptr(BUILD_SCRATCH), packed = base + 32*row_bytes;
auto input = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
auto output = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(packed);
for (uint32_t b = get_arg_val<uint32_t>(BUILD_RT_FIRST); b < get_arg_val<uint32_t>(BUILD_RT_LAST); ++b) {
    const uint32_t valid = n-b*32 < 32 ? n-b*32 : 32;
    for (uint32_t r = 0; r < valid; ++r)
        noc_async_read(get_noc_addr(b*32+r, src), base+r*row_bytes, row_bytes);
    noc_async_read_barrier();
    for (uint32_t r = valid; r < 32; ++r)
        for (uint32_t w = 0; w < 128; ++w) input[r*128+w] = 0;
    for (uint32_t t = 0; t < tiles_per_block; ++t) {
        for (uint32_t face = 0; face < 4; ++face) {
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t from = (face/2*16+r)*128+t*16+face%2*8;
                const uint32_t to = t*512+face*128+r*8;
                for (uint32_t w = 0; w < 8; ++w) output[to+w] = input[from+w];
            }
        }
        noc_async_write(packed+t*tile_bytes, get_noc_addr(b*tiles_per_block+t, dst), tile_bytes);
    }
    noc_async_write_barrier();
}
"""
