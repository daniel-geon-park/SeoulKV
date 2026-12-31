"""Blackhole row-major residual input for the fused refinement scorer."""

# GDDR reads need matching low six address bits. For a mismatch, stage the
# complete aligned line(s) and copy only live bytes to the densely packed CB.
RESIDUAL_ROWS = r"""
template<uint32_t BYTES, bool PAIRED = false, uint32_t SCRATCH = 0>
struct ResidualRows {
    static_assert(BYTES == 32 || BYTES == 48 || BYTES == 64 || BYTES == 96 || BYTES == 128);
    static_assert(BYTES <= 64 || !PAIRED);

    // One plane in [middle0, upper0, middle1, upper1] or plain low rows.
    static constexpr uint32_t offset_of(uint32_t row) {
        return (row + (PAIRED ? row / 16 * 16 : 0)) * BYTES;
    }
    uint32_t source[32];

    inline void issue(uint64_t addr, uint32_t row, uint32_t plane) {
        const uint32_t dst = plane + offset_of(row);
        if constexpr (BYTES % 64 == 0) {
            noc_async_read(addr, dst, BYTES);
        } else {
            const uint32_t offset = uint32_t(addr) & 63u;
            if (offset == (dst & 63u)) {
                source[row] = 0;
                noc_async_read(addr, dst, BYTES);
            } else {
                const uint32_t base = get_write_ptr(SKV4_CB_ROW_SCRATCH) + SCRATCH + row * 128;
                source[row] = base + offset;
                noc_async_read(addr - offset, base, (offset + BYTES + 63u) & ~63u);
            }
        }
    }

    inline void finish(uint32_t base, uint32_t rows) {
        if constexpr (BYTES % 64 != 0) {
            noc_async_read_one_packet_set_state(
                get_noc_addr(get_write_ptr(SKV4_CB_ROW_SCRATCH)), BYTES);
            if constexpr (PAIRED) {
                // Make the face stride constant. Only the last partial tile
                // needs to invalidate entries left over from the previous one.
                for (uint32_t i = rows; i < 32; ++i) source[i] = 0;
                for (uint32_t face = 0; face < 2; ++face) {
                    const uint32_t dst = base + offset_of(16 * face);
                    #pragma GCC unroll 16
                    for (uint32_t j = 0; j < 16; ++j) {
                        const uint32_t src = source[16 * face + j];
                        if (src) noc_async_read_one_packet_with_state(src, dst + j * BYTES);
                    }
                }
            } else {
                for (uint32_t i = 0; i < rows; ++i)
                    if (source[i]) noc_async_read_one_packet_with_state(source[i], base + i * BYTES);
            }
            noc_async_read_barrier();
        }
    }
};
"""

DENSE_UNPACK = r"""
// The high nibble uses four faces [middle0, upper0, middle1, upper1].
// Keep the low nibble row-major in L1, one key per 64/96/128-byte row.
template<bool LOW, uint32_t INPUT>
inline void dense_to_dst(uint32_t tile_index) {
    // A full-width pair already matches the regular four-face UNPACK.
    if constexpr (!LOW && SKV4_TILES == 8) {
        copy_tile(INPUT, tile_index, 0);
        return;
    }
#ifdef TRISC_UNPACK
    constexpr uint32_t words = SKV4_DIM / (LOW ? 8 : 16);
    constexpr uint32_t inc_y = (1u << 6) | (1u << 2);
    constexpr uint32_t row = TT_OP_UNPACR(SrcA, inc_y, 0, 0, 0, 1, 0,
                                          p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>(
        words | (words << 16));
    if constexpr (LOW) {
        TTI_SETADCXX(p_setadc::UNP_A, 15, 0);
        // First 16 words of all 32 rows, then the remaining 8 or 16.
        ckernel::ckernel_template rows(words > 16 ? 2 : 1, 32, row);
        if constexpr (words > 16) {
            rows.set_end_ops(TT_OP_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b0010),
                             TT_OP_SETADCXX(p_setadc::UNP_A, words - 1, 16));
        }
        rows.program();
    } else {
        TTI_SETADCXX(p_setadc::UNP_A, words - 1, 0);
        ckernel::ckernel_template rows(4, 16, row);
        rows.program();
    }
    TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b1010);
#endif
    copy_tile(INPUT, tile_index, 0);
#ifdef TRISC_UNPACK
    TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b1010);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_unpack::FACE_DIM_16x16, p_cfg::WRCFG_32b,
              THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32);
    TTI_SETADCXX(p_setadc::UNP_A, 255, 0);
#endif
}
"""

LOW_NIBBLE = r"""
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Same low-nibble fields as union_expand<false>, with column-major
// face addresses in Dst. The Q permutation and BF16 operand stay fixed.
inline void dense_low() {
#if SKV4_TILES == 8
    // The source faces are column-major. Bring the two off-diagonal
    // faces into output order before reusing Dst0 for the eighth tile.
    #pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        const sfpi::vUInt a = sfpi::dst_reg[8+i].mode<sfpi::DataLayout::U32>();
        const sfpi::vUInt b = sfpi::dst_reg[16+i].mode<sfpi::DataLayout::U32>();
        sfpi::dst_reg[8+i].mode<sfpi::DataLayout::U32>() = b;
        sfpi::dst_reg[16+i].mode<sfpi::DataLayout::U32>() = a;
    }
#endif
    #pragma GCC unroll 2
    for (int fr = 0; fr < 2; ++fr) {
        #pragma GCC unroll 8
        for (int v = 0; v < 8; ++v) {
#if SKV4_TILES == 8
            sfpi::vUInt left = sfpi::dst_reg[fr*16+v].mode<sfpi::DataLayout::U32>();
            sfpi::vUInt right = sfpi::dst_reg[fr*16+8+v].mode<sfpi::DataLayout::U32>();
#else
            sfpi::vUInt left = sfpi::dst_reg[fr*8+v].mode<sfpi::DataLayout::U32>();
#if SKV4_TILES == 4
            sfpi::vUInt right = sfpi::shft(left, -16);
#else
            sfpi::vUInt right = sfpi::dst_reg[16+fr*8+v].mode<sfpi::DataLayout::U32>();
#endif
#if SKV4_TILES == 6
            sfpi::vUInt a = sfpi::shft(left, -24);
            sfpi::vUInt b = a | sfpi::shft(sfpi::shft(right, -24), 16);
            #pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) b = sfpi::subvec_shflror1(b);
            v_if ((sfpi::vConstTileId & 15) >= 8) {
                right = b | sfpi::shft(a, 8);
            } v_endif;
#endif
#endif
            #pragma GCC unroll 8
            for (int t = 0; t < SKV4_TILES; ++t) {
                #pragma GCC unroll 2
                for (int fc = 0; fc < 2; ++fc) {
#if SKV4_CODEGEN_CONSTANT_LEVELS
                    sfpi::dst_reg[((1+t)&7)*32+fr*16+fc*8+v].mode<sfpi::DataLayout::F32>() =
                        shared_level(sfpi::shft(fc ? right : left, 19 - 4*t));
#else
                    sfpi::vUInt bits = sfpi::shft(fc ? right : left, 19 - 4*t)
                                     & 0x00780000u;
                    sfpi::dst_reg[((1+t)&7)*32+fr*16+fc*8+v].mode<sfpi::DataLayout::F32>() =
                        sfpi::as<sfpi::vFloat>(bits | 0x42000000u) - 47.0f;
#endif
                }
            }
        }
    }
}
}
#endif

inline void expand_low() {
    constexpr uint32_t out = SKV4_CB_DECODED_KEYS;
    cb_reserve_back(out, SKV4_TILES);
    tile_regs_acquire();
    dense_to_dst<true, SKV4_CB_PACKED_CANDIDATES>(1);
    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,
        dense_low,0,VectorMode::None));
    tile_regs_commit();
    tile_regs_wait();
    #pragma GCC unroll 8
    for (uint32_t t = 0; t < SKV4_TILES; ++t) pack_tile((1+t)&7u,out);
    tile_regs_release();
    cb_push_back(out, SKV4_TILES);
}
"""
