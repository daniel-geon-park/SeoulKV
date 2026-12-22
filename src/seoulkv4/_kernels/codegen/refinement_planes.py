"""Blackhole row-major residual input for the fused refinement scorer."""

# GDDR reads need matching low six address bits. For a mismatch, stage the
# complete aligned line(s) and copy only live bytes to the densely packed CB.
RESIDUAL_ROWS = r"""
template<uint32_t BYTES>
struct ResidualRows {
    static_assert(BYTES == 64 || BYTES == 96 || BYTES == 128);
    uint32_t source[32];

    inline void issue(uint64_t addr, uint32_t row, uint32_t dst) {
        if constexpr (BYTES % 64 == 0) {
            noc_async_read(addr, dst, BYTES);
        } else {
            const uint32_t offset = uint32_t(addr) & 63u;
            if (offset == (dst & 63u)) {
                source[row] = 0;
                noc_async_read(addr, dst, BYTES);
            } else {
                const uint32_t base = get_write_ptr(SKV4_CB_ROW_SCRATCH) + row * 128;
                source[row] = base + offset;
                noc_async_read(addr - offset, base, 128);
            }
        }
    }

    inline void finish(uint32_t base, uint32_t rows) {
        if constexpr (BYTES % 64 != 0) {
            noc_async_read_one_packet_set_state(
                get_noc_addr(get_write_ptr(SKV4_CB_ROW_SCRATCH)), BYTES);
            for (uint32_t i = 0; i < rows; ++i)
                if (source[i]) noc_async_read_one_packet_with_state(source[i], base + i * BYTES);
            noc_async_read_barrier();
        }
    }
};
"""

LOW_NIBBLE = r"""
inline void copy_low_rows() {
#ifdef TRISC_UNPACK
    constexpr uint32_t words = SKV4_DIM / 8;
    constexpr uint32_t inc_y = (1u << 6) | (1u << 2);
    constexpr uint32_t row = TT_OP_UNPACR(SrcA, inc_y, 0, 0, 0, 1, 0,
                                          p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>(
        words | (words << 16));
    // Read the first 16 words of every row, then only the remaining
    // columns. Rewind input Y, keeping the Dst Y cursor at row 32.
    TTI_SETADCXX(p_setadc::UNP_A, 15, 0);
    ckernel::ckernel_template rows(words > 16 ? 2 : 1, 32, row);
    if constexpr (words > 16) {
        rows.set_end_ops(TT_OP_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b0010),
                         TT_OP_SETADCXX(p_setadc::UNP_A, words - 1, 16));
    }
    rows.program();
    TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b1010);
#endif
    copy_tile(SKV4_CB_PACKED_CANDIDATES, 1, 0);
#ifdef TRISC_UNPACK
    TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b1010);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_unpack::FACE_DIM_16x16, p_cfg::WRCFG_32b,
              THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32);
    TTI_SETADCXX(p_setadc::UNP_A, 255, 0);
#endif
}
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Same low-nibble fields as union_expand<false>, with column-major
// face addresses in Dst. The Q permutation and BF16 operand stay fixed.
template<uint32_t FIRST>
inline void dense_low() {
    #pragma GCC unroll 2
    for (int fr = 0; fr < 2; ++fr) {
        #pragma GCC unroll 8
        for (int v = 0; v < 8; ++v) {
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
            #pragma GCC unroll 6
            for (int t = 0; t < SKV4_EXPAND_TILES; ++t) {
                #pragma GCC unroll 2
                for (int fc = 0; fc < 2; ++fc) {
                    sfpi::vUInt bits = sfpi::shft(fc ? right : left, 19 - 4*(int(FIRST)+t))
                                     & 0x00780000u;
                    sfpi::dst_reg[(1+t)*32+fr*16+fc*8+v].mode<sfpi::DataLayout::F32>() =
                        sfpi::as<sfpi::vFloat>(bits | 0x42000000u) - 47.0f;
                }
            }
        }
    }
}
}
#endif

template<uint32_t FIRST>
inline void expand_low_batch() {
    constexpr uint32_t out = SKV4_CB_DECODED_KEYS;
    cb_reserve_back(out, SKV4_EXPAND_TILES);
    tile_regs_acquire();
    copy_low_rows();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE,DST_ACCUM_MODE,dense_low,
                         (FIRST),0,VectorMode::None));
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < SKV4_EXPAND_TILES; ++t) pack_tile(1+t,out);
    tile_regs_release();
    cb_push_back(out, SKV4_EXPAND_TILES);
}

inline void expand_low() {
    expand_low_batch<0>();
    if constexpr (SKV4_TILES > SKV4_EXPAND_TILES)
        expand_low_batch<SKV4_EXPAND_TILES>();
}
"""
