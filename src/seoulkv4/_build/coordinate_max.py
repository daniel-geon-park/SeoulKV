"""Streaming absolute BF16 maxima for the encoder's per-coordinate scales."""

from enum import IntEnum

from seoulkv4._kernels.common.cb_layout import cpp_defines
from . import dm


class CB(IntEnum):
    INPUT = 2
    OUTPUT = 3


HEADER = cpp_defines(CB)

DATAFLOW = HEADER + r"""
constexpr uint32_t bytes = 2*SKV4_DIM;
constexpr uint32_t shards = get_compile_time_arg_val(BUILD_CT_SHARDS);
constexpr uint32_t n = get_compile_time_arg_val(BUILD_CT_CONTEXT);
const uint32_t head = get_arg_val<uint32_t>(BUILD_RT_HEAD);
const uint32_t shard = get_arg_val<uint32_t>(BUILD_RT_SHARD);
const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
static_assert(MEM_ZEROS_SIZE >= bytes);
for (uint32_t pos = get_arg_val<uint32_t>(BUILD_RT_FIRST); pos < last; pos += 8) {
    cb_reserve_back(SKV4_CB_INPUT, 1);
    const uint32_t base = get_write_ptr(SKV4_CB_INPUT);
    for (uint32_t r = 0; r < 8; ++r) {
        const auto src = pos+r < last ? keys.get_noc_addr(head*n+pos+r)
                                      : get_noc_addr(MEM_ZEROS_BASE);
        noc_async_read(src, base+512*r, bytes);
    }
    noc_async_read_barrier();
    cb_push_back(SKV4_CB_INPUT, 1);
}
cb_wait_front(SKV4_CB_OUTPUT, 1);
noc_async_write<bytes>(get_read_ptr(SKV4_CB_OUTPUT),
                       partials.get_noc_addr(head*shards+shard), bytes);
noc_async_write_barrier();
cb_pop_front(SKV4_CB_OUTPUT, 1);
"""

COMPUTE = HEADER + r"""
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void coordinate_max(uint32_t first) {
    // Eight rows at a 512-byte stride. Each U32 contains two independent
    // BF16 coordinates. Clear the sign and compare each in its own FP32
    // high half. No reduction mixes coordinates, even at D192.
    constexpr uint32_t vectors = SKV4_DIM == 128 ? 2 : 4;
    #pragma GCC unroll 4
    for (uint32_t i = 0; i < vectors; ++i) {
        sfpi::vUInt acc = 0u;
        if (!first) acc = sfpi::dst_reg[32+i].mode<sfpi::DataLayout::U32>();
        sfpi::vFloat lo = sfpi::as<sfpi::vFloat>(sfpi::shft(acc, 16));
        sfpi::vFloat hi = sfpi::as<sfpi::vFloat>(acc & 0x7fff0000u);
        #pragma GCC unroll 8
        for (uint32_t r = 0; r < 8; ++r) {
            const sfpi::vUInt pair = sfpi::dst_reg[4*r+i].mode<sfpi::DataLayout::U32>();
            lo = sfpi::max(lo, sfpi::as<sfpi::vFloat>(sfpi::shft(pair & 0x7fffu, 16)));
            hi = sfpi::max(hi, sfpi::as<sfpi::vFloat>(pair & 0x7fff0000u));
        }
        sfpi::dst_reg[32+i].mode<sfpi::DataLayout::U32>() =
            sfpi::shft(sfpi::as<sfpi::vUInt>(lo), -16) | sfpi::as<sfpi::vUInt>(hi);
    }
}
}
#endif

void kernel_main() {
    constexpr auto input = SKV4_CB_INPUT, output = SKV4_CB_OUTPUT;
    compute_kernel_hw_startup(input, input, output);
    copy_tile_to_dst_init_short(input);
    MATH(SFPU_UNARY_INIT(unused));
    const uint32_t first = get_arg_val<uint32_t>(BUILD_RT_FIRST);
    const uint32_t last = get_arg_val<uint32_t>(BUILD_RT_LAST);
    tile_regs_acquire();
    for (uint32_t pos = first; pos < last; pos += 8) {
        cb_wait_front(input, 1);
        copy_tile(input, 0, 0);
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE,
            coordinate_max, 0, VectorMode::None, pos == first));
        cb_pop_front(input, 1);
    }
    tile_regs_commit();
    cb_reserve_back(output, 1);
    tile_regs_wait();
    pack_tile(1, output);
    tile_regs_release();
    cb_push_back(output, 1);
}
"""


def partial_maxima(tt, device, keys, context, shards, work, *, queue=None):
    dim = int(keys.shape[-1])
    partials = dm.allocate(tt, device, 4 * shards, dim, tt.bfloat16)
    dm.launch(
        tt,
        device,
        DATAFLOW,
        dict(keys=keys, partials=partials),
        pages=dict(keys=2 * dim, partials=2 * dim),
        queue=queue,
        scalars=dict(context=context, shards=shards),
        jobs=work,
        scratch=64,
        head_dim=dim,
        compute=COMPUTE,
        compute_cbs=((CB.INPUT, tt.uint32, 4096, 8), (CB.OUTPUT, tt.uint32, 4096, 1)),
        compute_uses_jobs=True,
        dst_full_sync=True,
    )
    return partials
