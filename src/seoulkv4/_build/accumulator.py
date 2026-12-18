"""Initialize the first Lloyd matmul after arbitrary prior device work."""

from .dm import BuildCB, submit

CLEAR = r"""
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reg_api.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void clear_fp32_tile() {
    #pragma GCC unroll 32
    for (uint32_t row = 0; row < 32; ++row)
        sfpi::dst_reg[row].mode<sfpi::DataLayout::F32>() = sfpi::vFloat(0.0f);
}
}
#endif

void kernel_main() {
    constexpr uint32_t format_cb = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(format_cb, format_cb);
    tile_regs_acquire();
#ifdef TRISC_MATH
    SFPU_UNARY_INIT(unused);
    constexpr auto tiles = ckernel::get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE,
                                                        DstTileShape::Tile32x32>();
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, clear_fp32_tile, tile, VectorMode::None);
    }
#endif
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
}
"""


def clear_build_accumulators(tt, device, witness, *, queue=None):
    """Clear every worker once; different Lloyd shapes use different grids."""
    grid = device.compute_with_storage_grid_size()
    cores = tt.CoreRangeSet(
        [tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(grid.x - 1, grid.y - 1))]
    )
    cb = int(BuildCB.SCRATCH)
    kernel = tt.KernelDescriptor(
        kernel_source=CLEAR,
        source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=cores,
        compile_time_args=[cb],
        config=tt.ComputeConfigDescriptor(fp32_dest_acc_en=True, dst_full_sync_en=True),
    )
    # Hardware startup needs a format descriptor; there are no CB transfers.
    format_cb = tt.CBDescriptor(
        total_size=4096,
        core_ranges=cores,
        format_descriptors=[
            tt.CBFormatDescriptor(
                buffer_index=cb, data_format=tt.float32, page_size=4096
            )
        ],
    )
    program = tt.ProgramDescriptor(kernels=[kernel], cbs=[format_cb], semaphores=[])
    submit(tt, device, ([witness, witness], program), queue=queue)
