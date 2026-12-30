"""Stage-agnostic CB configuration. IDs are defined by each stage ABI."""


def direct_fp32_config(tt, fidelity, cb):
    """Unpack one Float32 CB directly to Dst without narrowing through SrcA."""
    config = tt.ComputeConfigDescriptor(
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=True,
    )
    # TT-Metal 0.77 requires an entry for every Blackhole CB slot.
    modes = config.unpack_to_dest_mode
    modes.extend([tt.UnpackToDestMode.Default] * 64)
    modes[cb] = tt.UnpackToDestMode.UnpackToDestFp32
    return config


def cpp_defines(layout):
    """Emit compile-time CB constants from the same enum used by the host.

    Numeric preprocessor constants preserve literal/template API compatibility
    and permit independent preprocessor equivalence against the old kernels.
    No completed kernel source is accepted or rewritten here.
    """
    return "".join(f"#define SKV4_CB_{item.name} {int(item)}\n" for item in layout)
