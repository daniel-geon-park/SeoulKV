"""On-device joins and a statically scheduled series of data-movement phases."""

from seoulkv4._build.dm import DATAFLOW_HEADER, job_access, tensor_fragments
from seoulkv4._kernels.common.argument_abi import layout
from seoulkv4._kernels.common.core_ranges import rectangles
from seoulkv4._kernels.common.semaphore_layout import cpp_defines


def fence_source(*, signals, coords, group):
    """Only group leaders address the root. Route to actual virtual workers."""
    if (
        not coords
        or group <= 0
        or len(set(coords)) != len(coords)
        or any(not 0 <= v <= 255 for xy in coords for v in xy)
    ):
        raise ValueError("invalid wave barrier topology")
    words = ",".join(str(x + (y << 8)) for x, y in coords)
    targets = ",".join(
        "{" + ",".join(map(str, r)) + "}" for r in rectangles(coords[1:])
    )
    return (
        cpp_defines(signals)
        + f"constexpr uint16_t wave_xy[]={{{words}}};\n"
        + f"constexpr uint32_t wave_group={group}, wave_size={len(coords)};\n"
        + f"constexpr uint8_t wave_targets[][4]={{{targets}}};\n"
        + FENCE
    )


FENCE = r"""
// Both RISCs finish all writes before arrival. Each group leader consumes the
// local arrivals on BRISC. Monotonic epochs allow workers to enter the next
// join immediately, without racing a reset on a different NoC.
static __attribute__((noinline)) void wave_fence(uint32_t me,uint32_t epoch) {
    auto inc=[](uint32_t i,uint32_t sem) {
        const uint32_t xy=wave_xy[i];
        noc_semaphore_inc(get_noc_addr(xy&255,xy>>8,get_semaphore(sem)),1);
    };
    auto wait=[](uint32_t sem,uint32_t value) {
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem)),value);
    };
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    const uint32_t first=(me/wave_group)*wave_group;
    inc(first,SKV4_SEM_LOCAL_JOIN);
#if BUILD_SCRATCH == 1
    if(me==first) {
        constexpr uint32_t groups=(wave_size+wave_group-1)/wave_group;
        const uint32_t count=wave_size-first<wave_group ? wave_size-first : wave_group;
        wait(SKV4_SEM_LOCAL_JOIN,2*count*epoch);
        inc(0,SKV4_SEM_TREE_JOIN);
        if(me==0) {
            wait(SKV4_SEM_TREE_JOIN,groups*epoch);
            const uint32_t flag=get_semaphore(SKV4_SEM_LOCAL_GO);
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag),epoch);
            // The epoch remains stable until every worker joins again.
            // Omit the sender, uncovered workers and holes in the grid.
            for(const auto& r : wave_targets) {
                const uint32_t n=(r[2]+1-r[0])*(r[3]+1-r[1]);
                if(n==1) {
                    noc_semaphore_set_remote(flag,get_noc_addr(r[0],r[1],flag));
                } else {
                    const uint32_t a=noc_index==0 ? 0 : 2, b=2-a;
                    auto dst=get_noc_multicast_addr(r[a],r[a+1],r[b],r[b+1],flag);
                    noc_semaphore_set_multicast(flag,dst,n);
                }
            }
            noc_async_write_barrier();
        }
    }
#endif
    noc_async_atomic_barrier();
    wait(SKV4_SEM_LOCAL_GO,epoch);
}
"""


def _undef(prefix, spec):
    return (
        "".join(f"#undef {prefix}_{f.name.upper()}\n" for f in spec.fields)
        + f"#undef {prefix}_END\n"
    )


# Each score precision owns a separate ABI and independent peer table.
END_PRECISION = r"""
#undef SKV4_SCORE_COLUMNS
#undef SKV4_RANK_LANES
#undef SKV4_RANK_ACTIVE
#undef SKV4_SEM_JOIN
#undef SKV4_SEM_SCORES
#undef SKV4_CODEGEN_BITS
#undef SKV4_CODEGEN_RUN
#undef SKV4_CODEGEN_ASSISTS
#undef SKV4_CODEGEN_SHARING
#undef SKV4_CODEGEN_MASK_ONLY
#undef SKV4_CODEGEN_MASKS
#undef SKV4_CODEGEN_FINAL
"""


def sequence(*, steps, scratch, fence, attention=""):
    header = layout("worker")
    ct_base = 0
    rt_base = header.words
    blocks = [
        DATAFLOW_HEADER,
        job_access(False),
        header.cpp_defines("WAVE"),
        f"#define BUILD_SCRATCH {int(scratch)}\n",
        fence,
    ]
    calls = ["void kernel_main(){ const auto me=get_arg_val<uint32_t>(WAVE_WORKER);"]
    for i, step in enumerate(steps):
        a, b = tensor_fragments(step.ct.tensors, step.pages)
        name = f"wave_step_{i}"
        blocks.extend(
            (
                step.ct.cpp_defines("BUILD_CT", base=ct_base),
                step.rt.cpp_defines("BUILD_RT", base=rt_base),
                f"namespace {name} {{\n",
                step.preamble,
                a,
                "\nstatic __attribute__((noinline,unused)) void run(){\n",
                b,
                "\n",
                step.body,
                "\n}\n}\n",
                _undef("BUILD_CT", step.ct.scalars),
                "#undef BUILD_CT_ACCESSORS\n",
                _undef("BUILD_RT", step.rt),
                END_PRECISION,
            )
        )
        if i:
            calls.append(f"wave_fence(me,{i});")
        calls.append(
            f"#if BUILD_SCRATCH < {step.riscs}\nif(me<{len(step.rows)}) {name}::run();\n#endif"
        )
        ct_base += len(step.words)
        rt_base += step.rt.words
    if attention:
        blocks.append(attention)
        calls.append(f"if(get_arg_val<uint32_t>({rt_base})) consume_attention();")
    return "".join(blocks) + "\n".join(calls) + "\n}\n"
