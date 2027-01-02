"""Score-group handoff to the same cores' SFPU rank teams."""

from enum import IntEnum, unique

from seoulkv4._heads import TILE_ROWS
from seoulkv4._kernels.common.semaphore_layout import cpp_defines
from seoulkv4._kernels.shared import rank_sfpu
from seoulkv4._kernels.codegen.shared_score import RESUME


@unique
class FusedCB(IntEnum):
    # The rank kernel retains CBs 0..6, including both RISC scratch rings.
    JOB = 7
    ACK = 8
    ROW_SCRATCH = 9
    QUERY = 10
    LIVE_CONTROL = 11
    PACKED_PREFIX = 12
    PACKED_CANDIDATES = 13
    DECODED_KEYS = 14
    PARTIAL_CACHE = 15
    HEAD_SCORE_ROWS = 16
    FINAL_RUN = 17


@unique
class Signal(IntEnum):
    # The rank code indexes the contiguous helper slots by local role.
    HELPER_0 = 0
    HELPER_1 = 1
    JOIN = 2
    SCORES = 3


@unique
class ResumeSignal(IntEnum):
    JOIN = 5
    SCORES = 6


@unique
class PacketSignal(IntEnum):
    PACKET_BASE = 12


IDLE = 255


def rank_cbs(tt, cores, config):
    """Pack each merged run over an already consumed helper run.

    CB4 publishes output s only after TRISC has loaded every helper for s
    from CB5 into Dst. The earliest future write is slot (s+1)*assists,
    strictly above s. Independent CB pointers can use the same physical
    storage, even while BRISC reads older output runs. Neither wraps.
    """
    groups = {}
    for index, dtype, page, depth in config.compute_cbs:
        storage = 4 if index == 5 else index
        groups.setdefault(storage, []).append((index, dtype, page, depth))
    if config.assists:
        output, helpers = groups[4]
        if output[2] * output[3] * config.assists != helpers[2] * helpers[3]:
            raise ValueError("incompatible helper and merged run strides")
    for specs in groups.values():
        yield tt.CBDescriptor(
            total_size=max(page * depth for _, _, page, depth in specs),
            core_ranges=cores,
            format_descriptors=[
                tt.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=page)
                for i, dtype, page, _ in specs
            ],
        )


def rank_lanes(rows, workers, assists, sharing):
    """Map rank roots and helpers to consecutive workers of this Q tile."""
    lanes = [(i, 0) for i in range(rows)]
    lanes.extend(
        (i, helper + 1) for i in range(0, rows, sharing) for helper in range(assists)
    )
    if rows % sharing or len(lanes) > workers:
        raise ValueError("rank team exceeds its score group")
    return lanes


def bind(tt, device, jobs, rows, workers, config, *, signals=Signal):
    grid = device.compute_with_storage_grid_size()
    coords = [
        device.worker_core_from_logical_core(tt.CoreCoord(i % grid.x, i // grid.x))
        for i in range(len(jobs))
    ]
    if any(not (0 <= c.x < 256 and 0 <= c.y < 256) for c in coords):
        raise ValueError("worker coordinates must fit the packed NoC table")
    if config.assists > Signal.JOIN:
        raise ValueError("rank helper signals overlap the score join")
    lanes = rank_lanes(rows, workers, config.assists, config.sharing)
    for index, job in enumerate(jobs):
        lane = job["lane"]
        head, helper = lanes[lane] if lane < len(lanes) else (0, IDLE)
        job.update(head=job["tile"] * TILE_ROWS + head, helper=helper)
        if config.assists:
            root = index - lane + head
            copies = config.sharing if 0 < helper < IDLE else 1
            a, b = coords[root], coords[root + copies - 1]
            job.update(x0=a.x, y0=a.y, x1=b.x, y1=b.y)
    table = ",".join(str(c.x | (c.y << 8)) for c in coords)
    return (
        cpp_defines(signals)
        + f"#define SKV4_RANK_LANES {len(lanes)}\n"
        + f"constexpr uint16_t score_xy[]={{{table}}};\n"
    )


def bind_packets(tt, device, jobs, schedule):
    grid = device.compute_with_storage_grid_size()
    for job in jobs:
        wave, lane = divmod(job["head"], schedule.attention)
        i = schedule.score + lane
        p = device.worker_core_from_logical_core(tt.CoreCoord(i % grid.x, i // grid.x))
        job.update(consumer_x=p.x, consumer_y=p.y, wave=wave)
    return cpp_defines(PacketSignal)


NOTIFY = r"""
#if SKV4_CODEGEN_TWIN && SKV4_CODEGEN_FINAL && BUILD_SCRATCH == 1
    // All 768 bytes are globally visible after the rank writer's barrier.
    noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(BUILD_RT_CONSUMER_X),
        get_arg_val<uint32_t>(BUILD_RT_CONSUMER_Y),
        get_semaphore(SKV4_SEM_PACKET_BASE+get_arg_val<uint32_t>(BUILD_RT_WAVE))),1);
    noc_async_atomic_barrier();
#endif
"""


def sources(*, preamble, body, compute, config, columns, peers, export, resume=False):
    common = f"#define SKV4_SCORE_COLUMNS {columns}\n#define SKV4_RANK_IDLE {IDLE}\n"
    return (
        common
        + peers
        + f"#define SKV4_EXPORT_SCORES {int(export)}\n"
        + preamble
        + config.preamble,
        "uint32_t fused_live;\n{\n"
        + body
        + "\n}\n"
        + EXCHANGE
        + "{\n"
        + rank_sfpu.TRANSFER
        + NOTIFY
        + "}\n",
        common
        + compute
        + (RESUME if resume else "")
        + config.define
        + "#define SKV4_SELECT_COMPUTE 1\n"
        + rank_sfpu.SELECT
        + MAIN,
    )


MAIN = r"""
void kernel_main() {
    const uint32_t role=score_tiles();
    // The three TRISCs received the same role from the score control CB.
    // topk_xl_copy_tile_init reconfigures unpack and math for raw UInt32.
    if(role!=SKV4_RANK_IDLE) select_tiles(role);
#if SKV4_CODEGEN_TWIN
    const uint32_t final_role=resume_tiles();
    if(final_role!=SKV4_RANK_IDLE) select_tiles(final_role,true);
#endif
}
"""


EXCHANGE = r"""
    constexpr uint32_t workers=get_compile_time_arg_val(BUILD_CT_WORKERS);
    constexpr uint32_t rows=SKV4_CODEGEN_Q_ROWS;
    const uint32_t first_worker=get_arg_val<uint32_t>(BUILD_RT_TILE)*4/rows*workers;
    const uint32_t producer=get_arg_val<uint32_t>(BUILD_RT_LANE);
    auto peer=[&](uint32_t i,uint32_t addr) {
        const uint32_t xy=score_xy[first_worker+i];
        return get_noc_addr(xy&255,xy>>8,addr);
    };
    using SyncWord=volatile tt_l1_ptr uint32_t*;
#if BUILD_SCRATCH != 0
    // Drain the entire FIFO once, before any early return. No more PACKs
    // target this CB in this program, so NoC readers retain the same rows.
    cb_wait_front(SKV4_CB_HEAD_SCORE_ROWS,SKV4_SCORE_COLUMNS);
    cb_pop_front(SKV4_CB_HEAD_SCORE_ROWS,SKV4_SCORE_COLUMNS);
    const uint32_t join=get_semaphore(SKV4_SEM_JOIN);
    if(producer+1==workers) {
        noc_semaphore_wait(reinterpret_cast<SyncWord>(join),workers-1);
        for(uint32_t i=0;i<SKV4_RANK_LANES;++i)
            noc_semaphore_inc(peer(i,get_semaphore(SKV4_SEM_SCORES)),1);
    } else {
        noc_semaphore_inc(peer(workers-1,join),1);
    }
    noc_async_atomic_barrier();
    if(producer>=SKV4_RANK_LANES) return;
#else
    if(producer>=SKV4_RANK_LANES) return;
    noc_semaphore_wait(reinterpret_cast<SyncWord>(get_semaphore(SKV4_SEM_SCORES)),1);
    // BRISC has already drained this FIFO. Address the retained backing
    // storage, not a live front entry on the other data movement RISC.
    const auto& storage=get_local_cb_interface(SKV4_CB_HEAD_SCORE_ROWS);
    const uint32_t base_row=storage.fifo_limit-storage.fifo_size;
    const uint32_t pages=(fused_live+31)/32;
    auto gather_scores=[&](uint32_t source,uint32_t page,uint32_t count,uint32_t addr) {
        const uint32_t row=base_row+(source%rows)*SKV4_SCORE_COLUMNS*64;
        const uint32_t stop=page+count;
        while(page<stop) {
            // Invert [floor(pages*i/workers),floor(pages*(i+1)/workers)).
            // Even when pages < workers, this skips every empty producer.
            const uint32_t i=((page+1)*workers-1)/pages;
            const uint32_t begin=pages*i/workers, end=pages*(i+1)/workers;
            const uint32_t next=end<stop ? end : stop;
            const uint32_t bytes=(next-page)*64;
            noc_async_read(peer(i,row+(page-begin)*64),addr,bytes);
            addr+=bytes;
            page=next;
        }
        noc_async_read_barrier();
    };
#endif
"""
