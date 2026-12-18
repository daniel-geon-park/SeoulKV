"""Device cluster budgets and compact per-head launch dimensions."""

from dataclasses import dataclass

from . import leaf_schedule
from .dm import allocate, launch, read_control

# The CPU reference uses libstdc++ partial_sort/nth_element. Matching its pivot
# order matters even for equal priorities since the selected IDs become labels.
TOPK = r"""
#include <algorithm>
template <typename T, typename Compare>
inline void ordered_topk(T* rows, uint32_t length, uint32_t k, Compare before) {
    if (!k) return;
    if (k * 64 <= length) {
        std::partial_sort(rows, rows + k, rows + length, before);
    } else {
        std::nth_element(rows, rows + k - 1, rows + length, before);
        std::sort(rows, rows + k - 1, before);
    }
}
"""

PLAN = (
    r"""
const uint32_t buckets = get_arg_val<uint32_t>(BUILD_RT_BUCKETS);
const uint32_t nc = get_arg_val<uint32_t>(BUILD_RT_CENTROIDS);
const uint32_t n = get_arg_val<uint32_t>(BUILD_RT_KEYS);
const uint32_t base = get_write_ptr(BUILD_SCRATCH);
auto counts = reinterpret_cast<uint32_t*>(base);
auto packet = counts + 128;
auto leaves = packet + 16 + 256;
auto order = leaves + 128;
auto rank = reinterpret_cast<float*>(order + 128);
noc_async_read(get_noc_addr(0, histogram), base, get_compile_time_arg_val(BUILD_CT_COUNT_BYTES));
noc_async_read_barrier();
std::fill_n(packet, get_compile_time_arg_val(BUILD_CT_SCHEDULE_BYTES) / 4, 0u);
const float ratio = float(nc) / float(n);
uint32_t total = 0;
for (uint32_t i = 0; i < buckets; ++i) {
    // Force the same two FP32 rounding points as eager mul followed by sub.
    volatile float raw = float(counts[i]) * ratio;
    leaves[i] = counts[i] ? std::max<uint32_t>(1, uint32_t(raw)) : 0;
    rank[i] = raw - float(leaves[i]);
    total += leaves[i];
    order[i] = i;
}
if (total < nc) {
    const auto k = nc - total;
    auto before = [&](uint32_t a, uint32_t b) {
        if (bool(counts[a]) != bool(counts[b])) return bool(counts[a]);
        return rank[a] > rank[b];
    };
    ordered_topk(order, buckets, k, before);
    for (uint32_t j = 0; j < k; ++j) ++leaves[order[j]];
} else if (total > nc) {
    uint32_t k = total - nc, removable = 0;
    for (uint32_t i = 0; i < buckets; ++i) removable += leaves[i] > 1;
    auto before = [&](uint32_t a, uint32_t b) {
        if ((leaves[a] > 1) != (leaves[b] > 1)) return leaves[a] > 1;
        return rank[a] < rank[b];
    };
    if (k <= removable) {
        ordered_topk(order, buckets, k, before);
        for (uint32_t j = 0; j < k; ++j) --leaves[order[j]];
    } else {
        std::sort(order, order + buckets, [&](uint32_t a, uint32_t b) {
            return before(a,b) || (!before(b,a) && a < b);
        });
        for (uint32_t j = 0; j < buckets && k; ++j) {
            uint32_t i = order[j];
            uint32_t take = leaves[i] ? std::min(leaves[i]-1, k) : 0;
            leaves[i] -= take;
            k -= take;
        }
    }
}
uint32_t deficit = 0;
for (uint32_t i = 0; i < buckets; ++i) {
    order[i] = i;
    if (counts[i] && leaves[i] < 2) {
        deficit += 2 - leaves[i];
        leaves[i] = 2;
    }
}
if (deficit) {
    std::sort(order, order + buckets, [&](uint32_t a, uint32_t b) {
        return leaves[a] == leaves[b] ? a < b : leaves[a] > leaves[b];
    });
    for (uint32_t j = 0; j < buckets && deficit; ++j) {
        uint32_t i = order[j];
        auto take = leaves[i] > 2 ? std::min(deficit, leaves[i]-2) : 0u;
        leaves[i] -= take;
        deficit -= take;
    }
}
uint32_t end_key = 0, end_leaf = 0;
uint64_t pairs = 0;
for (uint32_t i = 0; i < buckets; ++i) {
    end_key += counts[i];
    end_leaf += leaves[i];
    packet[16+2*i] = end_key;
    packet[17+2*i] = end_leaf;
    pairs += uint64_t(counts[i]) * leaves[i];
}
packet[0] = deficit || end_key != n || end_leaf != nc;
packet[1] = uint32_t(pairs);
packet[2] = uint32_t(pairs >> 32);
"""
    + leaf_schedule.PLACE
    + r"""
#ifdef BUILD_RT_STATUS
// Keep all cumulative ends on device. The seed kernel reads them in their
// original order. The host needs only aggregate bounds for the fast path.
auto* header = reinterpret_cast<uint32_t*>(base + 16384);
std::fill_n(header, 32, 0u);
for (uint32_t j=0; j<4; ++j) header[j] = packet[j];
header[4] = buckets;
header[5] = end_key;
header[6] = end_leaf;
for (uint32_t j=0; j<buckets; ++j)
    if (counts[j] > header[7]) header[7] = counts[j];
noc_async_write(reinterpret_cast<uint32_t>(header), get_noc_addr(0, status), 128);
#ifdef BUILD_CT_FIXED_LAYER
// There is no host branch inside a layer replay. On overflow, keep the
// rejection in the header and drain every consumer with safe in-bounds
// ranges. Never consume placement or seed offsets from a previous replay.
// 128 buckets, <=1024 rows and <=256 leaves each, <=26 slots per batch.
// The host discards this entire result and runs the general builder.
if (!packet[3]) {
    static_assert(batch_count == 5 && slots >= 26 && center_groups >= 26*8);
    static_assert(key_groups >= 26*32 && route_pages >= 26*32*8);
    for (uint32_t j = 0; j < batch_count; ++j) {
        auto* target = bins + j*slots;
        uint32_t kr = 0, cr = 0, rp = 0, used = 0;
        for (uint32_t i = j*buckets/batch_count; i < (j+1)*buckets/batch_count; ++i) {
            const uint32_t x = i*n/buckets, y = i*nc/buckets;
            packet[16+2*i] = (i+1)*n/buckets;
            packet[17+2*i] = (i+1)*nc/buckets;
            auto& item = target[used++];
            item = {x, y, packet[16+2*i]-x, packet[17+2*i]-y, kr, cr, rp, 0};
            kr += 32*item.keys();
            cr += 32*item.groups();
            rp += item.keys()*item.groups();
        }
        while (used < slots) target[used++] = {};
        noc_async_write(reinterpret_cast<uint32_t>(target), get_noc_addr(j, placement),
                        slots*sizeof(BucketSlice));
    }
}
#endif
#endif
noc_async_write(uint32_t(reinterpret_cast<uintptr_t>(packet)),
                get_noc_addr(0, schedule), get_compile_time_arg_val(BUILD_CT_SCHEDULE_BYTES));
noc_async_write_barrier();
"""
)


@dataclass
class BucketPlan:
    tensor: object
    ends: tuple
    pairs: int
    placement: object = None
    bucket_count: int = 0
    max_rows: int = 0


def plan_buckets(
    tt, device, counts, *, buckets, keys, centroids, compact=False, queue=None
):
    if not 0 < buckets <= 128:
        raise ValueError("device planner supports 1..128 buckets")
    words = 16 + ((2 * buckets + 15) // 16) * 16
    schedule = allocate(tt, device, 1, words, tt.uint32)
    grid = device.compute_with_storage_grid_size()
    tensors = dict(histogram=counts, schedule=schedule)
    pages = dict(histogram=int(counts.shape[1]) * 4, schedule=words * 4)
    if (
        grid.x * grid.y == leaf_schedule.WORKERS
        and buckets == 128
        and 65536 <= keys <= 131072
    ):
        tensors["placement"] = allocate(
            tt, device, leaf_schedule.BATCHES, leaf_schedule.SLOTS * 8, tt.uint32
        )
        pages["placement"] = leaf_schedule.SLOTS * 32
        if compact:
            tensors["status"] = allocate(tt, device, 1, 32, tt.uint32)
            pages["status"] = 128
    scalars = dict(count_bytes=int(counts.shape[1]) * 4, schedule_bytes=words * 4)
    if queue is not None:
        if "status" not in tensors or centroids > 32768:
            raise ValueError("unsupported fixed layer profile")
        scalars["fixed_layer"] = 1
    launch(
        tt,
        device,
        PLAN,
        tensors,
        queue=queue,
        pages=pages,
        scalars=scalars,
        jobs=[dict(buckets=buckets, keys=keys, centroids=centroids)],
        preamble=TOPK + leaf_schedule.HEADER,
    )
    if queue is not None:
        queue.status("placement", tensors["status"])
        # The bounded schedule always uses eight seed workers. Actual sizes
        # and RNG offsets are read by the seed kernel from the live schedule.
        return BucketPlan(
            schedule, (), 0, tensors["placement"], buckets, leaf_schedule.MAX_ROWS
        )
    if "status" in tensors:
        status = read_control(tt, tensors["status"], 32)
        if status[0] or tuple(status[4:7]) != (buckets, keys, centroids):
            raise ValueError("insufficient leaves or invalid spill-2 bucket totals")
        if status[3]:
            if status[3] != 1 or not 0 < status[7] <= leaf_schedule.MAX_ROWS:
                raise ValueError("invalid scheduled Leaf limits")
            return BucketPlan(
                schedule,
                (),
                status[1] | status[2] << 32,
                tensors["placement"],
                buckets,
                status[7],
            )
        # Ineligible heads still need the complete ends to run the
        # general eager implementation, including its oversized fallback.
    packet = read_control(tt, schedule, words)
    if packet[0]:
        raise ValueError("insufficient leaves or invalid spill-2 bucket totals")
    ends = tuple((packet[16 + 2 * i], packet[17 + 2 * i]) for i in range(buckets))
    return BucketPlan(
        schedule,
        ends,
        packet[1] | packet[2] << 32,
        tensors["placement"] if packet[3] else None,
    )
