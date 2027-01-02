# SeoulKV4 For Tenstorrent Blackhole

![Concept](./img/seoulkv4_concept.png)

**Speed up your attention layer.**

**930 us/layer (TTNN FlashDecode) --> 351 us/layer (SeoulKV4, 2.66x Speedup)!**

## How SeoulKV4 works

SeoulKV4 is a proof of concept for sparse decode attention on Tenstorrent
Blackhole. It uses a compact index in on-chip SRAM to avoid scanning the
entire K/V cache in GDDR at every decode step.

1. **Find promising clusters.** Build a clustered index for the fixed K/V
   cache. For each query, scan 2-bit cluster centroids in SRAM and fetch
   the remaining bits only for the clusters that pass this first filter.
2. **Narrow the key pool.** Expand the selected clusters into candidate keys
   and remove duplicates. Score them at 2, 4, and 8 bits, dropping candidates
   at each step and fetching only the additional bits for survivors.
3. **Compute attention.** Reuse the 100 winning Stage II scores per query
   head and gather their FP8 values. Compute QK for the dense sink and local
   windows in parallel. All tokens share one streaming softmax.

## Quick start

Use BF16 K/V of shape `[K, T, D]` and Q of shape `[1, 1, H, D]`.
K is 1, 2 or 4. H is a power of two from K through 64. D is 128, 192
or 256. The first successful query fixes H for that attention instance.
To change H, create another instance with the same index and recapture
any external trace. Each consecutive group of H/K queries shares one KV
head and its candidate lists. The attention scale is 1/√D.

```python
from seoulkv4 import SeoulKV4, SeoulKV4Config, SeoulKV4Index

# device: caller-owned, single-board TTNN MeshDevice
# k and v: CPU Torch or same-device TTNN BF16 [K, T, D]; k is post-RoPE
# q0 and q1: CPU BF16 or same-device TTNN BF16 [1, 1, H, D], post-RoPE
index = SeoulKV4Index.build(k, v, sink=128, local=256)
del k, v  # The index owns the summaries, all FP8 V and dense FP8 K.
# index.dump("cache_index.npz")
# index = SeoulKV4Index.load("cache_index.npz")
with SeoulKV4(device=device, index=index,
              config=SeoulKV4Config()) as attention:
    attention.run(q0)                       # builds workspace on first use
    y = attention.run(q1).to_torch()          # CPU BF16 [1, 1, H, D]
index.close()                                # after all attention instances
```

`build()` clusters the retrieval zone of K and packs all static summaries and
FP8 values. It stores FP8 keys only for the dense windows. With a 128K
context, 128 sink tokens and 256 local tokens this removes 130,688 duplicate
FP8 keys per KV head. The builder takes K and V without Q. The caller
can release the original inputs once the build returns.
CPU Torch inputs use the Torch backend, require no TT runtime,
and return a CPU artifact. `build_device="cuda:0"` optionally moves Torch
clustering to CUDA while keeping the returned artifact on CPU.

Device TTNN inputs select the TT-Metal backend on their single-board MeshDevice.
Use interleaved BF16 row-major or tile K/V of the same shape and device; omit
`build_device`. Clustering, key encoding, centroid packing and posting construction
run on device. The host reads small control packets. Eligible Blackhole builds
share a fixed set of Leaf clustering programs across all KV heads. Optional
Metal Trace replay reduces host CPU work (see [Trace scope](docs/POC_API.md#trace-scope)).
Run `build()` outside any caller-managed capture. Source K/V can be
released when the synchronous call returns. The index already owns the
native buffers for decode.
Sharded build inputs and multi-board construction are unsupported.

For repeated builds of the same shape on a 110-worker Blackhole device,
use a [`SeoulKV4IndexBuilder`](docs/POC_API.md#reusable-layer-builder).
The workspace supports 2,048 to 131,072 retrieval keys after excluding
the sink and local windows. The first call prepares the workspace and
returns a usable index. Capture is optional. The resulting indexes stay
valid after closing the builder.

```python
from seoulkv4 import SeoulKV4IndexBuilder

with SeoulKV4IndexBuilder(device=device) as builder:
    first = builder.build(k0, v0)  # interleaved TTNN BF16 [K, T, D]
    builder.capture()              # reserve trace space when opening the device
    second = builder.build(k1, v1)
# Close first and second after their respective decode engines finish.
```

Set one `nprobe` for all heads or pass K values. Native selectors require
multiples of 16 between 16 and 512, bounded by the centroid count. The default
is 256. The index needs at least 2,048 retrieval keys. At decode time,
each KV group must supply at least 256 distinct candidates after posting
deduplication. A small or concentrated cache can need a larger probe budget.

Stage 1.5 caps each list at 64 postings, including spill. Each token keeps
two distinct memberships. An overfull list keeps the first 64 tokens and
moves the rest to lists with room. One 32-bit SRAM descriptor per cluster
stores its offset and count.

Each posting stores a token ID and its other cluster ID. The
two memberships share a single 2-bit key prefix. After deduplication each
worker reads four consecutive tokens per GDDR request and selects the rows
it needs in local SRAM. At head dimension 256 each request is 256 bytes.

`dump(path)` writes a complete NPZ without the original K/V. Torch-built
indexes use version 14 and device-built indexes use version 15. Both record
the head dimension and posting layout. Device export synchronizes and reads
back the static buffers. `load()` converts complete versions 5–13 in memory
without reclustering or modifying the file. Save the converted index once
to skip conversion on future loads. For grouped Stage-I-only archives
(versions 3 and 4) use `SeoulKV4Index.from_legacy(path, k, v)`. Migrate
versions 1 and 2 offline to the grouped v3 format first.

A CPU-resident index uploads static buffers once on first use, or explicitly with
`index.to(device)`. Sequential attention instances on that device reuse them.
For autoregressive generation, use `LayerDecodeCache.build(device, k, v, capacity=...)`
once per layer, then call `cache.append(k_row, v_row)` followed by `cache.run(q)`.
The engine reuses the prompt index and attends densely to all appended rows.
See the [append API](docs/POC_API.md#appending-generated-tokens).

`attention.close()` releases execution workspace; `index.close()` releases
the static buffers after all attention instances are closed. The caller
keeps the device open. One index can be materialized on only one MeshDevice;
load a separate copy for another device.

`run(q)` also accepts a BF16 TTNN tensor on the borrowed single-board device,
including row-major/tile and interleaved/sharded layouts. The first call can
already use device Q. Device input is normalized and copied to the stable Q
buffer entirely on the device; it is never read back or re-uploaded through
PyTorch. Supply finite Q values. A nonfinite CPU input fails before dispatch.
Device Q errors surface during initialization or at the next synchronization.

Subsequent `run(q)` calls bind Q and enqueue work on the device. Use
`synchronize()` to wait, or `to_torch()` to wait and read back. The K tensors
in `result.device_tensors` use the kernel's native layout and borrow storage from
the instance. Read back or copy the result before the next run if it must
outlive that call. Release any external trace and borrowed device tensor
handles before closing the instance. `close()` synchronizes and releases the
instance's buffers; the caller keeps the device and its TTNN program cache.

This profile uses one request and one query token. It selects 100 retrieval
tokens per query head and includes the index's sink and local zones. Up to
four queries per KV fit in one tile. Larger groups combine all tiles on
device. They fuse scoring and selection at each precision and keep shared
candidate lists, BF16 score handoffs and FP32 partials in L1. See [candidate capacity and scheduling](docs/POC_API.md#candidate-capacity-and-scheduling).
Paged attention, MTP and concurrent use are outside this PoC.

For all three widths on Blackhole with TTNN/TT-Metal 0.77.0, use
1,323,136 bytes of worker L1 per core. This leaves 204 KiB for program
configuration. Pass `seoulkv4.config.DEFAULT_WORKER_L1_SIZE` as
`worker_l1_size` when [opening the device](docs/TT_RUNTIME.md).
Reserve 16 MiB for traces when tracing. The library borrows the open device.

For selected-ID diagnostics, use `SeoulKV4Config(debug=True)` and call
`attention.debug_snapshot()` after `run()`. Keep the same L1 partition for
128K diagnostics. Increasing worker L1 reduces the space for kernel configuration.

From a SeoulKV4 checkout, install into your Python environment:

```bash
python -m pip install .
```

To build a wheel, run `uv build --wheel` in the same checkout. Python 3.10–3.12,
NumPy, and PyTorch are sufficient to build, save, and load an index.

For device execution, supply the Tenstorrent runtime separately. The JIT
needs the TT-Metal/TTNN kernel sources and headers, including sparse SDPA,
and the matching SFPI toolchain. See the [runtime setup](docs/TT_RUNTIME.md)
for the TopK-XL compatibility patch shipped with SeoulKV4. Installation does
not modify the TTNN environment.

See the [API contract](docs/POC_API.md) for lifetimes and input shapes.
