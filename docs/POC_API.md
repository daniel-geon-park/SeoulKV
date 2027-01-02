# SeoulKV4 proof-of-concept API

SeoulKV4 runs sparse decode attention over a fixed, flat K/V cache on
Tenstorrent Blackhole. The current profile supports one request, one query
token and a common head dimension D of 128, 192 or 256. A separate
layer-cache helper appends generated tokens to a dense tail.

| Public type | Purpose |
|---|---|
| `SeoulKV4` | Manages the device workspace for one cache and runs the attention pipeline. |
| `SeoulKV4Config` | Configures candidate capacity and optional diagnostics. |
| `SeoulKV4Index` | Owns all static summaries, posting blocks, key planes, FP8 V and dense FP8 K. |
| `DecodeResult` | Exposes the native device outputs and an explicit CPU readback. |

### Head counts and mapping

K is the number of KV heads. H is the number of query heads. The library
accepts each row of the following table at all three head dimensions.

| K | H |
|---:|---|
| 1 | 1, 2, 4, 8, 16, 32, 64 |
| 2 | 2, 4, 8, 16, 32, 64 |
| 4 | 4, 8, 16, 32, 64 |

The index stores K independently of H. Use `index.metadata()["n_kv_heads"]`
to read it. The first successful `run(q)` fixes H for that engine.
Each group of `G = H // K` consecutive Q heads shares one KV head. Query
`i` belongs to KV head `i // G`. Changing H requires a new attention
instance and a new external trace. The static index can be reused.

### Head dimension

The builder infers D from matching K/V shapes. An index, all queries and
all appended rows share that width. Check `index.metadata()["head_dim"]`
after loading a saved index. Versions 5–7 retain D=256. Starting with versions 8 and 9,
complete and device-built archives also support narrower heads.

The persistent packed planes occupy D/4 bytes per two bits and D/2 bytes
per four bits per row, before page alignment. All V rows and the dense K rows use
separate FP8 tables. Each 2D-byte page contains two consecutive rows of
the same table. V uses absolute positions. K stores the sink followed by
the local window, including any reserved suffix. Each KV head has at least
one K page. An unused half-page is zero-filled.

Stage II publishes 128 slots for uint32 IDs followed by 128 unscaled BF16
logits in a 768-byte packet per query head. Only 100 pairs are live.
Attention computes dense QK in 128-token chunks while refinement runs,
then gathers the 100 selected V rows and merges their scores into the same
streaming softmax. Both parts use a scale of 1/√D. Padding in the final
dense chunk and the last 28 retrieval lanes is masked independently.
The output has exactly D coordinates. Retrieval scores use the 8-bit
summary key, so outputs can differ from older releases even with the
same selected IDs.

For more than 2,048 visible dense keys, the streaming numerator and
denominator carry FP32 totals between chunks. This avoids losing later
contributions when repeated BF16 additions stop changing the result.
If the reserved dense window can cross that boundary, each attention
worker reserves 40, 56 or 72 KiB of additional L1 for D=128, 192 or 256.
The visible key count selects the arithmetic on every replay. Local chunk
scores and the final output remain BF16.

On device, one GDDR page holds eight consecutive Fine centroid residuals
(2D bytes) or four consecutive Stage 1.6 key residuals (D bytes). Each
reader reuses its last page and copies only the requested rows into the
scorer. These page sizes change neither the saved index nor the number of
keys scored. They trade extra bytes read for fewer GDDR requests.

### Appending generated tokens

Build one layer cache per full-attention layer and keep it until the sequence ends.
Supply post-RoPE K and unrotated V as CPU BF16 tensors shaped `[K,T,D]`.
`capacity` is the maximum **total** length, including the prompt.

```python
from seoulkv4 import LayerDecodeCache

cache = LayerDecodeCache.build(device, k, v, capacity=k.shape[1] + max_new_tokens)
try:
    for q, k_row, v_row in decode_steps:
        cache.append(k_row, v_row)  # each row is CPU BF16 [K,D]
        output = cache.run(q)       # CPU BF16 [1,1,H,D]
finally:
    cache.close()
```

The first `run` initializes the engine. Later queries reuse it, including multiple
queries at the same length. Each append writes one FP8 V row and one dense
FP8 K row per KV head. The visible end advances by one. The prompt retrieval
interval stays fixed. Final attention
includes the first 128 prompt tokens, the selected 100 per head, the last 256
prompt tokens and all appended tokens. Padding never participates in softmax.
Append and run are serialized on the same device queue. To detect skipped or
repeated positions, pass the caller's expected absolute token position as `position=t`.
`append_and_run(q, k_row, v_row, position=t)` combines these operations for the
receiver. The prompt must have at least 6,400 tokens and capacity is at most 262,144.

When using a preallocated index directly, construct an exclusive appendable
engine with `SeoulKV4(device=device, index=index, visible_length=T, append_capacity=C)`.
Reserve the interval `[T,C)` in the index's local region when building it. These
FP8 record slots are writable and must contain no prompt data you need to preserve.
`engine.append(k_row, v_row)` and `engine.run(q)` expose the same operations,
with the latter returning a borrowed `DecodeResult`. The retrieval summaries
and postings are shared throughout the engine's lifetime. Archive formats do
not store the session's visible length.

## Quick start

```python
from seoulkv4 import SeoulKV4, SeoulKV4Config, SeoulKV4Index

# device: a single-board TTNN MeshDevice opened by the caller.
# k and v: CPU Torch or same-device TTNN BF16 [K, T, D], K post-RoPE.
# q0 and q1: post-RoPE CPU Torch or device TTNN BF16 [1, 1, H, D].
index = SeoulKV4Index.build(k, v)
del k, v
# Save with index.dump("cache_index.npz") and reopen with
# SeoulKV4Index.load("cache_index.npz"); original K/V are not needed.

with SeoulKV4(device=device, index=index,
              config=SeoulKV4Config()) as attention:
    attention.run(q0)                 # Builds the workspace on first use.
    attention.synchronize()
    y = attention.run(q1).to_torch()   # CPU BF16 [1, 1, H, D].
index.close()
```

The first call also returns a result. The example uses that call for
initialization and reads the result of the next query. See [runtime setup](TT_RUNTIME.md)
for the device configuration and TT-Metal requirements.

## `SeoulKV4Index`

```python
class SeoulKV4Index:
    @classmethod
    def build(cls, k, v, *, sink=128, local=256, nprobe=256,
              lam=0.0625, seed=0, build_device=None) -> "SeoulKV4Index": ...

    @classmethod
    def load(cls, path: str | Path, *, nprobe=None) -> "SeoulKV4Index": ...

    @classmethod
    def from_legacy(cls, path, k, v, *, nprobe=None) -> "SeoulKV4Index": ...

    def dump(self, path: str | Path) -> None: ...

    def to(self, device) -> "SeoulKV4Index": ...

    def metadata(self) -> dict: ...

    def close(self) -> None: ...
```

- `build()` clusters post-RoPE K in the retrieval range, with spill-2 posting
  lists and a shared scale per 32 centroids. CPU Torch inputs must be finite
  BF16 `[K,T,D]`; the Torch backend returns a CPU artifact and optionally
  uses `build_device="cuda:0"` for clustering. Omitted `build_device` means CPU.
  Device TTNN K/V must be matching, allocated BF16 interleaved row-major/tile
  tensors on the same single-board MeshDevice. They select the TT-Metal backend;
  omit `build_device`. Mixed backends, sharded K/V and mismatched devices are
  rejected. Both paths construct all key planes, posting blocks, centroid
  layouts, FP32 scales, FP8 V and dense FP8 K. No original K/V is retained.
  The 8-bit key encoder computes the midpoint numerator and step at half
  scale to avoid FP32 overflow. If an old index was built with any absolute
  key coordinate at or above `2^127`, rebuild it from K/V. Earlier encoders
  stored zero codes for that entire coordinate. Loading preserves archived
  codes, and the original key values cannot be recovered from those zeros.
  Before clustering, both builders rescale individual rows whose FP32
  squared norm overflows. Rebuild from K/V if an older build encountered
  that overflow. Earlier builds treated those retrieval keys as zero vectors.
  Each spill-2 posting stores only a pair of 32-bit IDs for the token and
  its other cluster. A list holds at most 64 entries including spill.
  The builder reserves the first 64 tokens per physical cluster in token ID
  order. It assigns excess edges in token order (lower cluster ID first)
  to the next available cluster in cyclic order, skipping the mate.
  Both memberships survive. The centroid vectors stay unchanged. This
  reassignment can change recall when a list overflows.

  Each list occupies 0–512 bytes in a single 16 KiB page. The low byte
  of its SRAM descriptor holds the count (0–64). The high 24 bits hold
  the linear offset in 64-byte units. Sixteen descriptors fit in 64 bytes.
  Decode derives the aligned request length from the count. A separate
  table holds one D/4-byte prefix per retrieval token. Blocks start on
  absolute token IDs divisible by four. Rows outside the retrieval range
  in the first and last blocks are zero. Stage 1.5 splits posting ownership
  checks between BRISC and NCRISC when the per-worker posting bound fits
  half of the bitmap exchange buffer. Larger bounds use the original
  ingest scratch. Both cases preserve Fine order.

  Once the worker's token IDs are ready, NCRISC and BRISC start reading
  the upper two bits on opposite NoCs. NCRISC reads even 32-key tiles
  and BRISC reads odd tiles, starting with tiles 0 and 1. A worker with
  at most one tile only needs NCRISC. Each consecutive run in a four-row
  block needs one read, even across a tile boundary. The RISC that starts
  the run copies all its rows. NCRISC publishes the tiles in order on CB25.
  On device, Q scaling uses 16 pages of 256 bytes per KV head. Each page contains
  four query rows of a 16-column face. Query preparation scatters those
  pages into its existing tile buffers while computing query norms.
  The NPZ format retains the padded scale tiles for compatibility.
  On TTNN inputs the device also generates seeded row IDs, apportions the leaf
  budget, constructs packing maps and reduces validation flags. For the
  bounded path, TT generates worker ranges and argument records from the
  bucket counts. The reusable builder gathers one global and three
  per-head status packets into one `64 + 256*K` byte transfer. The one-shot builder can also read full bucket
  boundaries for general scheduling.
  The synchronous build takes no Q.
  The borrowed MeshDevice must remain open until the index is closed.
  Cross-command-queue input dependencies remain the caller's responsibility.
- `nprobe` is the number of centroids selected per query head in Stage I Fine.
  It defaults to 256 when building an index. Loading keeps the saved probe
  budget unless `nprobe` is supplied; changing it does not rebuild the index.
  Pass one value for all KV groups or K values in KV head order. Each value
  must be a multiple of 16 between 16 and 512 and cannot exceed the centroid
  count. The index requires at least 2,048 retrieval keys. With a short
  codebook, Coarse activates only whole four-worker groups with at least
  one chunk per worker. The query and scoring programs use the same active
  set. Each execution checks that each KV group's deduplicated candidate
  pool fits Stage 1.5 capacity and contains at least 256 keys for Stage 1.6.
  Increase `nprobe` if a small or concentrated cache supplies too few
  candidates. The selector budgets stay fixed.
- `dump(path)` saves a complete NPZ (Torch version 14, native version 15).
  Both formats record the head dimension and posting layout
  `spill2-cap64-u32-token4-v2`. The archive includes context, head order, zones,
  centroid/posting summaries, key planes, scale tiles, FP8 values and dense FP8 keys.
  Payload arrays carry SHA-256 checksums. Queries, execution workspace and
  device addresses are excluded. Native export explicitly reads device buffers
  back; build and run never do a bulk readback. Original-K fingerprints may be
  absent in TT-built files; payload checksums are still mandatory. FP8 uses the pinned TT-Metal E4M3 codec:
  saturation at 448, input-subnormal flush to signed zero and nearest-even
  rounding. The stored FP8 bytes are not re-quantized from original K/V at run.
- `load(path)` accepts versions 5–15 and restores a complete artifact without clustering or original K/V.
  The current layout interleaves two Coarse pages in each word and orders the Fine
  residual plane to match. The Coarse plane takes D/4 bytes per centroid.
  The loader checks payload checksums and validates both copies of each
  legacy prefix before repacking versions 5–9. Conflicting copies are rejected.
  Versions 5–11 migrate to the current posting limit and descriptor format
  after validation. Versions 5–13 also convert checksummed full `[V,K]`
  records into paired pages. This preserves all V and dense K bytes,
  including signed zeros. Save the result to avoid conversion on later loads.
  For Stage-I-only archives, migrate versions 1 and 2 offline to a grouped
  v3 fixture first. Use `from_legacy(path,k,v)` on versions 3 and 4.
  Conversion checks K fingerprints and builds the missing payloads without
  rerunning clustering. Loading never regroups the source fixture.
- `to(device)` optionally uploads static buffers in advance and returns the
  same index. Otherwise the first `run(q)` uploads them. Later attention
  instances on that device reuse these allocations. One index materializes
  on one MeshDevice only; load another copy for a different device. Host
  payloads remain available for `dump()` and diagnostics.
- `metadata()` returns settings, optional legacy K fingerprints, build backend,
  build wall seconds (including compilation), format version and
  materialization status. Query-dependent state belongs to the workspace.
  To change the cache or its sink/local ranges, build a new matching index.
- `close()` synchronizes and releases the index's host and device references;
  it is idempotent and makes that index unusable. Close all borrowing
  `SeoulKV4` instances first. The index never closes the caller's device.

## `SeoulKV4Config`

```python
@dataclass(frozen=True)
class SeoulKV4Config:
    stage15_capacity: int = 13056
    debug: bool = False
```

### Candidate capacity and scheduling

Each tile holds up to four live Q rows. The remaining rows never contribute
to a mask, a union or the returned values. Define `J = ceil(G/4)` tiles per
KV, `W = ceil(K*J/4)` waves and R retrieval keys. The configuration parameter
`L = stage15_capacity` must be a multiple of 768 between 12,288 and 24,576.

| Per-KV input | Maximum live entries |
|---|---:|
| A, distinct retrieval tokens after Fine | `min(R, J*L)` |
| U15, union after 2-bit scoring | `min(len(A), G*1600)` |
| U16, union after 4-bit scoring | `min(len(U15), G*256)` |

A live pool below 256 distinct tokens or above its capacity raises an error.
Selection retains up to 2,048 entries per Q. The first 1,600 live entries
in the native Stage 1.5 frontier order contribute to U15. Stage 1.6 keeps
256 per Q and Stage II emits 100 IDs with their unscaled BF16 logits.

* With a single tile per KV, one trace contains four programs, including
  the fused refinement and attention program. Stage 1.5 uses six scorer
  shards. This also covers the original 16/4 layout.
* With multiple tiles per KV, all Fine lists are joined by cluster ID.
  Each posting contributes only on its first encounter in the KV group.
  All Q tiles score the same A, U15 and U16. For each precision, one
  program computes the scores and selects the winners. Each score worker
  packs its own columns of BF16 scores into a private circular buffer in
  L1. After the workers for that query tile finish packing, each rank
  reader gathers one run over the NoC into the sorter's input buffer.
  Each root loads its helpers' sorted runs before packing the merged run
  over a consumed slot. The next helpers write to higher slots.
  Each head merges sorted runs by ordered BF16 key, breaking ties by
  global source position. U15 follows source order. U16 follows the four
  source partitions, then head and rank within each partition. Positions
  and token IDs remain separate 32-bit values.

  Production keeps intermediate postings, prefix lists and score handoffs
  on chip. Stage II needs the FP32 dot products even for candidates that
  entered U16 through a different query tile. The Stage 1.6 cache needs
  `4 * H * round_up(min(R, J*L, G*1600), 32)` bytes of interleaved L1
  (at most 25 MiB across the device). This allocation is reused in order
  for posting fragments, U15 prefix fragments and finally the FP32 cache.
  Each compaction first publishes its complete ID list in a separate
  buffer. `staging_l1_bytes` reports the shared allocation before bank
  padding. It includes the FP32 cache reported in `stage2_partial_bytes`.
  Each live engine owns its own staging space, including engines using
  the same index. Budget it per resident layer in addition to the other
  tensors and the program's per-core circular buffers.
  Only debug runs export the BF16 matrices and full Stage 1.5 ranks to
  DRAM. `score_bytes` counts the exported BF16 tensors.

  The trace contains W Fine launches, the reported number of Coarse
  launches, and 12 further programs. These comprise four for posting
  ingestion, three for fused scoring and selection, four for the two
  unions and one for attention. At 128K with paired Coarse waves the total
  is 18 for 64/1 and 15 for 32/4. Read `trace_programs` for the schedule.

The index supplies `nprobe`, `lam` and the sink and local ranges.

For D=128, 192 and 256, Stage I Fine distributes scoring across both NoC
groups on every query. Each worker reads the active Coarse survivor counts in its wave.
The scheduler minimizes the largest number of 32-centroid tiles assigned to
one worker. It keeps work within each group whenever that achieves the same
maximum. In the full 108-worker layout, 21 to 45 workers can score one KV
head. The original owners still select and merge the scores in the same
order. This runs inside Fine without reading counts back to the host.

For partially filled tiles, multiple tiles per KV or unequal probe budgets,
Fine uses the same selection boundaries in every slot. A full-sized codebook
uses six logical partitions. Extra physical workers still score and take
part in the merge tree. The public metadata records the partition counts
in `stage1.fine_partitions`.

When every KV owns one full tile and all probe budgets match, Fine keeps
the original per-slot K512 boundaries for compatibility with existing
results. Tied BF16 values at the probe cutoff may resolve differently if
you reorder the index and move a cell between slots with different
boundaries. Keep the original KV order to reproduce the same IDs. Replays
with a fixed order use the same boundaries.

Fine reads the FP32 scale pages between each worker's first and last
surviving centroid. The two data movers gather the upper and lower bits
concurrently. For each tile, BRISC issues the upper block reads before
waiting once for the tile. Its 32-slot L1 ring uses 32, 48 or 64 KiB per
Fine worker at D=128, 192 or 256, respectively. These buffers are temporary.
When multiple tiles share a KV head, the upper and lower gather areas
share storage with the subsequent centroid ID remap. The scale buffer
covers the largest mask and scale-page span of any eligible input slot.
The index format and append capacity are unchanged.

For a static index with all four slots active and one tile per KV,
Stage 1.5 fills up to three complete 32-key tiles of
the middle two bits for each of the 64 refinement readers. Both data movers
on each of the 96 Stage 1.5 workers gather one tile at most. The readers
reuse those pages in the same L1 cache and fetch any remaining keys,
including partial tiles, from the index. The BRISC copies the first two
thirds of the selected upper prefix rows at D=128 and all rows at D=192
and D=256. This schedule is automatic. With append enabled, Stage 1.6
fills the entire middle cache in GDDR.

`debug=True` enables extra buffers for diagnostics. Both the ordinary and
debug 128K profiles were validated with 1,323,136 bytes of worker L1 per
core at D=128, 192 and 256. This leaves 204 KiB for kernel configuration.
Use `seoulkv4.config.DEFAULT_WORKER_L1_SIZE` when [opening the device](TT_RUNTIME.md).
An existing MeshDevice keeps the partition chosen by its owner.

## `SeoulKV4`

```python
class SeoulKV4:
    def __init__(
        self, *, device, index: SeoulKV4Index,
        config: SeoulKV4Config | None = None,
        visible_length: int | None = None,
        append_capacity: int | None = None,
    ): ...

    @property
    def visible_length(self) -> int: ...
    def append(self, k: torch.Tensor, v: torch.Tensor, *, position: int | None = None) -> None: ...
    def run(self, q: torch.Tensor | ttnn.Tensor) -> "DecodeResult": ...
    def synchronize(self) -> None: ...
    def metadata(self) -> dict: ...
    def debug_snapshot(self) -> dict: ...
    def close(self) -> None: ...

    @property
    def initialized(self) -> bool: ...
```

**Inputs and ownership.** The caller opens and owns the TTNN MeshDevice.
K and V are CPU Torch or device TTNN BF16 `[K,T,D]` inputs to the index builder. Each `run(q)` takes a
CPU Torch BF16 or device TTNN BF16 tensor of shape `[1, 1, H, D]`. Device Q
must be allocated on the same single-board MeshDevice; row-major and tile
layouts in DRAM or L1, including sharded inputs, are supported. Q and K must
already have RoPE applied. Model projections, Q/K normalization, RoPE, and
output gating are the caller's responsibility.

Q must contain finite BF16 values. An invalid CPU query raises `ValueError`
before submission. QueryPrepare checks device Q without copying it to the
host. A nonfinite value raises `RuntimeError` during initial setup or at the
next synchronization, even if another query was enqueued in the meantime.
Discard results from that group of submissions. After the error is reported,
the same engine can process a new query.

QueryPrepare rescales overflowing Q × key-scale products before rounding
the Stage 1.5 and refinement operands. This preserves representable operands.
The Coarse margin uses the scaled norm `lam * ||Q||`. For heads whose
squares overflow FP32 or may lose significant terms to underflow, the
writer recomputes the norm from the original BF16 row at a safe exponent.
A zero `lam` gives a zero margin. If a partial sum of Q overflows,
QueryPrepare recovers the sum from the BF16 exponents and significands,
so opposite terms cancel before conversion to FP32. Finite input alone
does not guarantee that the final norm, sum, operand or attention score
fits its destination format.

**First call.** The constructor borrows the complete index and device, without
accepting K/V. The first `run(q)` materializes the index if needed, then uses
the supplied Q to initialize execution workspace and run the
pipeline. Device-first initialization uses CPU shape witnesses for the legacy
builders, while QueryPrepare supplies every actual query operand. Q is never
read back. This call may compile kernels, allocate buffers, and read back
initialization data. Keep it outside trace capture and latency measurements.
`initialized` indicates whether the workspace is ready.

**Later calls.** Each `run(q)` writes Q into the same GDDR buffer and enqueues
the programs listed in `metadata()["trace_programs"]`. It reuses the
device workspace and returns without reading back the result or synchronizing
the device. CPU Q uses one host upload. Device Q is copied into K*J stable
pages of `2 * min(G,4) * D` bytes each. For tiled Q, a device kernel reads the original
tile and shard layout directly into these pages, preserving signed zeros
and BF16 subnormals during the copy.
There is no Q readback or host upload for device inputs.
`metadata()["query_binding"]` reports the current binding source and host payload.
Device layout and copy operations run in addition to the retrieval
programs. Call `synchronize()` to wait for the work to finish.

An ingestion error stays pending across enqueued queries until the next
synchronization, including a read through `to_torch()`. That call reports
the error and invalidates the borrowed result. After handling the exception
you can run a fresh query using the same workspace. A reported error does
not repeat on `close()`. Unobserved errors still propagate from `close()`.

**Inspection.** `metadata()` returns host-side information such as the index
configuration and program list without a device readback. With `debug=True`,
`debug_snapshot()` synchronizes and reads the latest selected token IDs as
`{"selected_ids": tensor}` with shape `[K, G, 100]` in KV group, query head,
and retrieval rank order. Keep this call outside timed invocations.

**Cleanup.** `close()` waits for pending work and releases the instance's
workspace. It is safe to call more than once, and leaving a `with` block calls
it automatically. Release external traces and borrowed tensor handles before
closing the instance. Static buffers remain owned by the index, so sequential
instances can reuse them. Close the index before closing the caller's device;
the device and its TTNN program cache remain under the caller's control.

## `DecodeResult`

```python
class DecodeResult:
    @property
    def device_tensors(self) -> tuple: ...

    def to_torch(self) -> torch.Tensor: ...
```

`device_tensors` returns K native output tensors, one per KV group. Each
has shape `[J, 32, 4, D]`. For group-local query index `h`, compute
`block, lane = divmod(h, 4)`. Its result is at `tensor[block, lane, lane]`.
All other rows and inactive lanes are zero-filled.

`to_torch()` waits for execution and reads the head diagonals into a CPU BF16
tensor of shape `[1, 1, H, D]`. The CPU tensor can be kept independently.
The device outputs borrow reusable storage and remain valid only until the
next run or close. Read back or copy the output before then if needed.

## Reusable layer builder

`SeoulKV4IndexBuilder(device=..., sink=128, local=256, nprobe=256,
lam=0.0625, seed=0)` borrows an open 110-worker Blackhole MeshDevice.
Enable the TTNN program cache. Supply interleaved row-major or tiled device
BF16 K/V with shape `[K, T, D]`. Keep K, T, D and the device fixed. The usual
index requirements apply. T must be a multiple of four from 6,400 through
524,288 and the retrieval region must contain at least 2,048 tokens for
Stage 1.5. The reusable workspace supports up to 131,072 retrieval tokens
and 32,768 centroids. A 16K context with the default windows has 16,000
retrieval tokens and uses the same five-batch plan as a 128K context.
Use `SeoulKV4Index.build` for larger retrieval regions within the index
limits.

1. Call `builder.build(k0, v0)` to prepare and return the first independent
   index. Alternatively, `builder.prepare(k0, v0)` warms the same programs
   without publishing a result. Either operation binds the shape once.
2. Optionally call `builder.capture()` once. Reserve at least 4 MiB of free
   contiguous trace space when opening the mesh. With no capture the same
   programs are enqueued individually. This path ignores `SKV4_LEAF_TRACE`.
3. Each subsequent `builder.build(k, v)` stages new inputs at fixed device
   addresses. One trace covers encoding, all K coarse fits, all Leaf
   batches, centroid packing, posting construction and status collection.
   The host reads one `64 + 256*K` byte report after execution. The builder copies
   only live outputs to independent device tensors, including the actual
   posting page counts. Return values are ordinary `SeoulKV4Index` instances.
   Nonfinite K/V raises `ValueError`. A capacity miss discards the bounded
   result and repeats the build with the general TT-Metal builder.
4. `builder.last_build` gives the latest successful mode and timings in
   seconds. Modes are `prepare`, `prepared`, `trace` and `fallback`. The first
   build charges staging to preparation. A fallback reports the total and
   reason. Use an external synchronized wall timer for public benchmarks.
5. Use one caller on CQ 0 outside any other capture. Keep input tensors alive
   until the call returns. Close the builder before the device, either with
   `with` or `close()`. Each returned index has its own lifetime and consumes
   additional memory. Close each after releasing all of its borrowers.

The v0.77 allocator warns on allocations while a trace exists. Keep the
builder's captured buffers alive throughout replay and avoid manually
deallocating them. Device inputs and independent published indexes may
change between calls. Cross-queue synchronization remains caller-managed.

## Trace scope

Keep `SeoulKV4Index.build()` outside caller-managed capture. On 110-worker
Blackhole devices, the planner checks each head with 128 buckets and up
to 131,072 retrieval keys for a five-batch schedule. Each batch must be
nonempty and fit 32 buckets, 220 centroid groups and the temporary
workspace. Each bucket is limited to 8,192 keys and 2,048 leaves in this
path. Even a short input can miss placement if its keys concentrate in too
few buckets. If all heads fit, the one-shot builder retains their
partitions and submits the same program sequence per batch on one ordered
queue. Otherwise it schedules heads individually, using general eager
kernels for oversized buckets.

The default minimizes single-build latency. Set `SKV4_LEAF_TRACE=1` to
reduce CPU time spent on submissions. With K eligible heads and at
least 4 MiB of contiguous trace space, the builder runs one batch eagerly,
captures once and replays the remaining `5*K - 1` batches. With insufficient trace
space it uses the same programs without capture. Each call pays for its
own capture and upload, which can slightly increase build latency.
No trace handle or temporary workspace survives the build.

Decode traces remain caller-managed. The first `run(q)` must happen
outside capture, and any externally managed trace must be released before
closing the instance.

For a trace that captures `run(device_q)`, device normalization and the copy
are included. Keep the captured source allocation alive and update its contents
before replay; changing the Python tensor object does not change captured
addresses. Normalization intermediates are retained until the next binding or
close. Release the trace before rebinding with another source allocation.
The library does not own the caller's command queues or establish cross-queue
dependencies: supply Q on the same queue as `run()` (queue 0), or establish the
dependency externally before calling it. Full model-level trace integration
remains the caller's responsibility.

## Source layout

```text
src/seoulkv4/
  __init__.py      # Public exports.
  builder.py       # Reusable device workspace and full-layer trace.
  api.py           # Workspace lifecycle and execution.
  config.py        # Runtime settings.
  index.py         # Build, save, and load static indexes.
  _payload.py      # Complete static payload packing and shared device upload.
  result.py        # Borrowed device outputs and CPU readback.
  _clustering.py   # PyTorch IVF clustering.
  _runtime.py      # Device program assembly and dispatch.
  _codecs/         # Key encoding and index serialization.
  _kernels/        # TT-Metal kernel source generators.
  _compat/         # TopK-XL compatibility patch.
```

Modules prefixed with an underscore are internal. The Tenstorrent headers
and compiler used for JIT compilation come from the separately installed
[runtime](TT_RUNTIME.md).
