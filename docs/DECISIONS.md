# Decisions (read before changing memory, eviction, fp16 or TP behaviour)

Newest first. One entry per decision: what, why, evidence, what it replaced. Details live in the linked docs and commits.

## 2026-12-25 - Accept `modules` in the dynamic load-list guard
- What: `clip_dynamic_load_list_guard.py` accepts `modules` (and later keyword arguments) in `ModelPatcherDynamic._load_list`
  and loads only the listed modules.
- Why: ComfyUI v0.50 passes `modules`; the old signature raised `unexpected keyword argument 'modules'` and every render failed.
  Older releases never see the argument. No change to eviction, shards or fp16.

## 2026-12-16 - Full 0.5 MP TARA host-copy trial
- h3-check-1797365587623400133.log, 124 frames, six steps. All 20 GPU 1 pieces
  restored from RAM in 1.24 s. One text encode (40.3 s), shared K/V boundary
  checks passed on both ranks, second evaluation 39.98 s. Total prompt 415.01 s
  vs prior 417.03 and 430.28 s. Restore duration excludes snapshot time. Keep
  opt-in pending repeatable end-to-end benefit. Visual comparison outstanding.

## 2026-12-16 - Opt-in transient host copies for H3 checkpoint pieces
- Reference-only A/B on two shots including snapshot and restoration: 102.07 to
  73.62 s and 91.43 to 83.81 s. Both candidates hit all 20 pieces. Encoder disk
  reads varied, so attribute only the observed transfer improvement to this path.
- MMH3_TP_HOST_PIECES=1 on tara-t4 copies actual evictions under the bundle lock.
  Bound each checkpoint generation to 4 GiB, preserve estimated 4 GiB headroom,
  stop on cgroup pressure, and let missed pieces follow the usual checkpoint path.
  Do not cache ModelWeights, LoRA deltas or activations. Release copies after a
  successful restore. Default off pending full-workflow and memory validation.

## 2026-12-16 - Compare complete reference preparation with transient host copies
- Same 20 pieces (3.59 GiB) restored exactly. Disk path 10.50 s vs snapshot 3.70
  plus restore 0.90 s. The isolated difference of 5.90 s excludes cache pressure
  during encoding and the disk path's model management work.
- Test only. Preserve normal free-memory and checkpoint fallback logic. Compare
  two shots in reverse order with and without temporary copies. Count actual hits
  and include snapshot, text encoding and restoration in elapsed time. No sampling.

## 2026-12-16 - Bound the host transfer probe by observed memory pressure
- 20 pieces restored in 18.23 s. No RAM timing yet. The old gate counted 4.28 GiB
  after restore and excluded all 20.37 GiB of active file pages. In the test only,
  credit at most a quarter of active file pages plus inactive pages, capped by
  estimated clean file bytes and system availability. Retain 4 GiB estimated spare.
  Stop snapshotting on high/OOM events or >250 ms cumulative full stalls.
  Compare only equal block counts. This tests copy cost, not sustained cache benefit.
- Keep VEDA sparse routing out of motion tests per user quality feedback.

## 2026-12-16 - Keep VEDA as a candidate for normal Ref2V
- User reports approximately 220-225 s Kitchen vs 160-180 s VEDA with matching
  ordinary Ref2V settings at 0.5 MP and 124 frames. These are user timings.
  The prior mixed-recipe comparison in mmh3_worklog/WORKLOG.md lines 634-637
  cannot rule out this gain. Keep separate from TARA with dropped reference rows.
- For attribution compare warm jobs on the same allocation, checkpoint, inputs,
  sampler, seed, decoder and cache state. Verify R2VA routing on both ranks and
  compare complete output, motion and time before adopting sparse attention.

## 2026-12-16 - Measure RAM after normal checkpoint restoration
- Preload headroom was below the 10 GiB test threshold. No snapshot was made.
  Log cgroup file and anonymous memory at each stage. Restore the actual missing
  blocks first, test a temporary host round trip only if 6 GiB would remain.
  This measures transfer cost, not cache impact on a later complete generation.

## 2026-12-16 - Test a temporary host copy of evicted GPU 1 blocks
- The aligned QKV probe matched at 4096/8192 but the full block series differed
  and neither was faster. Retain the current stream configuration.
- H3-RAM-Restore is isolated. Copy the 20 GPU 1 pieces observed in repeated runs,
  run real reference preparation, check the eviction set and compare checkpoint
  restoration with host transfer including exact tensor checks. Measure snapshot
  cost and encoder disk reads. No persistent host copies in production.

## 2026-12-16 - Check QKV boundaries before attributing prefetch drift
- Test only. Compare the exact same block input with normal QKV projection, the
  original four-way slicing and widths 4096 and 8192. Replay six blocks with
  aligned exchange widths. Exchange width also changes the MLP and projection
  shapes, so use the separate QKV results to distinguish the effects.
- Prepared-mask reuse saved only 0.55 and 0.49 ms median per block on the two
  T4s. Keep the existing mask path.

## 2026-12-16 - Keep existing TARA streaming path
- Six real blocks, 124 frames. Stream 4 chunks repeated exactly in 4.998 and 5.061 s.
  Resident without prefetch took 4.973 s, inside the baseline spread. Resident with
  prefetch took 5.165 to 5.221 s and differed (max absolute 36.082 to 50.0312).
  No evidence for enabling prefetch here. Cause of numerical differences unresolved.
- Probe prepared mask reuse on matching T4 shapes only, without production changes.
  In the separate encoder experiment, both restored shots started with 0 GiB resident,
  each released 20 pieces. No evidence for resident credit in this workload.

## 2026-12-16 - TARA sampling comparison, isolated process only
- The 124-frame job logged LoRA stream at 74.2 MiB/rank, which gates off QKV
  prefetch. Replay blocks 1 through 6 from a cloned block-1 input with streaming
  or resident adapters, prefetch off/on and 2/4/8 chunks. Compare both baseline
  passes, per-device PyTorch peaks and exact CPU outputs. The test includes
  staging and may compute a lookahead for block 7. Keep production settings
  unchanged until end-to-end timings and numerical checks support a change.

## 2026-12-16 - Test encoder residency after shard restoration
- Isolated test only. Compare the existing GPU memory target with a credit for already
  loaded encoder weights, respecting the measured activation margin and retry floor.
  Change shots and restore missing H3 shards between jobs. This isolates the restore
  step and omits denoising and decoding. Stop on retry or if no weights remain.
  Keep measurements process-local and leave production policy unchanged.

## 2026-12-16 - Repeated prompt reference benchmark
- Test only, three reference jobs in one process. Compare two fresh video VAE
  encodes per input and reuse CPU copies on the third job only after exact agreement.
  Key by VAE instance and pixel content, shape, dtype and device. Restrict this test
  to the unchanged H3 VAE and weights. No persistent or general-purpose cache enabled.

## 2026-12-16 - Return to a previously evicted automatic model
- When switching A to B to A, cached patchers retain A's automatic TP object even
  after its registry entry is removed. Restore the same object and release B before
  rebuilding A. Explicit checkpoint loader instances retain their own lifecycle.
- Reset LoRA application and parking state on shard removal. Remove a registry
  entry only after release succeeds. CPU lifecycle tests cover the four automatic
  backends. GPU timing and end-to-end switching are unverified.

## 2026-12-16 - Reference-only experiment on two T4s
- The 124-frame 416x544 reference encoded identically with the existing dual VAE helper
  (24.03/26.31 s versus 31.79/30.15 s). In the isolated H3-Overlap test, use the helper
  for video only and read the Qwen checkpoint into the OS page cache during reference
  preparation. Stop reading below 5 GiB available host memory. No changes to production
  routing. Check encoder disk reads, wall time and eviction counts before adopting.
- Decision after the overlap trial: leave read-ahead out of production. Reading 9.08 GiB
  took 34 s. Reference preparation was 104.35 s vs 97.98 s previously. Dual video took
  38.84 s vs 24.03 s in the isolated trial. The encode interval still registered 7.63 GB
  of process disk reads. Different cold starts prevent attributing the difference solely
  to contention. No text retry, 20 pieces evicted. Keep dual encode opt-in for now.

## 2026-12-15 - TARA shared K/V on T4 (tara-t4)
- On Kitchen 0.2.44 SM75 fp16 head dim 128, pack queries per frame on separate 128-row
  tiles and reuse K/V only within a block. Retain the original bias for every frame.
  Check first and last frames against Kitchen on first use per plan/device/shape.
  Fall back on mismatch or allocation failure. MMH3_TARA_SHARED_KV=0 disables it.
- Kaggle synthetic test, 28 heads, 37 x 510 queries, 27077 keys: bit identical on both T4s.
  432.55 to 244.15 ms and 408.68 to 227.23 ms, peak 1080 to 1403 MiB in the test.
  End-to-end timing and memory still require a workflow run.

## 2026-12-15 - Long Qwen vision encodes and retry lifetimes (tara-t4, experimental)
- The live size-1735 encode failed after 46.6 s, released 34 GPU 1 pieces and measured 3.40 GiB
  on retry. Restoring [0, 34] took 19.63 s. Seed the existing budget with that peak for
  Qwen35TEModel_ on GPU 1 at size >=1700, using a 7 GiB estimate (8.55 GiB with margin). A second run failed with 5.07 GiB free despite the 4.41 GiB prediction.
- Clear failed traceback frames before eviction so encoder temporaries can be reclaimed.
  After a successful retry, increase the exact-size free-memory floor by at least 1 GiB
  above the failed starting budget, capped at the successful starting budget. Keep this
  separate from activation measurements. Preserve piece-first eviction and the budget switch.
- Verify on Kaggle with a changed prompt and the same reference. Compare retries, pieces
  restored and total time. No change to attention, precision or sampling.

## 2026-12-15 — Text-encoder memory budget: measure, predict, evict before the encode (branch tara-t4)
- What: `ltx_te_diag` records every encode's real GPU peak with its input size (text tokens + reference pixels / 6144)
  in `mgpu_te_peaks.json` (ComfyUI dir). Before an encode it predicts the need (scaled from the nearest smaller
  measurement, +15% +0.5 GiB) and evicts exactly that many H3 pieces. A first-time OOM frees max(3x requested, 6 GiB),
  then the whole rank. `MMH3_TE_BUDGET=0` turns the prediction off. Commit 4adbaa0.
- Why: the OOM error only names one failed allocation; freeing "requested + 1 GiB" (15 blocks) OOMed again, dropped
  the whole rank, encoded twice (104 s) and reloaded 50 blocks (51 s) on every 124-frame run. User asked for a
  "know the need beforehand" method.
- TARA attention on T4 now uses Comfy Kitchen int8 attention per frame (6a0f742): 100 -> 53 s/step at 27k tokens.

## 2026-12-15 — Text-encoder OOM beside an H3 shard: evict pieces, then retry
- What: `ltx_te_diag.encode_from_tokens` catches `torch.OutOfMemoryError` and evicts the fewest H3 blocks on that GPU
  (`evict_bundle_tp`, free = current + requested + 1 GiB). If that is not enough, it releases the whole rank
  (`release_encoder_rank`), then retries the encode. Evicted blocks reload at the next sampling run. Commit 7bc9de6.
- Why: the 2026-11-28 cap leaves the text encoder no headroom for activations. A 124-frame Ref2VA reference
  video through the Qwen3.5 9B vision path needed 1.61 GiB more on cuda:1, with 1.5 GiB free, and ran out of memory.
- Use pieces first; never drop a whole rank as the first step.

## 2026-12-15 — fp16 (T4) swiglu scale 1/4096, fc1 clamp
- What: in `h3_tensor_parallel._mlp` and `h3_mixed_precision.mlp_forward`, the swiglu up half is scaled by
  `S_MLP` = 4096 (env `MMH3_H3_MLP_SCALE`) instead of `S` = 64, and the fc1 output is clamped to ±65504. Commits 82d9fc4, 3070978.
- Why: TARA-H3 at strength 2 overflowed fp16 in fc2 at block 45 on step 5, which gave a black video
  (found with `MMH3_TP_NANCHECK=1`). The int8 fc2 quantizes each row by its own max and has no bias, so the scale is exact.

## 2026-12-15 — TARA-H3 on the TP split (`tara_tp.py`)
- What: the TP block hooks are tagged `_mgpu_tp` and hidden from TARA's block-replacement check. The TARA attention
  override runs per GPU, since head-parallel TP keeps the full sequence on each. On sm<80 it uses mem-efficient LSE
  partitions and a framewise key-mask bias instead of the augmented (head dim 128+frames) pass, which gave NaN on T4.
- `h3_mixed_precision` keeps `payload["layout"]`, which TARA needs; the fp16 path had skipped it. Commit 55cdffb.
- Limits on T4: redistribute mode with token drop needs Sage/Triton, which is not installed.

## 2026-11-28 — Cap auto-evict for dynamic loads at ComfyUI's floor
- What: a dynamic model (e.g. the H3 9B text encoder) evicts H3 blocks only up to load_models_gpu's
  `minimum_memory_required` (log: `[TP-BUNDLE-AUTO] dynamic load: request X capped to Y`). Commit 2e0f4f3.
- Why: it asked for its full 11.3 GiB, so about 40 blocks were dropped and re-read every prompt change (about 40 s).
- Consequence: activation peaks are not covered. See the 2026-12-15 text-encoder OOM entry.

## 2026-11-16 — Olivia 25-piece split bundle retired; per-block auto-evict on plain checkpoints
- What: plain int8 convrot checkpoints evict and reload single blocks ("pieces" in `[TP-STATE] ... evicted=N pieces`)
  through `evict_bundle_tp` and `install_auto_evict`. The pre-split bundle is no longer the default.
- Why: measured disk-bound reload at the same speed (about 240 MB/s), so the bundle had no advantage.
  Comfy Remote commits 9c1d5be and 3f875a7; backup branch `backup-bundle-20261116`.
- The piece design and verification: `PLAN_PRESPLIT_PARTIAL_EVICT.md`, `DIAGNOSIS_H3_PIECE_LOADER.md`,
  `REVIEW_PRESPLIT_PARTIAL_EVICT.md`.
- Rule: when something needs VRAM next to H3 shards, evict pieces (`evict_bundle_tp`); do not release whole ranks.
