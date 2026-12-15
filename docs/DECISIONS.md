# Decisions (read before changing memory, eviction, fp16 or TP behaviour)

Newest first. One entry per decision: what, why, evidence, what it replaced. Details live in the linked docs and commits.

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
