# Motion-guided video on 2x T4 (H3 Ref2VA + TARA-H3): notes to myself

Read this before touching the motion workflow, TARA, ref-video settings or the text-encoder memory path.
Updated 2026-12-16. Earlier timings below are historical. Verified = seen in a Kaggle log or confirmed by the user. Everything else is marked.
Decisions with sources: `docs/DECISIONS.md`. Full audit of past chats: Comfy Remote `logs/chat_audit/` (local only).

## What the user is building
- Input: a **mocap mesh video** that carries **character motion + camera motion**. 1-2 characters.
  Characters come from **reference sheets** and the background from a **location image** (ref images).
- The input video must **never appear** in the output: it only drives motion. Masking is only for the rarer
  "replace a character in real footage" case.
- Targets: **80-90%+ motion fidelity**, 5 s clips (107-124 frames), faster gens, **no quality compromises**.
- Do not tune for the one test clip (a dancer). Real shots have camera motion and several characters.
  Crop-to-subject, CPU text encoder, Lite VAE and "no ref video" were all rejected by the user for that reason.

## The pipeline (h3te notebook, Kaggle 2x T4)
- DiT: `Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_int8_convrot` (default; Olivia DMAD-PDMD is
  deprecated, never re-add). Split over both GPUs by the fork's TP (`h3_tensor_parallel.py`, auto via `tp_auto.py`).
- Text encoder: `qwen3.5_9b_int8_convrot` + Plato's Key `minimax_h3_32b_pk_lora_vision_qwen3.5_9b` (PlatosKeyPatchCLIP).
  Runs on cuda:1 next to the DiT shard. It also encodes the ref video (2 fps, with timestamps) for the prompt.
- Node: stock `MiniMaxH3ReferenceToVideo` (ref images + `ref_video`), euler / simple, 6 steps, CFG 1,
  `MiniMaxH3SigmaShift` 12 / 3.
- TARA chain: `LoraLoaderModelOnly` (`minimax_h3_motion_transfer_tara_v1.0_ref2va`, 126 MB, strength 1) ->
  `MiniMaxH3SigmaShift` -> `TARAH3ReferenceTokenDrop` (0.5) -> `TARAH3TemporalAlignment` -> CFGGuider + BasicScheduler.
- TARA-H3 node pack (github.com/alisson-anjos/TARA-H3) is **not installed by the notebook**. The user adds it by hand.

## Settings that are known to work (verified)
- Ref video size: **640x352** landscape or **416x544** portrait (~0.22 MP). 448x256 drifts, 320x192 breaks.
  ~221 ref tokens/frame at 416x544, under TARA's training 252, so `strength_scale` auto would not kick in.
- **Keep 24 fps.** 12/16/20 fps saved little (within ±10 s noise) and the motion ran ahead.
- **Frame count: ref `frame_load_cap` == output `length`, both 17n+5** (22, 39, 56, 73, 90, 107, 124...).
  TARA refuses mismatched grids ("identical temporal grids").
- TARA: strength 2, window 0.2, falloff 0.25, max_penalty 6, mode **content (TARA LoRA)**, bias_preset full.
  With token drop on, `attention_backend` is **ignored**: TARA forces its augmented path, which on T4 runs my
  framewise fallback (below).
- Output aspect should match the ref aspect; TARA aligns time, not framing.

## How TARA works (so I don't re-derive it)
- Temporal alignment: moves ref-video frame t onto output frame t's RoPE clock (content mode) and adds a bounded
  bias so output queries attend to the ref frame at the same time. No new weights; redistribute/bias-only modes
  work with any LoRA, content mode is for the TARA LoRA.
- Token drop: removes the most predictable (static) ref-video tokens, so the DiT sequence is shorter (50% drop:
  31k -> 27k tokens at 124 frames). The gain is modest; the bias attention cost decides the speed.

## The two-GPU / T4 port (`tara_tp.py`, branch `tara-t4` for the newest parts)
1. TARA rejects any DiT block replacement except sol-attn. The TP block hooks are tagged `_mgpu_tp` and hidden from
   its `sparse_compat` check. The override still runs inside the TP attention on both GPUs: TP splits heads, each
   GPU has the full sequence, and the bias is per token.
2. `h3_mixed_precision` (T4 fp16 path) used to skip `payload["layout"]`; TARA needs it. Fixed (55cdffb).
3. T4 has no Kitchen one-pass (sm80+), no Sage/Triton fused kernel, and no flash (sm80+); Sage 2.2 does not build on sm75.
   - LSE partitions (no token drop) use the mem-efficient kernel.
   - Token drop + bias uses **framewise**: one call per target frame with a [keys] bias. It now runs on
     **Comfy Kitchen int8 attention** (6a0f742), the same kernel H3 itself uses ("Using Comfy Kitchen attention"),
     falling back to PyTorch SDPA (logged once).
4. Black video was fp16 overflow in the MLP, not attention: `MMH3_TP_NANCHECK=1` found fc2 at block 45, step 5.
   The swiglu up half is now scaled 1/4096 (82d9fc4) and fc1 is clamped (3070978). This changes every H3 T4 run;
   a check without TARA is **still not done**.

## Timings (Kaggle 2x T4, verified)
- 56 frames, 576x320, token drop 0.5, strength 2: ~19-25 s/step, 200-310 s per gen.
- 124 frames, 27k tokens: PyTorch fp16 framewise **100 s/step** (13:30); Kitchen int8 framewise **53 s/step** (10:08).
  Plain H3 at ~31k tokens was ~21-23 s/step, so TARA on T4 is still ~2.4x slower at long lengths.
- Suspected remaining cost (not measured): 37 Kitchen calls per block, each re-quantizing all 27k keys and values.
  Next fix: quantize K/V once per block (Kitchen has a prequantize API) or group frames per call.
- Cheaper fallback if speed stays bad: `bias_preset` = `sigma >= 0.90` (bias only at high-noise steps). Quality
  not measured.

## Text-encoder memory at long refs (the 124-frame OOM)
- The 11-28 cap stops a text-encoder load from evicting more than ComfyUI's floor (saves ~40 s per prompt change),
  but leaves no headroom for activations. 124 frames OOMed in the encode on cuda:1.
- Now: measure each encode's peak with its input size (`mgpu_te_peaks.json`), predict the next one and evict exactly
  that many pieces before the encode (4adbaa0). A first-time OOM frees max(3x requested, 6 GiB), then the whole rank.
  **Not yet verified on Kaggle.** The 1st 124-frame run measures, the 2nd should show
  `needs ~X GiB ... released N H3 blocks first` and no OOM.
- Pieces = per-block eviction (50 per GPU, ~0.18 GB each on cuda:1, reload ~240 MB/s). Never drop a whole rank first.

## Error signatures -> cause
- `Remove VSA and other attention/block replacement patches` -> tara_tp not installed (fork too old) or a foreign
  block patch (e.g. ControlNet bridge) on the model.
- `Native H3 layout missing` -> fp16 path without the layout fix (fork older than 55cdffb).
- `identical temporal grids` -> ref frames != output length, or not 24 fps.
- Full black video + `RuntimeWarning: invalid value encountered in cast` -> NaN; run once with
  `MMH3_TP_NANCHECK=1` (env before Start) to name the stage.
- OOM in `encode_from_tokens` on cuda:1 -> text encoder vs DiT shard; see the memory section.
- `redistribute with reference_token_drop needs the Sage fused Triton kernel` -> unsupported on T4; use content or
  bias-only mode with token drop, or redistribute without token drop.

## Other motion approaches already tried (don't redo blindly)
- Ref video alone (native H3): motion follows loosely, "AI-awkward". TARA's README reports pose correlation
  0.22-0.93 -> 0.88-0.97 with TARA.
- Fun ControlNet Union (Kijai H3 experimental): v1 beat v2 (v1 33 s/step, closest mesh match; v2 44 s/step).
  On TP use `H3ControlNetApplyTP` (stock node loses control on GPU1). Depth+pose chained: dropped. ControlNet path
  is still open (strength test, control-latent cache, control-block TP not done).
- CodecOPSD (token pruning + 2.6 GB LoRA): dropped for TARA; its block replacement is not TP-safe.
- Camera motion: user considers it solved by the H3 Camera Motion LoRA / NyckM camera node (never tested here).

## How to test a fork change on the running Kaggle session
```
!cd /kaggle/working/h3te/ComfyUI/custom_nodes/ComfyUI-MultiGPU && git fetch -q --depth 5 origin <branch> && git merge -q --ff-only FETCH_HEAD && git log --oneline -1
```
Then stop and rerun the Start cell (same key and tunnel; the PC reconnects). Read the live log from the PC:
`GET http://127.0.0.1:7870/internal/logs/raw` (JSON entries `{t, m}`), and `/history?max_items=1` for the prompt.

## Rules I must keep (from the user)
- Ask before running anything on Kaggle; the user runs the tests. Make each test run answer as much as possible.
- New fixes go to their own branch (`tara-t4`) until proven; don't push unproven changes to `tp-modular`.
- No pins: notebooks track the fork branch head and the latest ComfyUI release.
- Never write tokens into files. Check `docs/DECISIONS.md` and the existing fork helpers (`evict_bundle_tp`,
  `release_encoder_rank`, `install_auto_evict`) before writing new memory code.
- Replies to the user: short, plain, no unverified claims.

## 2026-12-16 integration status
- The original 4.41 GiB prediction failed at 5.07 GiB free. On the 124-frame 9B
  test, requesting 8.55 GiB freed 19-20 pieces before encoding and avoided retries.
- Kitchen 0.2.44 on SM75 now packs K/V once per block for the target queries.
  Both GPUs passed exact synthetic and live first/last group checks. Full renders
  took 430.28 and 417.03 s vs 539.79 s before both changes. These are separate
  runs. The change does not establish bitwise identity of complete videos.
- Optional host copies restored 20 pieces in 1.24 s, 415.01 s total. Leave off
  by default. Prefetch, sparse routing and read-ahead are excluded from this release.
- Latest full test graph is in Comfy Remote tests/h3/H3-Auto-Run.py. The separate
  H3-Plain-Check.py exercises the same inputs with TARA and its LoRA removed.
- Before merging, check a normal H3 generation for black output and nonfinite
  values, confirm motion quality with the user and obtain merge approval. The
  model-switch patch has CPU coverage only and is a separate change.
