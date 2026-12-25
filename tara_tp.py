"""TARA-H3 (github.com/alisson-anjos/TARA-H3) on the two-GPU H3 split and on T4 (sm75).

1. TARA refuses every DiT block replacement except ComfyUI's sol-attn hooks. The TP block hooks (tagged `_mgpu_tp`) are
   hidden from that check and kept. TARA's bias rides in transformer_options["optimized_attention_override"], which the
   TP attention already passes to optimized_attention on each GPU. TP splits heads and keeps the full sequence on both
   GPUs, and the bias is per token, so the override applies unchanged; the RoPE shift comes in through the layout.
2. TARA's partition kernels need attention with log-sum-exp. PyTorch's flash kernel is sm80+; on older GPUs use the
   mem-efficient kernel (sm50+), which returns the same natural-log normalizer.
3. The augmented plan (token drop) caches one device and would rebuild on every block as the GPUs alternate; keep one
   per device. On sm<80 it runs on the mem-efficient kernel explicitly, never on SDPA's quadratic math fallback.
Disable with MMH3_TARA_TP=0."""
import inspect
import logging
import os
import sys

import torch

logger = logging.getLogger("MultiGPU")


def _modules(leaf):
    # ComfyUI imports custom nodes under a dotted package name or an extensionless absolute path
    out = []
    for name, mod in list(sys.modules.items()):
        if mod is not None and name.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[-1] == leaf:
            out.append(mod)
    return out


def _old_gpu(t):
    return t.is_cuda and torch.cuda.get_device_capability(t.device)[0] < 8


def efficient_with_lse(q, k, v):
    out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True)[:2]
    return out, lse[..., :q.shape[-2]].float()   # lse is padded to a multiple of 32 rows


def _patch_compat(sc):
    orig = sc.without_owned_blocks
    if getattr(orig, "_mgpu", False):
        return

    def without_owned_blocks(options, patch):
        reps = options.get("patches_replace", {})
        dit = reps.get("dit", {})
        ours = {k: f for k, f in dit.items() if getattr(f, "_mgpu_tp", False)}
        if not ours:
            return orig(options, patch)
        rest = dict(options, patches_replace={**reps, "dit": {k: f for k, f in dit.items() if k not in ours}})
        out = orig(rest, patch)
        oreps = out.get("patches_replace", {})
        return dict(out, patches_replace={**oreps, "dit": {**oreps.get("dit", {}), **ours}})

    without_owned_blocks._mgpu = True
    sc.without_owned_blocks = without_owned_blocks   # selection() looks it up in the module too


def _patch_fast(fast):
    orig = fast.attention
    if getattr(orig, "_mgpu", False):
        return

    def attention(q, k, v, plan, flash=None, **kw):
        if flash is None:
            flash = efficient_with_lse if _old_gpu(q) else fast.flash_with_lse
        return orig(q, k, v, plan, flash=flash, **kw)

    attention._mgpu = True
    fast.attention = attention


def _patch_augmented(aug):
    if getattr(aug.LazyPlan.get, "_mgpu", False):
        return

    def get(self, q):
        key = (q.shape[-1], q.dtype, q.device)
        built = self.__dict__.setdefault("_mgpu_built", {})
        if key not in built:
            built[key] = aug.build(*self.args, q.shape[-1], q.dtype, q.device)
        return built[key]

    get._mgpu = True
    aug.LazyPlan.get = get
    orig = aug.attention

    def attention(q, k, v, plan):
        if not _old_gpu(q) or not isinstance(plan, aug.LazyPlan):
            return orig(q, k, v, plan)
        return framewise(q, k, v, plan)

    aug.attention = attention


_KITCHEN_FAILED = []


def _shared_kv(ck, q, k, v, bias, rows, ta, tb, out, cache):
    """Pack the target queries on separate 128-row tiles and share K/V within this block only."""
    import dataclasses
    import importlib
    from importlib.metadata import version
    key = (q.device, "shared_kv", rows, k.shape[2], len(bias))
    frames = len(bias)
    if (cache.get(key) is False or os.getenv("MMH3_TARA_SHARED_KV", "1") == "0"
            or q.dtype != torch.float16 or q.shape[-1] != 128 or q.shape[0] != 1
            or rows <= 0 or frames < 2 or tb-ta != frames*rows or k.shape != v.shape):
        return False
    try:
        if key not in cache and (version("comfy-kitchen") != "0.2.44"
                                 or torch.cuda.get_device_capability(q.device) != (7, 5)):
            cache[key] = False
            return False
        sa = importlib.import_module("comfy_kitchen.sage_attention")
        stride = (rows + 127) // 128 * 128
        scales = stride // 128 * 32
        target = q[:, :, ta:tb].unflatten(2, (frames, rows))
        packed = torch.nn.functional.pad(target, (0, 0, 0, stride-rows)).flatten(2, 3)
        z = ck.prequantize_int8_attention(packed, k, v, attn_mask=bias[0].view(1, 1, 1, -1))
        del packed
        if z.q_scale.shape != (1, q.shape[1], frames*scales):
            raise ValueError("unexpected Q scale layout")
        for i in range(frames):
            x = target[:, :, i]
            m = bias[i].view(1, 1, 1, -1)
            mask = sa._prepare_attn_mask(sa._validate_inputs(x, k, v, m), z.attention_scale)
            if mask.shape != z.attn_mask.shape or mask.ndim not in (3, 4):
                raise ValueError("unexpected bias layout")
            frame = dataclasses.replace(z, q=z.q[:, :, i*stride:i*stride+rows].contiguous(),
                                        q_scale=z.q_scale[:, :, i*scales:(i+1)*scales].contiguous(),
                                        attn_mask=mask)
            y = ck.int8_attention_from_prequantized(frame)
            if key not in cache and i in (0, frames-1):
                if not torch.equal(y, ck.int8_attention(x, k, v, attn_mask=m)):
                    raise ValueError("first or last frame differs from Kitchen")
            out[:, :, ta+i*rows:ta+(i+1)*rows] = y
        if key not in cache:
            logger.info("[MultiGPU] TARA shared K/V on %s: %d frames, boundary outputs identical", q.device, frames)
        cache[key] = True
        return True
    except Exception as exc:
        cache[key] = False
        logger.warning("[MultiGPU] TARA shared K/V disabled on %s, using framewise: %s", q.device, exc)
        return False


def _kitchen_framewise(q, k, v, bias, rows, ta, tb, cache):
    """Same per-frame bias on Comfy Kitchen's INT8 attention, the kernel H3 itself uses on T4 ("Using Comfy Kitchen
    attention"); PyTorch's fp16 mem-efficient kernel was ~4x slower there (1.3-1.6 s per call at 27k tokens).
    int8_attention takes a [1, 1, 1, keys] float bias broadcast over queries (TARA's own Kitchen backend does this).
    Returns None if Kitchen is missing or refuses, so the SDPA path runs instead."""
    if _KITCHEN_FAILED or not q.is_cuda:
        return None
    try:
        import comfy_kitchen as ck
        fn = ck.int8_attention
        kb = (q.device, "kitchen")
        if kb not in cache:
            cache[kb] = bias.float().contiguous()
        fbias = cache[kb]
        out = torch.empty_like(q)
        for lo, hi in ((0, ta), (tb, q.shape[2])):
            if hi > lo:
                out[:, :, lo:hi] = fn(q[:, :, lo:hi], k, v)
        if _shared_kv(ck, q, k, v, fbias, rows, ta, tb, out, cache):
            return out
        for f in range(fbias.shape[0]):
            lo = ta + f * rows
            out[:, :, lo:lo + rows] = fn(q[:, :, lo:lo + rows], k, v, attn_mask=fbias[f].view(1, 1, 1, -1))
        if kb + ("logged",) not in cache:
            cache[kb + ("logged",)] = True
            logger.warning("[MultiGPU] TARA framewise on %s: Comfy Kitchen int8 attention, %d frames x %d rows, finite out=%s",
                           q.device, fbias.shape[0], rows, bool(out.isfinite().all()))
        return out
    except Exception as e:   # ImportError, missing op, unsupported GPU or mask layout
        _KITCHEN_FAILED.append(True)
        logger.warning("[MultiGPU] TARA framewise: Comfy Kitchen int8 attention unavailable (%s: %s); using PyTorch SDPA",
                       type(e).__name__, str(e)[:200])
        return None


_SDPA_FALLBACK = []


def _masked_sdpa(q, k, v, mask):
    """Mem-efficient kernel only (fast on T4); log once and use any kernel if it refuses."""
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    if q.is_cuda and not _SDPA_FALLBACK:
        try:
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        except RuntimeError as e:
            _SDPA_FALLBACK.append(True)
            logger.warning("[MultiGPU] TARA framewise: mem-efficient kernel refused the mask (%s); using the default "
                           "SDPA choice (slow)", str(e)[:200])
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def framewise(q, k, v, plan):
    """TARA's bias as one additive key mask per target frame, head dim unchanged.

    The augmented pass (head dim 128 + frames) gave NaN on T4 through the mem-efficient kernel. The bias depends only on
    the query's frame and the key's row, so each target frame is one SDPA call with a [keys] bias broadcast over its
    queries (TARA's Kitchen fallback does the same). Works on pruned motion rows: only the target needs a fixed grid."""
    import torch.nn.functional as F
    times, sa, sb, ta, tb = plan.rows(q.device)
    strength, window, falloff, cap = plan.args[3:7]
    cache = plan.__dict__.setdefault("_mgpu_framewise", {})
    key = (q.device, q.dtype, k.shape[2])
    if key not in cache:
        frame_t, counts = torch.unique_consecutive(times[ta:tb], return_counts=True)
        if not torch.equal(counts, counts[:1].expand_as(counts)):
            raise RuntimeError("TARA framewise attention needs a fixed grid of target rows per frame")
        dt = (frame_t[:, None] - times[None, sa:sb]).abs()
        bias = torch.zeros(frame_t.numel(), k.shape[2], device=q.device, dtype=torch.float32)
        bias[:, sa:sb] = -(strength * (torch.relu(dt - window) / falloff).square()).clamp(max=cap)
        cache[key] = (bias.to(q.dtype), int(counts[0]))
    bias, rows = cache[key]
    out = _kitchen_framewise(q, k, v, bias, rows, ta, tb, cache)
    if out is not None:
        return out
    out = torch.empty_like(q)
    for lo, hi in ((0, ta), (tb, q.shape[2])):   # queries outside the target video: plain attention
        if hi > lo:
            out[:, :, lo:hi] = F.scaled_dot_product_attention(q[:, :, lo:hi], k, v)
    # The mem-efficient kernel wants the mask's key dim padded to 16; an unaligned mask is copied at full
    # [heads, rows, keys] size per call or falls back to the math kernel (100 s/step at 27k tokens). Pad the keys
    # once instead (padded keys masked out), so the broadcast [keys] mask goes to the kernel as is.
    n = k.shape[2]
    pad = -n % 16
    if pad:
        k = torch.nn.functional.pad(k, (0, 0, 0, pad))
        v = torch.nn.functional.pad(v, (0, 0, 0, pad))
        pk = (q.device, q.dtype, n, "pad")
        if pk not in cache:
            cache[pk] = torch.nn.functional.pad(bias, (0, pad), value=float("-inf"))
        bias = cache[pk]
    for f in range(bias.shape[0]):
        lo = ta + f * rows
        mask = bias[f].view(1, 1, 1, -1).expand(q.shape[0], q.shape[1], rows, -1)
        out[:, :, lo:lo + rows] = _masked_sdpa(q[:, :, lo:lo + rows], k, v, mask)
    seen = plan.__dict__.setdefault("_mgpu_logged", set())
    if q.device not in seen and len(seen) < 2:   # once per GPU: where a NaN starts (inputs or this kernel)
        seen.add(q.device)
        stats = {n: (bool(t.isfinite().all()), float(t.float().abs().amax())) for n, t in
                 (("q", q), ("k", k), ("v", v), ("out", out))}
        logger.warning("[MultiGPU] TARA framewise on %s: frames=%d rows/frame=%d bias min %.2f | finite, max|x|: %s",
                       q.device, bias.shape[0], rows, float(bias.float().min()), stats)
    return out


def install():
    if os.environ.get("MMH3_TARA_TP", "1") == "0":
        return False
    found = False
    for leaf, fn in (("minimax_h3_sparse_compat", _patch_compat), ("minimax_h3_temporal_fast", _patch_fast),
                     ("minimax_h3_temporal_augmented", _patch_augmented)):
        for mod in _modules(leaf):
            fn(mod)
            found = True
    return found


def install_on_node_load():
    """Patch TARA right after ComfyUI imports it (custom nodes load after this pack: C < T)."""
    try:
        import nodes
    except ImportError:
        return
    orig = getattr(nodes, "load_custom_node", None)
    if orig is None or getattr(orig, "_mgpu_tara", False):
        return
    if inspect.iscoroutinefunction(orig):
        async def load_custom_node(*a, **k):
            result = await orig(*a, **k)
            if install():
                logger.info("[MultiGPU] TARA-H3: two-GPU split and T4 attention support installed")
            return result
    else:
        def load_custom_node(*a, **k):
            result = orig(*a, **k)
            if install():
                logger.info("[MultiGPU] TARA-H3: two-GPU split and T4 attention support installed")
            return result
    load_custom_node._mgpu_tara = True
    nodes.load_custom_node = load_custom_node


if __name__ == "__main__":
    import types
    # compat: our hooks survive TARA's check and come back in the result
    calls = []

    def strict(options, patch):
        calls.append(options)
        if options.get("patches_replace", {}).get("dit"):
            raise ValueError("refused")
        return options

    sc = types.SimpleNamespace(without_owned_blocks=strict)
    _patch_compat(sc)
    ours = lambda a, e: None
    ours._mgpu_tp = True
    out = sc.without_owned_blocks({"patches_replace": {"dit": {("double_block", 0): ours}}}, None)
    assert out["patches_replace"]["dit"] == {("double_block", 0): ours}
    try:
        sc.without_owned_blocks({"patches_replace": {"dit": {("double_block", 0): lambda a, e: None}}}, None)
        raise AssertionError("foreign hook must still be refused")
    except ValueError:
        pass
    # efficient LSE matches a dense reference
    if torch.cuda.is_available():
        q, k, v = (torch.randn(1, 2, 77, 128, device="cuda", dtype=torch.float16) for _ in range(3))
        o, lse = efficient_with_lse(q, k, v)
        s = (q.float() @ k.float().transpose(-1, -2)) * 128 ** -0.5
        assert torch.allclose(lse, s.logsumexp(-1), atol=2e-2)
        assert torch.allclose(o.float(), s.softmax(-1) @ v.float(), atol=2e-2)
    print("ok")
