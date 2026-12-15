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
        if not _old_gpu(q):
            return orig(q, k, v, plan)
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return orig(q, k, v, plan)

    aug.attention = attention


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
