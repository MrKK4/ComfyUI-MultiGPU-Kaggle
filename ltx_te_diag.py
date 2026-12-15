"""Text-encoder timing diagnostics, and ComfyUI RAM-cache eviction logging + small-entry protection.

Wraps comfy.sd.CLIP.load_model and encode_from_tokens and logs, per encode: load time and encode time, bytes this
process read from disk during each (/proc/self/io read_bytes: page-cache hits do not count), how much of the
encoder was already on its GPU before loading and after, and free GPU memory / host RAM. That tells a disk
re-read from a host-RAM upload from plain compute. LTX_TE_DIAG=0 turns it off.
"""
import logging
import os
import re
import time

import torch

import comfy.sd

logger = logging.getLogger("MultiGPU")


def _disk_read():
    try:
        for line in open("/proc/self/io"):
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except Exception:
        pass
    return 0


def _ram():
    try:
        mi = dict(l.split(":", 1) for l in open("/proc/meminfo"))
        return int(mi["MemAvailable"].split()[0]) / 2**20
    except Exception:
        return float("nan")


def _loaded(patcher):
    try:
        return patcher.loaded_size() / 2**30
    except Exception:
        return float("nan")


_KEEP_BELOW = int(float(os.environ.get("LTX_CACHE_KEEP_MB", "64")) * 2**20)


def _log_cache_evictions():
    """ComfyUI's RAM-pressure output cache measures the cgroup working set (on Kaggle that includes pinned GPU-1 shard
    copies and model file pages), sees < 3 GB free and, as a last resort, drops every node output, so the next
    prompt re-runs its text encodes (~20-40 s each). Entries under LTX_CACHE_KEEP_MB of host RAM (conditioning,
    loader outputs) free next to nothing, so that last-resort pass keeps them; large ones (decoded frames) still go.
    LTX_CACHE_KEEP_MB=0 restores ComfyUI's behaviour. Logs each pass that evicts."""
    try:
        import comfy_execution.caching as caching
        from comfy.system_memory import virtual_memory_available
    except ImportError:
        return
    orig = caching.RAMPressureCache.ram_release

    def ram_release(self, target, free_active=False, min_entry_size=0):
        if free_active and min_entry_size < _KEEP_BELOW:
            min_entry_size = _KEEP_BELOW  # ponytail: size-only rule; per-node-type protection if this is not enough
        n, seen = len(self.cache), virtual_memory_available()
        freed = orig(self, target, free_active=free_active, min_entry_size=min_entry_size)
        if len(self.cache) < n:
            logger.info("[MultiGPU TE] ComfyUI RAM cache evicted %d node outputs (%.2f GB) | ComfyUI sees %.1f GB available, target %.1f GB, "
                        "free_active=%s | MemAvailable %.1f GB", n - len(self.cache), freed / 2**30, seen / 2**30, target / 2**30,
                        free_active, _ram())
        return freed
    caching.RAMPressureCache.ram_release = ram_release


def _requested_gib(err):
    m = re.search(r"Requested\s*:\s*([\d.]+)\s*GiB", str(err))
    return float(m.group(1)) if m else 2.0


def _release_h3_rank(dev, need_gib):
    """Text encoder OOM next to an H3 tensor-parallel shard (long Ref2VA reference videos). With need_gib: evict the
    fewest H3 blocks (pieces) on that GPU to free that much plus 1 GiB; None: drop the whole rank. Evicted blocks
    are re-read from the checkpoint at the next sampling run (disk-bound, ~240 MB/s)."""
    if not (isinstance(dev, torch.device) and dev.type == "cuda"):
        return False
    try:
        from . import h3_tensor_parallel as h3tp
        rank = h3tp.DEVICES.index(dev)
        tps = [tp for tp in h3tp._INSTANCES.values() if tp.shards is not None and tp.shards[rank] is not None]
        if not tps:
            return False
        if need_gib is None:
            released = h3tp.release_encoder_rank(dev)
        else:
            torch.cuda.empty_cache()
            target = torch.cuda.mem_get_info(dev)[0] / 2**30 + need_gib + 1.0
            goal = [0.0, 0.0]
            goal[rank] = target
            released = sum(h3tp.evict_bundle_tp(tp, goal)[rank] for tp in tps)
    except (ImportError, ValueError, RuntimeError) as e:   # no H3 TP, unknown device, sampling, or not enough freed
        logger.info("[MultiGPU TE] out of memory on %s; H3 blocks not released (%s)", dev, e)
        return need_gib is not None and _release_h3_rank(dev, None)
    if released:
        logger.warning("[MultiGPU TE] out of memory on %s: released %s H3 shard there, retrying the encode "
                       "(reloaded at the next sampling run)", dev,
                       "the whole" if need_gib is None else "%d blocks of the" % released)
    return bool(released)


def install_te_diag():
    if os.environ.get("LTX_TE_DIAG", "1") == "0" or getattr(comfy.sd.CLIP.load_model, "_mgpu_te_diag", False):
        return
    orig_load, orig_encode = comfy.sd.CLIP.load_model, comfy.sd.CLIP.encode_from_tokens
    _log_cache_evictions()
    state = {}

    def load_model(self, *args, **kwargs):
        dev = self.patcher.load_device
        before, disk0, t0 = _loaded(self.patcher), _disk_read(), time.perf_counter()
        out = orig_load(self, *args, **kwargs)
        if isinstance(dev, torch.device) and dev.type == "cuda":
            torch.cuda.synchronize(dev)
        state["load"] = (time.perf_counter() - t0, (_disk_read() - disk0) / 2**30, before, _loaded(self.patcher))
        return out

    def encode_from_tokens(self, *args, **kwargs):
        dev = self.patcher.load_device
        state.pop("load", None)
        disk0, t0 = _disk_read(), time.perf_counter()
        try:
            out = orig_encode(self, *args, **kwargs)
        except torch.OutOfMemoryError as e:
            # first only the H3 blocks this request needs (pieces), then the whole rank
            if not _release_h3_rank(dev, _requested_gib(e)):
                raise
            try:
                out = orig_encode(self, *args, **kwargs)
            except torch.OutOfMemoryError:
                if not _release_h3_rank(dev, None):
                    raise
                out = orig_encode(self, *args, **kwargs)
        if isinstance(dev, torch.device) and dev.type == "cuda":
            torch.cuda.synchronize(dev)
            free = torch.cuda.mem_get_info(dev)[0] / 2**30
        else:
            free = float("nan")
        total, disk = time.perf_counter() - t0, (_disk_read() - disk0) / 2**30
        lt, ld, before, after = state.get("load", (float("nan"),) * 4)
        logger.info("[MultiGPU TE] %s on %s: %.1fs total = load %.1fs (disk read %.2f GB, on GPU %.2f -> %.2f GB) + encode %.1fs "
                    "(disk read %.2f GB) | %s %.1f GB free | host RAM available %.1f GB",
                    type(self.cond_stage_model).__name__, dev, total, lt, ld, before, after, total - lt, disk - ld,
                    dev, free, _ram())
        return out

    load_model._mgpu_te_diag = True
    comfy.sd.CLIP.load_model = load_model
    comfy.sd.CLIP.encode_from_tokens = encode_from_tokens
