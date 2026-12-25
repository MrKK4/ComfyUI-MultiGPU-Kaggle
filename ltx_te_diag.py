"""Text-encoder timing diagnostics, and ComfyUI RAM-cache eviction logging + small-entry protection.

Wraps comfy.sd.CLIP.load_model and encode_from_tokens and logs, per encode: load time and encode time, bytes this
process read from disk during each (/proc/self/io read_bytes: page-cache hits do not count), how much of the
encoder was already on its GPU before loading and after, and free GPU memory / host RAM. That tells a disk
re-read from a host-RAM upload from plain compute. LTX_TE_DIAG=0 turns it off.
"""
import json
import logging
import os
import re
import time
import traceback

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


# Text-encoder memory budget. The encode's peak cannot be known before it runs (vision tokens come from the reference
# images/videos), so every encode's real peak is measured and stored with its input size; the next encode predicts its
# need from those, scaled to its own size, and evicts exactly that many H3 blocks (pieces) beforehand. An OOM (no
# measurement yet, or a bad guess) frees a generous margin once, then the whole rank.
_PEAKS_FILE = os.path.join(os.getcwd(), "mgpu_te_peaks.json")   # ComfyUI's dir: survives Start-cell restarts
_PIX_PER_TOKEN = 6144   # Qwen-VL vision: 16x16 patch, 2x2 merge, 2 frames, 3 channels per token (size proxy only)
_PEAKS = None


def _input_size(args, kwargs):
    """Text tokens + image/video elements / _PIX_PER_TOKEN in the token stream: grows like the encode's sequence."""
    count = [0, 0]

    def walk(x, depth=0):
        if depth > 8:
            return
        if torch.is_tensor(x):
            count[1] += x.numel()
        elif isinstance(x, dict):
            for v in x.values():
                walk(v, depth + 1)
        elif isinstance(x, (list, tuple)):
            if x and isinstance(x[0], (int, float)) and not isinstance(x[0], bool):
                count[0] += 1   # a (token, weight) pair
            else:
                for v in x:
                    walk(v, depth + 1)
    walk(args[0] if args else kwargs.get("tokens"))
    return count[0] + count[1] // _PIX_PER_TOKEN


def _peaks():
    global _PEAKS
    if _PEAKS is None:
        try:
            with open(_PEAKS_FILE, encoding="utf-8") as f:
                _PEAKS = json.load(f)
        except (OSError, ValueError):
            _PEAKS = {}
    return _PEAKS


def _record_peak(model, size, peak):
    entries = _peaks().setdefault(model, [])
    for e in entries:
        if e[0] == size:
            e[1] = max(e[1], peak)
            break
    else:
        entries.append([size, peak])
    try:
        with open(_PEAKS_FILE, "w", encoding="utf-8") as f:
            json.dump(_PEAKS, f)
    except OSError:
        pass


def _predict_peak(model, size):
    """Bytes: from the largest measured size <= size, scaled up linearly; else the smallest larger one as is."""
    entries = sorted(_peaks().get(model, []))
    if not entries:
        return None
    below = [e for e in entries if e[0] <= size]
    if below:
        s0, p0 = below[-1]
        return p0 * max(1.0, size / max(s0, 1))
    return entries[0][1]


def _evict_to_free(dev, free_gib):
    """Evict the fewest H3 blocks on dev until free_gib is free. Returns blocks released (0 if nothing to do)."""
    from . import h3_tensor_parallel as h3tp
    rank = h3tp.DEVICES.index(dev)
    tps = [tp for tp in h3tp._INSTANCES.values() if tp.shards is not None and tp.shards[rank] is not None]
    if not tps:
        return 0
    goal = [0.0, 0.0]
    goal[rank] = free_gib
    return sum(h3tp.evict_bundle_tp(tp, goal)[rank] for tp in tps)


def _free_gib(dev):
    # memory the caching allocator holds but does not use is free for the encode too
    return (torch.cuda.mem_get_info(dev)[0] + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)) / 2**30


def _release_h3_rank(dev, need_gib):
    """After a text-encoder OOM next to an H3 shard: with need_gib, evict pieces to free that much more than now;
    None: drop the whole rank. Evicted blocks are re-read at the next sampling run (disk-bound, ~240 MB/s)."""
    if not (isinstance(dev, torch.device) and dev.type == "cuda"):
        return False
    try:
        from . import h3_tensor_parallel as h3tp
        if need_gib is None:
            released = h3tp.release_encoder_rank(dev)
        else:
            torch.cuda.empty_cache()
            released = _evict_to_free(dev, torch.cuda.mem_get_info(dev)[0] / 2**30 + need_gib)
    except (ImportError, ValueError, RuntimeError) as e:   # no H3 TP, unknown device, sampling, or not enough freed
        logger.info("[MultiGPU TE] out of memory on %s; H3 blocks not released (%s)", dev, e)
        return need_gib is not None and _release_h3_rank(dev, None)
    if released:
        logger.warning("[MultiGPU TE] out of memory on %s: released %s H3 shard there, retrying the encode "
                       "(reloaded at the next sampling run)", dev,
                       "the whole" if need_gib is None else "%d blocks of the" % released)
    return bool(released)


def _make_room(dev, model, size):
    """Before the encode: evict pieces so the predicted peak (+15% +0.5 GiB) fits. Logs what it decided."""
    peak = _predict_peak(model, size)
    # Sizes 1535 and 1735 failed at 5.07 GiB free. Incremental peaks omit dynamic weights.
    if model == "Qwen35TEModel_" and dev.index == 1 and size >= 1535:
        peak = max(peak or 0, 7.0 * 2**30)
    if peak is None:
        logger.info("[MultiGPU TE] %s size %d: no measured peak yet; encoding without eviction", model, size)
        return
    need = peak / 2**30 * 1.15 + 0.5
    floor = dict(_peaks().get("retry:" + model, [])).get(size, 0)
    need = max(need, floor / 2**30)
    free = _free_gib(dev)
    if free >= need:
        logger.info("[MultiGPU TE] %s size %d: needs ~%.2f GiB, %.2f GiB free on %s; no eviction", model, size, need, free, dev)
        return
    try:
        released = _evict_to_free(dev, need)
    except (ImportError, ValueError, RuntimeError) as e:
        logger.info("[MultiGPU TE] could not make room on %s before the encode (%s)", dev, e)
        return
    logger.warning("[MultiGPU TE] %s size %d: needs ~%.2f GiB, %.2f GiB was free on %s; released %d H3 blocks first",
                   model, size, need, free, dev, released)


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
        cuda = isinstance(dev, torch.device) and dev.type == "cuda"
        model, size = type(self.cond_stage_model).__name__, _input_size(args, kwargs)
        if cuda and os.environ.get("MMH3_TE_BUDGET", "1") != "0":
            _make_room(dev, model, size)
        base = [0]

        def run():   # peak is measured per attempt: an eviction between attempts lowers the baseline
            if cuda:
                torch.cuda.reset_peak_memory_stats(dev)
                base[0] = torch.cuda.memory_allocated(dev)
            return orig_encode(self, *args, **kwargs)

        disk0, t0 = _disk_read(), time.perf_counter()
        failed_free = 0
        for attempt in range(3):
            start_free = _free_gib(dev) if cuda else 0
            try:
                out = run()
                break
            except torch.OutOfMemoryError as e:
                if not cuda or attempt == 2:
                    raise
                requested = _requested_gib(e)
                # Failed encoder frames can retain CUDA tensors during eviction.
                traceback.clear_frames(e.__traceback__)
                failed_free = max(failed_free, start_free)
                extra = max(3 * requested, 6.0) if attempt == 0 else None
                if not _release_h3_rank(dev, extra):
                    raise
        if attempt and start_free > failed_free:
            # Never repeat a known insufficient budget for this exact input size.
            # Keep the retry floor separate from linearly scaled activation peaks.
            floor = min(start_free, failed_free + max(1.0, requested))
            _record_peak("retry:" + model, size, int(floor * 2**30))
            logger.info("[MultiGPU TE] %s size %d: failed at %.2f GiB free, succeeded at %.2f GiB; next floor %.2f GiB",
                        model, size, failed_free, start_free, floor)
        if cuda:
            torch.cuda.synchronize(dev)
            free = torch.cuda.mem_get_info(dev)[0] / 2**30
            peak = torch.cuda.max_memory_allocated(dev) - base[0]
            _record_peak(model, size, peak)
            logger.info("[MultiGPU TE] %s size %d: measured peak %.2f GiB on %s (stored for the next encode)",
                        model, size, peak / 2**30, dev)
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
