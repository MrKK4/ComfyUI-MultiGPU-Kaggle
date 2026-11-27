"""H3 tensor-parallel shards for the H3 variants: dense int8 with an odd number of 256 rotation groups (H3-Tiny 14B:
ffn 9984 = 39 groups), HyperFlow low-rank blocks and mixed blocks. On CPU: the int8 kernel is replaced by its math
(per-256-group Hadamard on the input, then the stored weight), and the stored weights are pre-rotated, so a cut that
splits a rotation group gives a wrong result. Column-parallel outputs must reassemble and row-parallel partials must
sum to the unsplit linear, for both ranks loaded at once and for a single-rank reload."""
import ast
import contextlib
import json
import logging
import math
import threading
import time
import types
import unittest
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[1] / 'h3_tensor_parallel.py'
NAMES = {'_bounds', '_pick', '_LowRank', '_fp16', 'LINEARS', '_complete', '_bundle_lock', '_load_shards',
         '_load_shards_locked', '_lin', '_rows', '_shard_bytes'}
G = 256


def _hadamard(n):
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


H = _hadamard(G)


def rotate(x):   # per-256-group Hadamard along the last dim
    return (x.double().reshape(*x.shape[:-1], -1, G) @ H).reshape(x.shape)


def int8_linear(x, w, s, convrot, convrot_groupsize, input_act=None):
    assert convrot and convrot_groupsize == G
    if x.shape[-1] % G:
        raise AssertionError(f'input width {x.shape[-1]} splits a rotation group')
    if input_act == 'swiglu':
        gate, up = x.chunk(2, dim=-1)
        x = torch.nn.functional.silu(gate) * up
    return (rotate(x) @ (w.double() * s.double()).T).to(x.dtype)


def namespace():
    tree = ast.parse(SRC.read_text(encoding='utf-8'))
    body = [n for n in tree.body if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in NAMES)
            or (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) in NAMES for t in n.targets))]
    ns = {'torch': torch, 'json': json, 'time': time, 'threading': threading, 'HEAD': 128,
          'logger': logging.getLogger('test'), 'DEVICES': ('cpu', 'cpu'), '_SHARD_CACHE': {}, '_BUNDLE_LOCKS': {},
          'ck_cuda': types.SimpleNamespace(int8_linear=int8_linear),
          'comfy': types.SimpleNamespace(model_management=types.SimpleNamespace(free_memory=lambda *a, **k: None))}
    exec(compile(ast.Module(body=body, type_ignores=[]), 'h3-tp', 'exec'), ns)
    return ns


class Slice:
    def __init__(self, t):
        self.t = t

    def get_shape(self):
        return list(self.t.shape)

    def __getitem__(self, item):
        return self.t[item]


class File:
    def __init__(self, tensors, layers):
        self.t, self.layers = tensors, layers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def keys(self):
        return list(self.t)

    def get_tensor(self, k):
        return self.t[k]

    def get_slice(self, k):
        return Slice(self.t[k])

    def metadata(self):
        return {'_quantization_metadata': json.dumps({'layers': self.layers})}


HIDDEN, INNER, FFN = 256, 512, 768   # FFN: 3 rotation groups -> uneven 512 / 256 split, like H3-Tiny 14B


def checkpoint(layouts, seed=0):
    """layouts: per block, {linear: 'dense' | 'lowrank'}. Returns (tensors, layers, full weights per block)."""
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64) / math.sqrt(s[-1])
    tensors, layers, full = {}, {}, []
    dims = {'attn.qkv_proj': (3 * INNER, HIDDEN), 'attn.out_proj': (HIDDEN, INNER), 'mlp.fc1': (2 * FFN, HIDDEN),
            'mlp.fc2': (HIDDEN, FFN)}
    for i, layout in enumerate(layouts):
        p, ws = f'blocks.{i}.', {}
        for k, (out, inp) in dims.items():
            if layout[k] == 'dense':
                w = rnd(out, inp)
                tensors[p + k + '.weight'] = rotate(w).float()          # stored pre-rotated, like int8 convrot
                tensors[p + k + '.weight_scale'] = torch.ones(out, 1)
                layers[p + k] = {'format': 'int8_tensorwise', 'convrot': True}
            elif k == 'attn.qkv_proj':
                parts = []
                for q, r in (('attn.q_proj', 24), ('attn.k_proj', 16), ('attn.v_proj', 32)):
                    d, u = rnd(r, HIDDEN), rnd(INNER, r)
                    tensors[p + q + '.down.weight'], tensors[p + q + '.up.weight'] = d.bfloat16(), u.bfloat16()
                    parts.append(u.bfloat16().double() @ d.bfloat16().double())
                w = torch.cat(parts)
            else:
                r = 40
                d, u = rnd(r, inp), rnd(out, r)
                tensors[p + k + '.down.weight'], tensors[p + k + '.up.weight'] = d.bfloat16(), u.bfloat16()
                w = u.bfloat16().double() @ d.bfloat16().double()
            ws[k] = w
        for n in ('norm1', 'norm2', 'attn.q_norm', 'attn.k_norm'):
            tensors[p + n + '.weight'] = torch.ones(HIDDEN if n.startswith('norm') else 128)
        full.append(ws)
    return tensors, layers, full


D, L = 'dense', 'lowrank'
LAYOUTS = [dict.fromkeys(('attn.qkv_proj', 'attn.out_proj', 'mlp.fc1', 'mlp.fc2'), D),   # H3 / H3-Tiny block
           dict.fromkeys(('attn.qkv_proj', 'attn.out_proj', 'mlp.fc1', 'mlp.fc2'), L),   # HyperFlow low-rank block
           {'attn.qkv_proj': L, 'attn.out_proj': L, 'mlp.fc1': L, 'mlp.fc2': D},         # HyperFlow mixed blocks
           {'attn.qkv_proj': D, 'attn.out_proj': D, 'mlp.fc1': D, 'mlp.fc2': L}]


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.ns = namespace()
        self._dev = torch.cuda.device
        torch.cuda.device = lambda d: contextlib.nullcontext()
        self.tensors, layers, self.full = checkpoint(LAYOUTS)
        self.ns['open_weights'] = lambda path: File(self.tensors, layers)

    def tearDown(self):
        torch.cuda.device = self._dev

    def check(self, shards):
        ns, lin = self.ns, self.ns['_lin']
        x = torch.randn(7, HIDDEN, dtype=torch.float64).half()
        o = torch.randn(7, INNER, dtype=torch.float64).half()
        for i, ws in enumerate(self.full):
            sh = [shards[r][i] for r in (0, 1)]
            self.assertEqual(sh[0]['inner'] + sh[1]['inner'], INNER)
            # column-parallel qkv: each rank's q|k|v rows reassemble the full output
            got = [lin(x, s['qkv']).double() for s in sh]
            want = x.double() @ ws['attn.qkv_proj'].T
            parts = [g.split(s['inner'], -1) for g, s in zip(got, sh)]
            rebuilt = torch.cat([torch.cat([parts[0][j], parts[1][j]], -1) for j in range(3)], -1)
            torch.testing.assert_close(rebuilt, want, rtol=2e-2, atol=2e-2, msg=f'block {i} qkv')
            # row-parallel out_proj: partial sums over each rank's input columns
            (a0, b0), (a1, b1) = ns['_bounds'](INNER)
            got = lin(o[:, a0:b0], sh[0]['out']).double() + lin(o[:, a1:b1], sh[1]['out']).double()
            torch.testing.assert_close(got, o.double() @ ws['attn.out_proj'].T, rtol=2e-2, atol=2e-2, msg=f'block {i} out')
            # MLP: fc1 rows of each rank feed that rank's fc2 columns (swiglu fused), partials sum up
            got = sum(lin(lin(x, s['fc1']), s['fc2'], act='swiglu').double() for s in sh)
            gate, up = (x.double() @ ws['mlp.fc1'].T).chunk(2, -1)
            want = (torch.nn.functional.silu(gate) * up) @ ws['mlp.fc2'].T
            torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2, msg=f'block {i} mlp')
            self.assertGreater(ns['_shard_bytes'](sh[0]), 0)

    def test_bounds_cut_on_rotation_groups(self):
        b = self.ns['_bounds']
        self.assertEqual(b(7168), ((0, 3584), (3584, 7168)))      # H3 heads: unchanged halves
        self.assertEqual(b(14336), ((0, 7168), (7168, 14336)))    # H3 ffn: unchanged halves
        self.assertEqual(b(9984), ((0, 5120), (5120, 9984)))      # H3-Tiny 14B ffn: 20 / 19 groups

    def test_both_ranks(self):
        self.check(self.ns['_load_shards']('ckpt', len(LAYOUTS)))

    def test_single_rank_reload_reads_sliced(self):
        shards = self.ns['_load_shards']('ckpt', len(LAYOUTS))
        keep = [list(r) for r in shards]
        for rank in (0, 1):
            self.ns['_SHARD_CACHE']['ckpt'] = [list(keep[0]), list(keep[1])]
            self.ns['_SHARD_CACHE']['ckpt'][rank] = None
            self.check(self.ns['_load_shards']('ckpt', len(LAYOUTS)))

    def test_fp16_overflow_refused(self):
        with self.assertRaises(ValueError):
            self.ns['_fp16'](torch.tensor([1e6], dtype=torch.bfloat16), 'x')


if __name__ == '__main__':
    unittest.main()
