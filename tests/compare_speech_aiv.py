#!/usr/bin/env python3
"""Paired on-device tests for Qwen ASR and TTS, including mutated KV caches."""
import argparse
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, bits, measure


def kernel_pair(dev, bins, op):
    return [dev.function(b, 'qwen_fused_' + op + '_f16') for b in bins]


def attention(dev, bins, args, fused, cp=False):
    op = 'qk_rope_flashdecode' if fused else 'flash_decode_gqa'
    funcs = kernel_pair(dev, bins, op)
    rng = np.random.default_rng(1313)
    cases = [(1, 16, 8, 128, p) for p in (0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 128, 255, 512, 1023)]
    cases += [(b, 16, 8, 128, p) for b in (2, 4, 8, 16) for p in (1, 15, 63, 129)]
    cases += [(1, 8, 8, 128, 42), (4, 16, 4, 128, 33), (8, 16, 2, 128, 80)]
    if cp:
        funcs[1] = dev.function(bins[1], 'qwen_fused_qk_rope_flashdecode_f16_cp')
        cases = [(1, 16, 8, 128, pos) for pos in range(17)]
        op += '_cp'
    if not fused:
        cases += [(3, 12, 3, d, 58) for d in (16, 32, 48, 64, 80, 96, 112)]
    for batch, heads, kv, d, pos in cases:
        with Buffers(dev) as buf:
            def fp16(*shape):
                return rng.standard_normal(shape).astype(np.float16)
            slots = 17 if cp else pos + 4
            qkv = fp16(batch, heads + (2 * kv if fused else 0), d)
            k = fp16(batch, slots, kv, d)
            v = fp16(batch, slots, kv, d)
            p = np.zeros(16, np.int32)
            p[:batch] = np.maximum(0, pos - np.arange(batch) % 5)
            q = buf.input(qkv)
            meta = buf.input(p)
            if fused:
                angles = rng.standard_normal((slots, d))
                cos = buf.input(np.cos(angles).astype(np.float16))
                sin = buf.input(np.sin(angles).astype(np.float16))
                qw = buf.input(rng.uniform(.3, 1.3, d).astype(np.float32)) if pos % 3 else 0
                kw = buf.input(rng.uniform(.3, 1.3, d).astype(np.float32)) if pos % 5 else 0

            reads, runs = [], []
            for side, f in enumerate(funcs):
                out, read = buf.output(batch * heads * d * 2, side)
                kp, vp = buf.input(k), buf.input(v)
                if fused:
                    params = [q, qw, kw, cos, sin, meta, kp, vp, out]
                    # Read every KV element, including untouched slots past eos.
                    def read_cache(ptr, template):
                        import ctypes as c
                        a = np.empty_like(template)
                        dev.call('aclrtMemcpy', c.c_void_p(a.ctypes.data), c.c_size_t(a.nbytes),
                                 c.c_void_p(ptr), c.c_size_t(a.nbytes), 2)
                        return a.view(np.uint8).reshape(-1)
                    reads.append(lambda r=read, x=kp, y=vp: np.concatenate(
                        [r(), read_cache(x, k), read_cache(y, v)]))
                else:
                    params = [q, kp, vp, meta, out]
                    reads.append(read)
                params.extend([batch, heads, kv, d, slots])
                if fused:
                    params.append(bits(1e-6))
                params.append(bits(d ** -0.5))
                runs.append(dev.launch(f, min(48, batch * heads), params))
            name = f'{op},{batch},{heads},{kv},{d},{pos}'
            def validate(raw):
                values = raw[:batch * heads * d * 2].view(np.float16).reshape(batch, heads, d)
                if not np.isfinite(values).all():
                    raise AssertionError(f'nonfinite attention {name}')
                for b in range(batch):
                    if p[b] == 0:
                        val = qkv[b, -kv:] if fused else v[b, 0]
                        np.testing.assert_array_equal(values[b], val.repeat(heads // kv, axis=0))
            measure(name, runs, reads, min(60, max(3, 2048 // max(1, pos * batch))), args.trials, validate)


def encoder(dev, bins, args):
    op = 'enc_pack_pos'
    funcs = kernel_pair(dev, bins, op)
    rng = np.random.default_rng(2009)
    for d in (16, 1024, 1280, 2048):
        for t in (1, 37, 48, 97, 256, 512, 1024, 3584):
            with Buffers(dev) as buf:
                src = rng.normal(size=(t + 32, d)).astype(np.float16)
                pos = rng.normal(size=(128, d)).astype(np.float32)
                # Short clips interleave with silence. Include repeats, a
                # non-aligned tail, and discontinuities in both maps.
                row = np.arange(t, dtype=np.int32)
                items = np.stack([(row + 5) % t, np.minimum(row % 117, 100)], axis=1)
                items[row % 141 >= 105] = -1
                if t == 37:
                    items[:] = -1
                if t == 97:
                    items[::3, 0] = row[::-3]
                    items[::3, 1] = 5
                ids = np.full((t + 4, 2), -1, np.int32)
                ids[:t] = items  # Stock unconditionally reads four pairs.
                expected = (src[items[:, 0]].astype(np.float32) + pos[items[:, 1]]).astype(np.float16)
                expected[items[:, 0] < 0] = 0
                sp, pp = buf.input(src), buf.input(pos)
                runs, reads = [], []
                for side, fn in enumerate(funcs):
                    out, read = buf.output(expected.nbytes, side)
                    mp = buf.input(items if side else ids)
                    runs.append(dev.launch(fn, min(t, 48), [sp, pp, mp, out, t, d]))
                    reads.append(read)
                name = f'{op},{t},0,0,{d},0'

                def validate(raw):
                    np.testing.assert_array_equal(raw, expected.view(np.uint8).reshape(-1))
                measure(name, runs, reads, min(64, max(5, 16000000 // (t * d))), args.trials, validate)


def vocoder(dev, bins, args):
    op = 'qwen_fused_snake_beta_f32'
    funcs = [dev.function(b, op) for b in bins]
    rng = np.random.default_rng(219)
    cases = [(1, 1), (47, 255), (96, 8191), (97, 8193), (99, 16387), (1537, 103)]
    for initial in (32, 144, 384, 640):
        cases.extend((c, initial * scale) for c, scale in
                     [(1536, 1), (768, 8), (384, 40), (192, 160), (96, 480)])
    for c, t in cases:
        with Buffers(dev) as buf:
            x = rng.standard_normal((c, t)).astype(np.float32)
            x[:, ::271] = 0
            a = rng.uniform(.01, 8., c).astype(np.float32)
            ib = rng.uniform(.01, 4., c).astype(np.float32)
            inputs = [buf.input(arr) for arr in (x, a, ib)]
            runs, reads = [], []
            for side, fn in enumerate(funcs):
                out, read = buf.output(x.nbytes, side)
                runs.append(dev.launch(fn, min(48, c), inputs + [out, c, t]))
                reads.append(read)
            name = f'snake_beta,{c},0,0,{t},0'
            def validate(raw):
                actual = raw.view(np.float32).reshape(c, t)
                sample = x[:, ::127]
                ref = (sample + np.sin(sample * a[:, None]) ** 2 * ib[:, None])
                np.testing.assert_allclose(actual[:, ::127], ref, rtol=2e-5, atol=5e-5)
            measure(name, runs, reads, min(50, max(2, 48000000 // (c * t))), args.trials, validate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--group', choices=['all', 'cp', 'flash', 'rope', 'encoder', 'vocoder'], default='all')
    args = parser.parse_args()
    header = 'qwen_common/ascend_kernels/qwen_aiv_kernels_elf.h'
    print('kernel,batch,heads,kv_heads,dim,pos,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        bins = [dev.load(p / header) for p in (args.base, args.candidate)]
        if args.group in ('all', 'encoder'):
            encoder(dev, bins, args)
        if args.group in ('all', 'vocoder'):
            vocoder(dev, bins, args)
        if args.group in ('all', 'rope'):
            attention(dev, bins, args, True)
        if args.group in ('all', 'cp'):
            attention(dev, bins, args, True, cp=True)
        if args.group in ('all', 'flash'):
            attention(dev, bins, args, False)


if __name__ == '__main__':
    main()
