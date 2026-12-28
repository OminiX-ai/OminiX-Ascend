#!/usr/bin/env python3
"""Check Mistral 5 private operators and recurrent state tensors byte for byte."""
import argparse
from pathlib import Path
import numpy as np

from compare_model_aiv import Buffers, Device, bits, measure
from compare_qli_aiv import bf16


def gdp(dev, bins, args):
    name = 'm5_gdp_step_packed'
    funcs = [dev.function(b, name) for b in bins]
    for h in (5, 1, 6, 10, 20, 40):
        for t in (1, 4, 16, 65, 256):
            if h not in (5, 40) and t not in (1, 4, 16):
                continue
            for snaps in (0, 1):
                if snaps and (h * t > 3000):
                    continue
                rng = np.random.default_rng(9115 + h * t)
                conv = bf16(rng.normal(0, .7, (t, 704*h)))
                proj = bf16(rng.normal(0, .5, (t, 772*h)))
                a_log = rng.uniform(-2., 2., h).astype(np.float32)
                dt = rng.uniform(-2., .5, h).astype(np.float32)
                state = rng.normal(0, .05, (h, 64, 128)).astype(np.float32)
                if t > 1:
                    proj[1, 768*h:769*h] = bf16(np.linspace(-50., 50., h))
                    conv[1, :128] = 0
                    conv[1, 128*h:128*h+384] = 0
                with Buffers(dev) as buf:
                    inputs = [buf.input(a) for a in (conv, proj, a_log, dt, state)]
                    runs, reads = [], []
                    for side, f in enumerate(funcs):
                        y, read_y = buf.output(t * h * 64 * 2, side)
                        s, read_s = buf.output((t if snaps else 1) * state.nbytes, side)
                        params = inputs + [y, s, t, h, snaps, bits(-20.), bits(128 ** -.5)]
                        runs.append(dev.launch(f, min(48, 8*h), params))
                        reads.append(lambda u=read_y, v=read_s: np.concatenate([u(), v()]))
                    label = f'{name},{t},{h},{snaps}'
                    measure(label, runs, reads, min(60, max(2, 1600 // (t * h))), args.trials)


def wide(dev, bins, args):
    name = 'm5_wide_residual_fused'
    funcs = [dev.function(b, name) for b in bins]
    for t, d in ((1, 5632), (2, 5632), (4, 5632), (8, 5632), (48, 5632),
                 (96, 5632), (512, 5632), (3, 6144), (4, 1536), (7, 256), (2, 5599)):
        for flags in (0, 1, 3, 4, 5, 7):
            rng = np.random.default_rng(19 + t * d + flags)
            with Buffers(dev) as buf:
                def rand(shape):
                    return buf.input(bf16(rng.standard_normal(shape)))

                inputs = [rand((t, 3, d)), rand((t, d)) if flags & 1 else 0,
                          rand((t, d)) if flags & 2 else 0, rand(3) if flags & 1 else 0,
                          rand(3) if flags & 1 else 0, rand(3), rand(d),
                          rand(3) if flags & 4 else 0, rand(d) if flags & 4 else 0]
                runs, reads = [], []
                for side, fn in enumerate(funcs):
                    outputs = []
                    def output(count):
                        ptr, read = buf.output(count * t * d * 2, side)
                        outputs.append(read)
                        return ptr
                    params = inputs + [output(3) if flags & 1 else 0, output(1),
                                       output(1) if flags & 4 else 0, t, d,
                                       flags, bits(.25), bits(1e-5)]
                    runs.append(dev.launch(fn, min(t, 48), params))
                    reads.append(lambda parts=outputs: np.concatenate([r() for r in parts]))
                label = f'{name},{t},{d},{flags}'
                measure(label, runs, reads, min(50, max(3, 12000000 // (t * d))), args.trials)


def indexer(dev, bins, args):
    name = 'm5_dsa_indexer_reduce_f32'
    funcs = [dev.function(b, name) for b in bins]
    for t, n in ((1, 1), (3, 64), (4, 217), (1, 2047), (1, 2048), (4, 2049),
                 (4, 3072), (1, 8192), (48, 4096), (97, 12347), (4, 32768), (1, 131072)):
        rng = np.random.default_rng(9123 + n)
        with Buffers(dev) as buf:
            raw = bf16(rng.normal(0., 3., (t, 8, n)))
            logits = bf16(rng.normal(0., 1., (t, 8)))
            dots = buf.input(raw)
            weights = buf.input(logits)
            def fp32(v):
                return (v.astype(np.uint32) << 16).view(np.float32)

            reference = np.zeros((t, n), dtype=np.float32)
            for h in range(8):
                weight = fp32(logits[:, h:h+1]) * np.float32(.03125)
                reference += np.maximum(fp32(raw[:, h]), 0.) * weight
            for start in sorted({0, max(0, n - t), n // 3}):
                runs, reads = [], []
                for side, fn in enumerate(funcs):
                    out, read = buf.output(t * n * 4, side)
                    params = [dots, weights, out, t, n, start]
                    runs.append(dev.launch(fn, min(48, t * ((n + 2047) // 2048)), params))
                    reads.append(read)
                label = f'{name},{t},{n},{start}'
                def validate(data):
                    actual = data.view(np.float32).reshape(t, n)
                    for i, row in enumerate(actual):
                        np.testing.assert_array_equal(row[:start + i + 1], reference[i, :start + i + 1])
                        assert np.isneginf(row[start + i + 1:]).all(), label
                measure(label, runs, reads, min(64, max(3, 3000000 // (t*n))), args.trials, validate)


def experts(dev, bins, args):
    extended = args.group == 'gemv'
    suffixes = ('topk_w1_gemv', 'topk_w2_gemv')
    if not extended:
        suffixes = ('dequant_topk_rows', 'dequant_topk_w2_concat',
                    'dequant_expert_list_bf16') + suffixes
    for suffix in suffixes:
        name = 'm5_mxfp4_' + suffix
        funcs = [dev.function(b, name) for b in bins]
        w2 = 'w2' in suffix
        rows, width = (1536, 896) if w2 else (896, 1536)
        cases = [(1, 2, 64, 256), (1, 10, rows, width), (4, 10, rows, width),
                 (3, 8, 256, 1024), (6, 4, 512, 512)]
        if extended:
            cases = [(t, 10, rows, width) for t in (1, 4, 8, 2, 3, 7, 16)]
        for t, top, r, k in cases:
            rng = np.random.default_rng(272 + r + k)
            with Buffers(dev) as buf:
                e = top + 2
                raw = rng.integers(0, 256, (e, r, k // 2), dtype=np.uint8)
                scales = rng.integers(119, 125, (e, r, k // 32), dtype=np.uint8)
                w, s = buf.input(raw), buf.input(scales)
                ids = np.zeros((t, top), dtype=np.int32)
                for row in ids:
                    row[:] = rng.choice(e, top, replace=False)
                idptr = buf.input(ids)
                if suffix == 'topk_w1_gemv':
                    x = buf.input(bf16(rng.normal(0., .15, (t, k))))
                    tw = buf.input(rng.uniform(.01, .9, (t, top)).astype(np.float32))
                    inputs, tail = [x, w, s, idptr, tw], [t, top, r, k, bits(4.)]
                    count = t * top * r
                elif suffix == 'topk_w2_gemv':
                    x = buf.input(bf16(rng.normal(0., .15, (t, top, k))))
                    inputs, tail = [x, w, s, idptr], [t, top, r, k]
                    count = t * r
                elif suffix == 'dequant_expert_list_bf16':
                    inputs, tail = [w, s, idptr], [top, r, k]
                    count = top * r * k
                else:
                    inputs, tail = [w, s, idptr], [t - 1, top, r, k]
                    count = top * r * k
                runs, reads = [], []
                for side, fn in enumerate(funcs):
                    out, read = buf.output(2 * count, side)
                    runs.append(dev.launch(fn, 48, inputs + [out] + tail))
                    reads.append(read)
                label = f'{name},{t},{r},{k}'
                launches = max(4, 32 // t) if extended else max(2, min(35, 50000000 // (t * top * r * k)))
                measure(label, runs, reads, launches, args.trials)


def attention(dev, bins, args):
    name = 'm5_mqa_attn_vec_pos'
    funcs = [dev.function(b, name) for b in bins]
    for t, h, n in [(1, 5, 1), (1, 40, 7), (1, 40, 31), (1, 40, 32), (1, 40, 33),
                    (5, 5, 64), (3, 8, 127), (1, 40, 256), (4, 5, 1024),
                    (5, 8, 4097), (16, 5, 2048), (65, 5, 739)]:
        for flags in (0, 1, 2, 3):
            device_pos, sparse = flags & 2, flags & 1
            k_len = min(n, 2048) if sparse else n
            p0 = n - t
            rng = np.random.default_rng(82 + n * t)
            with Buffers(dev) as buf:
                def rand(shape):
                    return buf.input(bf16(rng.standard_normal(shape)))

                q, k, v = rand((t, h, 256)), rand((n, 256)), rand((n, 256))
                if sparse:
                    idx = rng.integers(-2, n + 1, size=(t, k_len), dtype=np.int32)
                    if t > 1:
                        idx[0, :] = -1
                        idx[1, :32] = n + 1
                        idx[-1, -1] = n - 1
                    topk = buf.input(idx)
                else:
                    topk = 0
                pos = buf.input(np.array([p0], dtype=np.int32)) if device_pos else 0
                runs, reads = [], []
                for side, fn in enumerate(funcs):
                    out, read = buf.output(t * h * 256 * 2, side)
                    params = [q, k, v, topk, pos, out, t, h, n, k_len,
                              0 if device_pos else p0, sparse, bits(1. / 16)]
                    runs.append(dev.launch(fn, min(48, t * h), params))
                    reads.append(read)
                label = f'{name},{t},{n},{flags}'
                measure(label, runs, reads, max(2, min(50, 60000 // (t * n))), args.trials)


def router(dev, bins, args):
    name = 'm5_moe_router_topk512'
    funcs = [dev.function(b, name) for b in bins]
    for rows in (1, 2, 4, 6, 16, 26, 48, 49, 128, 256, 383, 384, 385, 512, 1024, 2048):
        rng = np.random.default_rng(721 + rows)
        for mode in (('random', 'ties', 'extreme') if rows in (1, 4, 48, 385, 512) else ('random',)):
            x = rng.standard_normal((rows, 512), dtype=np.float32)
            bias = rng.uniform(-0.5, 0.5, 512).astype('f')
            if mode == 'ties':
                x[:] = np.round(x)
                x[0].fill(0.)
                bias.fill(0.)
            if mode == 'extreme':
                x *= 150.
                x[0].fill(-110.)
            for use_logits in (0, 1):
                scale = 2.5
                size = rows * 10 * 4

                def validate(data):
                    ids = data[:size].view('i').reshape(rows, 10)
                    weights = data[size:].view('f').reshape(rows, 10)
                    assert np.all((ids >= 0) & (ids < 512))
                    assert not np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
                    assert np.all(np.isfinite(weights)) and np.all(weights >= 0)
                    assert np.all((weights.view(np.uint32) & 65535) == 0)
                    if mode != 'extreme':
                        np.testing.assert_allclose(weights.sum(axis=1), scale, rtol=0.004)
                    if mode == 'ties':
                        np.testing.assert_array_equal(ids[0], np.arange(10))
                    if use_logits:
                        expected = np.argsort(-(x + bias), axis=1, kind='stable')[:, :10]
                        np.testing.assert_array_equal(ids, expected)

                with Buffers(dev) as mem:
                    inputs = [mem.input(x), mem.input(bias)]
                    runs, reads = [], []
                    for side, fn in enumerate(funcs):
                        ids, read_ids = mem.output(size, side)
                        w, read_w = mem.output(size, side)
                        values = inputs + [ids, w, rows, use_logits, bits(scale)]
                        runs.append(dev.launch(fn, min(48, rows), values))
                        reads.append(lambda i=read_ids, w=read_w: np.concatenate([i(), w()]))
                    label = f'{name},{rows},512,b{use_logits}-{mode}'
                    measure(label, runs, reads, min(80, 16384 // rows), args.trials, validate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--group', choices=['all', 'gdp', 'wide', 'indexer', 'experts', 'gemv', 'attention', 'router'], default='all')
    args = parser.parse_args()
    print('kernel,rows,heads_width_or_keys,flags_or_k,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        bins = [dev.load(p / 'mistral5_aiv_kernels.elf') for p in (args.base, args.candidate)]
        if args.group in ('all', 'gdp'):
            gdp(dev, bins, args)
        if args.group in ('all', 'wide'):
            wide(dev, bins, args)
        if args.group in ('all', 'indexer'):
            indexer(dev, bins, args)
        if args.group in ('all', 'experts', 'gemv'):
            experts(dev, bins, args)
        if args.group in ('all', 'attention'):
            attention(dev, bins, args)
        if args.group in ('all', 'router'):
            router(dev, bins, args)


if __name__ == '__main__':
    main()
