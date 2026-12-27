#!/usr/bin/env python3
"""Pair MiniMax H3 decoder kernels on a 910B, including short and partial windows."""
import argparse
import ctypes as c
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, bits, measure


def output_group(buf, side, sizes):
    pairs = [buf.output(size, side) if size else (0, None) for size in sizes]
    return [p for p, _ in pairs], lambda: np.concatenate([r() for _, r in pairs if r])


def norm(dev, libs, args):
    name = 'h3_dwd_rmsnorm_q8_f16'
    funcs = [dev.function(lib, name) for lib in libs]
    for t, d in [(1, 2048), (3, 32), (7, 736), (11, 1536), (13, 2048),
                 (30, 256), (48, 1024), (49, 3072), (121, 4096), (255, 512), (36, 2048),
                 (55, 2048), (484, 1536), (96, 2560), (671, 3584),
                 (577, 2048), (721, 2048), (4096, 2048), (8192, 2048), (2880, 2048), (16512, 2048)]:
        rng = np.random.default_rng(39 + t)
        x = rng.standard_normal((t, d), dtype=np.float32).astype(np.float16)
        if t == 2880 or t == 16512:
            # Model activations include small BF16-like values and outliers.
            x *= np.exp2(rng.integers(-15, 8, size=(t, 1))).astype(np.float16)
            x[:, ::113] *= 8
        if t > 1:
            x[0] = 0
        for flags in ((2, 4, 5, 7) if d == 2048 else (4, 7)):
            with Buffers(dev) as buf:
                delta = buf.input(rng.standard_normal((t, d), dtype=np.float32).astype(np.float16)) if flags & 1 else 0
                scale = buf.input(rng.uniform(-.1, .1, d).astype(np.float16)) if flags & 1 else 0
                weight = buf.input(rng.uniform(.1, 1.8, d).astype(np.float32))
                sizes = [x.nbytes if flags & 2 else 0, x.size if flags & 4 else 0,
                         ((t + 7) & ~7) * 4 if flags & 4 else 0]
                ops, reads, resets = [], [], []
                for side, fn in enumerate(funcs):
                    ptr, read_x = buf.output(x.nbytes, side)
                    resets.append(lambda p=ptr: dev.call('aclrtMemcpy', c.c_void_p(p), c.c_size_t(x.nbytes),
                                                         c.c_void_p(x.ctypes.data), c.c_size_t(x.nbytes), 1))
                    outputs, read = output_group(buf, side, sizes)
                    reads.append(lambda u=read_x, v=read: np.concatenate([u(), v()]))
                    params = [ptr, delta, scale, weight] + outputs + [t, d, bits(1.e-5), flags]
                    ops.append(dev.launch(fn, min(48, (t + 7) // 8), params))
                label = f'{name},{t},{d},0,{flags}'
                measure(label, ops, reads, max(2, min(60, 4000000 // (t * d))), args.trials, reset=resets)


def qkv(dev, libs, args):
    name = 'h3_dwd_qkv_rope_f16'
    funcs = [dev.function(lib, name) for lib in libs]
    for tokens, glob, heads in [(1, 0, 1), (0, 5, 4), (4, 5, 4), (31, 0, 7),
                                (32, 5, 8), (45, 5, 32), (47, 0, 3), (49, 5, 4),
                                (255, 10, 4), (1023, 5, 4), (1280, 5, 16),
                                (2048, 15, 32), (5712, 20, 4), (8192, 10, 8),
                                (32768, 40, 4), (65536, 45, 4)]:
        t = tokens + glob
        rng = np.random.default_rng(634 + t)
        q = rng.standard_normal((t, heads, 3, 64), dtype=np.float32).astype(np.float16)
        q[0, :1, :2, :] = 0
        theta = np.repeat(rng.uniform(-6., 6., (max(1, tokens), 24)), 2, axis=1)
        with Buffers(dev) as buf:
            inp = [buf.input(a) for a in (q, np.cos(theta).astype('f'), np.sin(theta).astype('f'))]
            ops, reads = [], []
            size = q.nbytes // 3
            for side, fn in enumerate(funcs):
                out, read = output_group(buf, side, [size] * 3)
                ops.append(dev.launch(fn, min(48, t), inp + out + [t, tokens, heads, bits(1.e-5)]))
                reads.append(read)

            def validate(x):
                np.testing.assert_array_equal(x[2 * size:].view(np.float16), q[:, :, 2, :].reshape(-1))

            label = f'{name},{t},{heads},{tokens},0'
            measure(label, ops, reads, min(75, max(2, 49000 // (t * heads))), args.trials, validate)


def gather(dev, libs, args):
    name = 'h3_dwd_window_gather_f16'
    funcs = [dev.function(lib, name) for lib in libs]
    for windows, width, heads in [(1, 1, 1), (1, 5, 4), (5, 5, 32), (8, 5, 4),
                                  (3, 10, 8), (1, 31, 4), (1, 32, 4), (1, 33, 4),
                                  (4, 137, 7), (32, 270, 4), (53, 97, 4),
                                  (5, 1280, 4), (5, 1290, 4), (15, 1290, 4),
                                  (1, 5712, 4), (3, 8195, 4), (1, 32768, 4),
                                  (3, 31, 36), (7, 1290, 32), (64, 1280, 4), (16, 8192, 4)]:
        t = windows * width
        rng = np.random.default_rng(104 + t)
        x = rng.integers(0, 65536, (t, heads, 64), dtype=np.uint16)
        idx = rng.integers(0, t, (windows, width), dtype=np.int32)
        idx[:, :width//2] = np.arange(width // 2)
        with Buffers(dev) as buf:
            src = [buf.input(x), buf.input(idx)]
            ops, reads = [], []
            for side, fn in enumerate(funcs):
                out, read = buf.output(x.nbytes, side)
                blocks = min(48, windows * ((width + 31) // 32 if side else 1))
                ops.append(dev.launch(fn, blocks, src + [out, t, windows, width, heads]))
                reads.append(read)

            def validate(y):
                actual = y.view(np.uint16).reshape(windows, heads, width, 64)
                np.testing.assert_array_equal(actual, x[idx].transpose(0, 2, 1, 3))

            label = f'{name},{windows},{heads},{width},0'
            measure(label, ops, reads, max(2, min(64, 9000 // t)), args.trials, validate)


def scatter(dev, libs, args):
    name = 'h3_dwd_window_scatter_q8_f16'
    funcs = [dev.function(lib, name) for lib in libs]
    for n, glob, heads, width in [(1, 0, 1, 1), (29, 5, 4, 8), (511, 5, 7, 127),
                                    (1280, 5, 8, 1280), (2570, 10, 32, 1280),
                                    (33, 0, 3, 11), (52, 5, 17, 31), (128, 5, 31, 128),
                                    (5712, 20, 4, 1280), (32768, 30, 4, 1280)]:
        rng = np.random.default_rng(987 + n)
        windows = (n + width - 1) // width
        rows = rng.permutation(windows * width)[:n].astype(np.int32)
        w = rng.standard_normal((windows, heads, width, 64), dtype=np.float32).astype(np.float16)
        g = rng.standard_normal((max(glob//5, 1), heads, 5, 64), dtype=np.float32).astype(np.float16)
        for flags in (1, 2, 3):
            pad = n + glob if flags == 2 else ((n + glob + 15) // 16) * 16
            size = pad * heads * 64
            with Buffers(dev) as buf:
                inp = [buf.input(a) for a in (w, g, rows)]
                ops, reads = [], []
                sizes = [size * (flags & 2), size * (flags & 1), 4 * pad * (flags & 1)]
                for side, fn in enumerate(funcs):
                    out, read = output_group(buf, side, sizes)
                    params = inp + out + [n, glob, pad, width, heads, flags]
                    ops.append(dev.launch(fn, min(48, (pad + 7) // 8), params))
                    reads.append(read)

                def validate(y):
                    if flags & 2:
                        actual = y[:2 * size].view(np.float16).reshape(pad, heads, 64)
                        np.testing.assert_array_equal(actual[:n], w[rows//width, :, rows%width, :])
                        gl = g.transpose(0, 2, 1, 3).reshape(-1, heads, 64)
                        np.testing.assert_array_equal(actual[n:n+glob], gl[:glob])
                        np.testing.assert_array_equal(actual[n+glob:], 0)

                label = f'{name},{n},{heads},{width},{flags}'
                measure(label, ops, reads, max(2, min(60, 49000 // (n * heads))), args.trials, validate)


def edge(dev, libs, args):
    name = 'h3_audio_edge_pad_f16'
    funcs = [dev.function(lib, name) for lib in libs]
    for bc, length, left, right in [(1, 1, 0, 0), (1, 24, 5, 6), (8, 32, 5, 5),
                                    (17, 63, 4, 9), (128, 128, 0, 7), (5, 719, 39, 0),
                                    (48, 512, 8, 8), (128, 2048, 5, 5),
                                    (16, 8193, 5, 6), (64, 32000, 3, 3),
                                    (128, 2038, 5, 5), (16, 8181, 5, 6), (2, 96000, 5, 5), (1, 127, 9001, 8193)]:
        rng = np.random.default_rng(424 + bc)
        x = rng.uniform(-2., 2., (bc, length)).astype(np.float16)
        expected = np.pad(x, ((0, 0), (left, right)), mode='edge').view(np.uint8).reshape(-1)
        with Buffers(dev) as buf:
            p = buf.input(x)
            ops, reads = [], []
            for side, fn in enumerate(funcs):
                out, read = buf.output(expected.size, side)
                ops.append(dev.launch(fn, min(48, bc), [p, out, bc, length, left, right]))
                reads.append(read)
            label = f'{name},{bc},{left},{length},{right}'
            # Scalar GM stores in the original can leave stale bytes when
            # different cores update neighboring rows. Time disjoint cache
            # lines only. Use an independent oracle for the remaining cases.
            if bc > 1 and (length + left + right) % 256:
                for repeat in (1, 3, 7):
                    ops[1](repeat)
                    np.testing.assert_array_equal(reads[1](), expected, err_msg=label)
                print(f'{label},{expected.size},0,0,0,,,', flush=True)
            else:
                measure(label, ops, reads, max(2, min(20, 32000 // length)), args.trials,
                        lambda y: np.testing.assert_array_equal(y, expected))


def act(dev, libs, args):
    name = 'h3_audio_act1d_f16'
    funcs = [dev.function(lib, name) for lib in libs]
    for b, ch, length in [(1, 1, 1), (1, 3, 2), (2, 1, 7), (1, 8, 31), (2, 35, 64),
                          (2, 48, 511), (2, 128, 512), (2, 7, 513), (2, 32, 1021),
                          (2, 12, 2047), (2, 12, 2048), (2, 12, 2049), (1, 1, 4097),
                          (2, 512, 310), (2, 256, 1550), (2, 128, 3100),
                          (2, 64, 6200), (2, 32, 12400), (2, 16, 24800),
                          (2, 8, 49600), (2, 8, 120000)]:
        rng = np.random.default_rng(72 + length)
        x = rng.normal(0., .6, size=b * ch * length + 32).astype(np.float16)
        x[-32:] = np.nan
        alpha = rng.uniform(.1, 5., (ch + 7) & ~7).astype(np.float32)
        beta = rng.uniform(.3, 3., alpha.shape).astype(np.float32)
        filters = rng.uniform(-.5, .5, (2, 16)).astype(np.float32)
        filters[:, 12:] = np.nan
        with Buffers(dev) as buf:
            inp = [buf.input(y) for y in (x, alpha, beta, *filters)]
            ops, reads = [], []
            for side, fn in enumerate(funcs):
                out, read = buf.output(b * ch * length * 2, side)
                tile = 2048 if side else 512
                blocks = min(48, b * ch * ((length + tile - 1) // tile))
                ops.append(dev.launch(fn, blocks, inp + [out, b, ch, length]))
                reads.append(read)
            label = f'{name},{b},{ch},{length},0'
            measure(label, ops, reads, max(2, min(35, 1800000 // (ch * length))), args.trials,
                    lambda y: np.testing.assert_equal(np.isfinite(y.view(np.float16)).all(), True))


def residual(dev, libs, args):
    name = 'h3_dwd_scale_res_f16'
    funcs = [dev.function(lib, name) for lib in libs]
    for rows, d in [(1, 16), (17, 128), (46, 1024), (49, 2048), (237, 768), (505, 4096),
                    (719, 2048), (1005, 2032), (2048, 2048), (4096, 2048), (8193, 2048)]:
        rng = np.random.default_rng(536 + d)
        x = rng.standard_normal((rows, d), dtype=np.float32).astype(np.float16)
        delta = rng.standard_normal(x.shape, dtype=np.float32).astype(np.float16)
        scale = rng.uniform(-.5, .5, d).astype(np.float16)
        expected = (x.astype('f') + delta.astype('f') * scale.astype('f')).astype('e')
        with Buffers(dev) as buf:
            inputs = [buf.input(v) for v in (delta, scale)]
            ops, reads, resets = [], [], []
            for side, fn in enumerate(funcs):
                ptr, read = buf.output(x.nbytes, side)
                resets.append(lambda p=ptr: dev.call('aclrtMemcpy', c.c_void_p(p), c.c_size_t(x.nbytes),
                                                     c.c_void_p(x.ctypes.data), c.c_size_t(x.nbytes), 1))
                ops.append(dev.launch(fn, min(rows, 48), [ptr] + inputs + [rows, d]))
                reads.append(read)
            label = f'{name},{rows},{d},0,0'
            measure(label, ops, reads, max(2, min(48, 4096 // rows)), args.trials,
                    lambda y: np.testing.assert_array_equal(y.view('e').reshape(rows, d), expected), resets)


def snake(dev, libs, args):
    name = 'h3_audio_snakebeta_f16'
    funcs = [dev.function(lib, name) for lib in libs]
    for b, ch, length in [(1, 1, 1), (2, 7, 15), (1, 1, 16), (1, 1, 8193),
                          (2, 1025, 33), (2, 8, 4096), (2, 32, 8192), (2, 4, 96000),
                          (2, 512, 310), (2, 256, 1550), (2, 128, 3100), (2, 64, 6200),
                          (2, 32, 12400), (2, 16, 24800), (2, 8, 49600), (2, 8, 120000)]:
        rng = np.random.default_rng(2024 + ch)
        x = rng.normal(0., .6, size=(b, ch, length)).astype(np.float16)
        alpha = rng.uniform(.1, 5., (ch + 7) & ~7).astype(np.float32)
        beta = rng.uniform(.3, 3., alpha.shape).astype(np.float32)
        with Buffers(dev) as buf:
            inp = [buf.input(y) for y in (alpha, beta)]
            ops, reads = [], []
            # The old kernel reads and writes a rounded-up channel length.
            # Give it explicitly padded rows, then compare only valid values.
            padded = np.pad(x, [(0, 0), (0, 0), (0, (-length) % 16)])
            for side, fn in enumerate(funcs):
                data = x if side else padded
                n = data.shape[-1]
                out, read = buf.output(data.nbytes, side)
                tiles = (n + 8191) // 8192 if side else 1
                ops.append(dev.launch(fn, min(48, b * ch * tiles), [buf.input(data)] + inp + [out, b, ch, n]))
                reads.append(lambda r=read: r().reshape(b, ch, -1)[:, :, :length * 2].reshape(-1))
            label = f'{name},{b},{ch},{length},0'
            if padded.shape == x.shape:
                measure(label, ops, reads, max(2, min(45, 2500000 // (ch * length))), args.trials)
            else:
                ops[0](1)
                ref = reads[0]()
                for repeat in (1, 2, 7):
                    ops[1](repeat)
                    np.testing.assert_array_equal(reads[1](), ref, err_msg=label)
                print(f'{label},{x.nbytes},0,0,0,,,', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    groups = (norm, qkv, gather, scatter, residual, snake, edge, act)
    parser.add_argument('--group', choices=['all'] + [g.__name__ for g in groups], default='all')
    args = parser.parse_args()
    print('kernel,rows,heads_or_width,length,flags,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        libs = [dev.load(p / 'minimax_h3/h3_dec_kernels_elf.h') for p in (args.base, args.candidate)]
        for group in groups:
            if args.group in ('all', group.__name__):
                group(dev, libs, args)


if __name__ == '__main__':
    main()
