#!/usr/bin/env python3
"""Check VAE strip kernels against shipped kernels and CPU references."""
import argparse
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, c, measure


def upsample(dev, bins, args, residual):
    name = 'qimg21_fused_vae_' + ('dupup_add_f16' if residual else 'nearest2x_f16')
    funcs = [dev.function(b, name) for b in bins]
    for channels, height, width, split in [
        (8, 1, 2, 0), (4, 7, 13, 1), (12, 32, 16, 0),
        (24, 22, 56, 0), (24, 31, 56, 1), (64, 30, 84, 0),
        (24, 23, 100, 1), (32, 12, 1024, 1), (8, 7, 1280, 1),
        (1152, 20, 64, 0), (1152, 40, 128, 0), (576, 80, 256, 1),
        (288, 160, 512, 1),
    ]:
        if not residual:
            split = 0
        rng = np.random.default_rng(width + height + channels)
        in_channels = channels * (1 + split)
        x = rng.standard_normal((in_channels, height, width), dtype=np.float32).astype(np.float16)
        if split:
            expected = x.reshape(channels, 2, height, width).transpose(0, 2, 1, 3)
            expected = expected.reshape(channels, 2 * height, width)
        else:
            expected = np.repeat(x, 2, 1)
        expected = np.repeat(expected, 2, 2)
        if residual:
            y = rng.standard_normal(expected.shape, dtype=np.float32).astype(np.float16)
            expected += y

        def validate(arr):
            if not np.array_equal(expected.ravel(), arr.view(np.float16)):
                raise AssertionError(f'upsampling disagrees with CPU at {expected.shape}')

        with Buffers(dev) as mem:
            ptr = mem.input(x)
            ops, reads, reset = [], [], []
            for side, fn in enumerate(funcs):
                dst, read = mem.output(expected.nbytes, side)
                values = [ptr, dst, in_channels] + ([channels] if residual else []) + [height, width]
                ops.append(dev.launch(fn, min(channels * height, 48), values))
                reads.append(read)
                if residual:
                    reset.append(lambda p=dst: dev.call('aclrtMemcpy', c.c_void_p(p), c.c_size_t(y.nbytes),
                                                        c.c_void_p(y.ctypes.data), c.c_size_t(y.nbytes), 1))
            label = f'{name},{channels},{height},{width},{split}'
            if width % 16 or width > 1024:
                # The original skips these rows. Do not time a no-op.
                for _ in range(3):
                    if residual:
                        reset[1]()
                    ops[1](1)
                    validate(reads[1]())
                print(f'{label},cpu,{expected.nbytes},0,3,1,,,', flush=True)
            else:
                measure(label + ',paired', ops, reads, 3 if x.size > 1000000 else 12,
                        args.trials, validate, reset or None)


def norm(dev, bins, args):
    name = 'qimg21_fused_vae_rmsnorm_silu_f16'
    funcs = [dev.function(b, name) for b in bins]
    for channels, height, width, silu in [
        (144, 1, 8, 0), (32, 5, 51, 1), (144, 1, 16, 0), (16, 17, 16, 1),
        (1152, 15, 56, 1), (1152, 11, 84, 1), (1152, 20, 64, 1),
        (1152, 32, 64, 0), (1152, 48, 64, 1), (1152, 64, 64, 0), (1152, 64, 64, 1), (1152, 40, 128, 1), (1152, 48, 128, 1),
        (576, 61, 128, 1), (576, 80, 128, 1), (576, 96, 128, 1),
        (576, 80, 256, 1), (288, 160, 512, 1), (144, 256, 512, 1),
    ]:
        rng = np.random.default_rng(width + height + channels)
        pixels = height * width
        x = rng.standard_normal((channels, pixels), dtype=np.float32).astype(np.float16)
        x[:, 0] = 0
        gamma = rng.uniform(.75, 1.25, channels).astype(np.float32) * np.float32(np.sqrt(channels))
        # Each column is independent. Pad the stock kernel only, then crop.
        aligned = (pixels + 15) & ~15
        with Buffers(dev) as mem:
            g = mem.input(gamma)
            ops, reads = [], []
            for side, fn in enumerate(funcs):
                n = pixels if side else aligned
                src = mem.input(x if n == pixels else np.pad(x, ((0, 0), (0, n-pixels))))
                dst, read = mem.output(channels * n * 2, side)
                tile = 256
                if side:
                    tile = 64 if pixels <= 3072 else (128 if pixels <= 6144 else 256)
                blocks = min((n + tile - 1) // tile, 48)
                ops.append(dev.launch(fn, blocks, [src, g, dst, channels, n, silu]))
                reads.append(lambda f=read, n=n: f().reshape(channels, 2*n)[:, :2*pixels].ravel())
            label = f'{name},{channels},{height},{width},{silu}'
            if aligned == pixels:
                measure(label + ',paired', ops, reads, 3 if x.size > 1000000 else 12, args.trials)
            else:
                for _ in range(3):
                    for op in ops:
                        op(1)
                    if not np.array_equal(reads[0](), reads[1]()):
                        raise AssertionError(f'{label} differs from padded baseline')
                print(f'{label},padded,{x.nbytes},0,3,1,,,', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=9)
    parser.add_argument('--group', choices=['all', 'norm', 'nearest', 'residual'], default='all')
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    print('kernel,channels,height,width,flag,reference,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        bins = [dev.load(root / 'qwen_image21/qimg21_aiv_kernels_elf.h')
                for root in (args.baseline, args.candidate)]
        if args.group in ('all', 'norm'):
            norm(dev, bins, args)
        for group, residual in [('nearest', False), ('residual', True)]:
            if args.group in ('all', group):
                upsample(dev, bins, args, residual)


if __name__ == '__main__':
    main()
