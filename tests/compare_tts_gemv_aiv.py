#!/usr/bin/env python3
"""Compare single-row speech projections including ASR vocabulary reductions."""
import argparse
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, bits, measure
from compare_moe_dispatch_aiv import launch, record


def case(dev, functions, n, k, flags, mode, trials, kernel="gemv"):
    # Old SwiGLU assumed at most 256 outputs per core and could write past
    # its local buffer. Use independent slices of the original below that
    # threshold, excluding the split calls from timing.
    split = (flags & 4) and n > 48 * 256
    with Buffers(dev) as buf:
        rng = np.random.default_rng(n + k + flags)
        rows = n * (2 if flags & 4 else 1)
        x = rng.standard_normal(k).astype('f2')
        res = rng.standard_normal(k).astype('f2')
        w = rng.integers(-127, 128, (rows, k), dtype=np.int8)
        sc = rng.uniform(.0001, .0005, rows).astype('f')
        if mode == 'zeros':
            x.fill(0)
            res.fill(0)
        if mode == 'signed':
            x[::2] = np.float16(-0.)
            sc[1::3] = np.float32(-0.)
            sc[2::3] = np.float32(0.)
        if mode == 'ties':
            x.fill(1)
            w.fill(0)
            sc.fill(np.float32(.0009765625))
            # Equal winners in different reduction lanes and tiles.
            for i in [13, 16, 63, 64, 88, 94, 127, 128, 255, 256]:
                w[i::512] = 2
        if mode == 'lane_ties':
            # Equal maxima across 16-, 64- and 256-element boundaries.
            x.fill(1)
            res.fill(0)
            w.fill(0)
            sc.fill(np.float32(.0009765625))
            for i in [15, 17, 64, 129, 135, 192, 215, 256, 768, 1024]:
                w[i::1088] = 3
        if mode == 'edge':
            x[::2] = (np.arange(0, k, 2, dtype='u2') % 1024).view('f2')
            res[::2] = np.float16(0)
            x[1::2] = np.float16(15.94)
            res[1::4] = np.float16(.00390625)
            res[3::4] = np.float16(-.00390625)
        xp = buf.input(x)
        residual = buf.input(res) if flags & 1 else 0
        gamma = buf.input(rng.uniform(.3, 1.7, k).astype('f')) if flags & 2 else 0
        weights = buf.input(w)
        scales = buf.input(sc)
        times, reads, graphs = [], [], []
        try:
            for side, fn in enumerate(functions):
                y, read = buf.output(48 * 32 if flags & 8 else n * (4 if flags & 32 else 2), side)
                extra = []

                def output(bit):
                    if flags & bit:
                        p, get = buf.output(k * 2, side)
                        extra.append(get)
                        return p
                    return 0
                res_out = output(1)
                norm = output(16)
                params = [xp, residual, res_out, gamma, norm, weights, scales, y, n, k, bits(1.e-6), flags]

                calls = [params]
                if not side and split:
                    calls = []
                    for start in range(0, n, 48 * 256):
                        end = min(n, start + 48 * 256)
                        a = np.r_[start:end, n + start:n + end]
                        calls.append(params[:5] + [buf.input(w[a]), buf.input(sc[a]),
                                                  y + 2 * start, end - start] + params[9:])

                def op():
                    for values in calls:
                        launch(dev, fn, 48, values)

                op()
                dev.sync()
                replay, graph = record(dev, op)
                graphs.append(graph)
                times.append(replay)

                def check_all(get=read, parts=extra):
                    val = get()
                    if flags & 8:
                        # The remainder of each 32-byte DMA block is unspecified.
                        val = val.reshape(48, 32)[:, :8].reshape(-1)
                    return np.concatenate([val] + [f() for f in parts])
                reads.append(check_all)

            label = f'{kernel},{mode},{n},{k},{flags}'
            if split:
                ref = reads[0]()
                np.testing.assert_array_equal(reads[1](), ref, err_msg=label)
                times[1](64)
                np.testing.assert_array_equal(reads[1](), ref, err_msg=label)
                print(f'{label},{ref.size},0,0,0,,,', flush=True)
            else:
                measure(label, times, reads, 64 if n >= 16384 else 192, trials)
        finally:
            for graph in graphs:
                dev.call('aclmdlRIDestroy', graph)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--trials', type=int, default=13)
    p.add_argument('--large', action='store_true')
    args = p.parse_args()
    if args.trials < 1:
        p.error('expected a positive trial count')
    print('kernel,case,n,k,flags,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        name = 'qwen_common/ascend_kernels/qwen_aiv_kernels_elf.h'
        bins = [dev.load(folder / name) for folder in (args.base, args.candidate)]
        functions = [dev.function(binary, 'qwen_fused_norm_gemv_i8_f16') for binary in bins]
        proj = dev.function(bins[1], 'qwen_cp_gemv_proj')
        for n, k in [(1024, 2048), (2048, 2048), (1024, 3072)]:
            for mode in ['random', 'edge', 'zeros', 'signed']:
                case(dev, [functions[0], proj], n, k, 0, mode, args.trials, 'cp_proj')
        cp = dev.function(bins[1], 'qwen_cp_gemv_1024')
        for n, flags in [(4096, 2), (4096, 3), (3072, 7), (2048, 3), (2048, 2)]:
            for mode in ['random', 'edge', 'zeros', 'signed']:
                case(dev, [functions[0], cp], n, 1024, flags, mode, args.trials, 'cp_norm')
        for n, k, flags in [(2048, 1024, 0), (4096, 1024, 3), (4096, 1024, 2),
                            (1024, 2048, 0), (3072, 1024, 7), (1024, 3072, 0),
                            (2048, 1024, 3), (4096, 2048, 2), (4096, 2048, 3),
                            (2048, 2048, 0), (6144, 2048, 7), (2048, 6144, 0),
                            (3072, 2048, 35), (3072, 2048, 11), (15104, 2048, 8),
                            (1024, 1024, 0), (48, 1024, 19), (1552, 1024, 3),
                            (2048, 4096, 0), (2048, 5120, 0), (16, 1024, 8),
                            (12304, 2048, 7), (25104, 1024, 6), (12288, 2048, 7),
                            (32000, 1024, 32), (32000, 1024, 0), (16, 2048, 23)]:
            case(dev, functions, n, k, flags, 'random', args.trials)
        for n, k, flags in [(1024, 1024, 19), (4096, 2048, 19), (3072, 1024, 7)]:
            case(dev, functions, n, k, flags, 'edge', args.trials)
            case(dev, functions, n, k, flags, 'zeros', args.trials)
            case(dev, functions, n, k, flags, 'signed', args.trials)
        for n in [16, 3072, 12304, 16384, 24592, 50160]:
            case(dev, functions, n, 2048, 7, 'signed', args.trials)
        for n in [1536, 3072, 6144, 12288, 16400, 32768]:
            case(dev, functions, n, 1024, 8, 'ties', args.trials)
            case(dev, functions, n, 1024, 8, 'lane_ties', args.trials)
        if args.large:
            for mode in ('random', 'ties', 'lane_ties', 'zeros', 'edge'):
                for flags in (8, 11):
                    case(dev, functions, 151936, 2048, flags, mode, args.trials)


if __name__ == '__main__':
    main()
