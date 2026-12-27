#!/usr/bin/env python3
"""Compare fused Qwen TTS projections including residual, RMSNorm and SwiGLU."""
import argparse
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, bits, measure


def projections(dev, bins, args, gemv):
    name = 'qwen_fused_norm_gemv_i8_f16' if gemv else 'qwen_fused_norm_gemm_b_i8_f16'
    funcs = [dev.function(b, name) for b in bins]
    # flags are ADD_RES = 1, RMS = 2, SWIGLU = 4, ARGMAX = 8,
    # EMIT_NORM = 16 and OUT_F32 = 32.
    configs = [(1024, 1024, 0), (3072, 1024, 19), (2048, 1024, 6),
               (3072, 1024, 7), (1024, 3072, 0), (2048, 1024, 3),
               (4096, 2048, 2), (2048, 2048, 1), (4096, 2048, 19),
               (6144, 2048, 7), (2048, 6144, 0), (3072, 2048, 35),
               (1024, 2048, 0), (48, 1024, 3), (1552, 1024, 0)]
    if gemv:
        configs += [(3072, 2048, 11), (12928, 1024, 8)]
    rng = np.random.default_rng(377)
    for b in ([1] if gemv else [1, 2, 3, 4, 8, 12, 13, 16]):
        for n, k, flags in configs:
            # For B*K > 24576 the old kernel discarded normalization by
            # reloading unprocessed X. Check that case against exact
            # stock calls with smaller batches. Never time those as a pair.
            split = b * k > 24576 and not args.original_full_batch
            with Buffers(dev) as buf:
                def data(*shape):
                    return rng.standard_normal(shape).astype(np.float16)

                x = data(b, k)
                x[-1, :k // 2] = 0
                xp = buf.input(x)
                res = buf.input(data(b, k)) if flags & 1 else 0
                gamma = buf.input(rng.uniform(.3, 1.7, k).astype(np.float32)) if flags & 2 else 0
                rows = n * (2 if flags & 4 else 1)
                w = buf.input(rng.integers(-127, 128, (rows, k), dtype=np.int8))
                scales = buf.input(rng.uniform(.0001, .0005, rows).astype(np.float32))
                row_bytes = n * (4 if flags & 32 else 2)
                runs, reads = [], []
                for side, func in enumerate(funcs):
                    outputs = []
                    def output(size):
                        p, read = buf.output(size, side)
                        outputs.append(read)
                        return p
                    y = output(48 * 32 if flags & 8 else b * row_bytes)
                    res_out = output(b * k * 2) if flags & 1 else 0
                    norm_out = output(b * k * 2) if flags & 16 else 0

                    def run_group(start, count):
                        def sub(ptr):
                            return ptr + start * k * 2 if ptr else 0
                        params = [sub(xp), sub(res), sub(res_out), gamma, sub(norm_out),
                                  w, scales, y + start * row_bytes]
                        if not gemv:
                            params.append(count)
                        params.extend([n, k, bits(1e-6), flags])
                        return dev.launch(func, 48, params)

                    if split and not side:
                        step = 24576 // k
                        calls = tuple(run_group(j, min(step, b - j)) for j in range(0, b, step))
                        runs.append(lambda count, f=calls: [op(count) for op in f])
                    else:
                        runs.append(run_group(0, b))

                    def read_all(parts=outputs):
                        result = [f() for f in parts]
                        if flags & 8:
                            # Each 32-byte packet contains one value and one index.
                            result[0] = result[0].reshape(48, 32)[:, :8].reshape(-1)
                        return np.concatenate(result)

                    reads.append(read_all)
                label = f'{name},{b},{n},{k},{flags}'
                if split:
                    for op in runs:
                        op(1)
                    ref = reads[0]()
                    np.testing.assert_array_equal(reads[1](), ref, err_msg=label)
                    runs[1](7)
                    np.testing.assert_array_equal(reads[1](), ref, err_msg=label)
                    print(f'{label},{ref.size},0,0,0,,,', flush=True)
                else:
                    measure(label, runs, reads, max(8, min(50, 96000000 // (rows * k))), args.trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--group', choices=['all', 'gemv', 'gemm'], default='all')
    parser.add_argument('--original-full-batch', action='store_true',
                        help='Negative control. Expect the original kernel to fail for B=13, K=2048.')
    args = parser.parse_args()
    header = 'qwen_common/ascend_kernels/qwen_aiv_kernels_elf.h'
    print('kernel,batch,n,k,flags,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        bins = [dev.load(p / header) for p in (args.base, args.candidate)]
        if args.group in ('all', 'gemm'):
            projections(dev, bins, args, False)
        if args.group in ('all', 'gemv'):
            projections(dev, bins, args, True)


if __name__ == '__main__':
    main()
