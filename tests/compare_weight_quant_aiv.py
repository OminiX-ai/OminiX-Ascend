#!/usr/bin/env python3
"""Check BF16 image and FP16/FP32 speech weight loading against FP32 scale + reciprocal + round-to-even."""
import argparse
from pathlib import Path
import statistics
import time

import numpy as np
from compare_model_aiv import Device, Buffers
from compare_qli_aiv import bf16


def convert(dev, fn, rows, cols, stride, offset, trials, kind):
    rng = np.random.default_rng(96765 + rows)
    x = rng.normal(size=(rows, stride)).astype('f')
    x[0] = 0
    if rows > 1:
        x[1, offset:offset+cols] = np.resize(np.array([
            127., -127., 0., .5, 1.5, -2.5, 3.5, 126.5], dtype='f'), cols)
    if rows > 2:
        x[2, offset:offset+cols] = np.linspace(-0.00003, 0.00003, cols, dtype='f')
    if kind == 'bf16':
        x = bf16(x)
        y = (x.astype('u4') << 16).view('f')
    else:
        if kind == 'f16':
            x = x.astype('f2')
            if rows >= 49 and cols >= 2048:
                # Cover all finite FP16 bit patterns and all subnormals.
                bits = np.arange(65536, dtype='u2').view('f2')
                x[3:35, offset:offset+2048] = np.where(np.isfinite(bits), bits, 0).reshape(32, 2048)
        elif rows >= 4:
            x[3] *= 1.e-18
        y = x.astype('f')
    y = y[:, offset:offset+cols]
    peaks = np.abs(y).max(axis=1)
    scales = peaks / np.float32(127.)
    if kind == 'bf16':
        scales[peaks == 0.] = np.float32(1.e-8)
    else:
        scales[peaks <= 1.e-12] = np.float32(1.)
    quant = np.rint(y * (np.float32(1.) / scales[:, None])).clip(-127, 127).astype('i1')
    with Buffers(dev) as mem:
        p = mem.input(x)
        q, read_q = mem.output(rows * cols, 0)
        s, read_s = mem.output(rows * 4, 0)
        run = dev.launch(fn, min(48, rows), [p + offset * x.itemsize, q, s, rows, cols, stride])

        def check():
            np.testing.assert_array_equal(read_s(), scales.view('B'))
            np.testing.assert_array_equal(read_q(), quant.view('B').ravel())

        run(1)
        check()
        times = []
        loops = max(2, min(32, (32 << 20) // (rows * cols)))
        for _ in range(trials):
            t = time.perf_counter()
            run(loops)
            times.append((time.perf_counter() - t) * 1e6 / loops)
        check()
        print(f'{kind},{rows},{cols},{stride},{offset},{rows * (cols+4)},0,{trials},{loops},{statistics.median(times):.3f}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('candidate', type=Path)
    p.add_argument('--speech', action='store_true')
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--trials', type=int, default=7)
    args = p.parse_args()
    print('dtype,rows,columns,stride,offset,bytes,differences,trials,launches,device_us')
    with Device(args.device) as dev:
        lib = dev.load(args.candidate)
        kinds = ['f16', 'f32'] if args.speech else ['bf16']
        for kind in kinds:
            name = f'qwen_weight_quant_{kind}_i8' if args.speech else 'qimg21_weight_quant_bf16_i8'
            fn = dev.function(lib, name)
            for n in (32, 1024, 2048, 3072, 4096, 6144, 7680, 8192, 12288):
                for rows in (1, 3, 47, 48, 49, 113):
                    convert(dev, fn, rows, n, n, 0, args.trials, kind)
            for stride in (4096, 12288):
                for tp in (2, 4):
                    for r in range(tp):
                        convert(dev, fn, 192, stride // tp, stride, r * stride // tp, args.trials, kind)
                convert(dev, fn, 2048, stride, stride, 0, args.trials, kind)


if __name__ == '__main__':
    main()
