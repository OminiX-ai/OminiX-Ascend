#!/usr/bin/env python3
"""Compare active expert rows with full-capacity activations. Guard every skipped byte."""
import argparse
import ctypes as c
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, check, measure
from compare_qli_aiv import bf16
from compare_moe_dispatch_aiv import Ref, launch, record


def clipped(ref, x, y):
    args = [x, None, c.c_int64(-1), c.c_double(1.), c.c_double(10.), c.c_double(0.), False, y]
    ws, executor = c.c_uint64(), c.c_void_p()
    check(ref.api.aclnnClippedSwigluGetWorkspaceSize(
        *args, c.byref(ws), c.byref(executor)), 'ClippedSwiglu setup')
    temp = ref.mem.alloc(ws.value) if ws.value else None
    check(ref.api.aclnnClippedSwiglu(temp, ws, executor, ref.dev.stream), 'ClippedSwiglu')


def case(dev, baseline, new, glm, rows, used, experts, mode, trials):
    n = 2048 if glm else 2304
    rng = np.random.default_rng(1011 + rows + used)
    counts = np.bincount(rng.integers(0, experts, size=used), minlength=experts).astype('q')
    x = rng.normal(0., 6., (rows, 2 * n)).astype('f')
    if mode == 'extreme':
        values = [-1000., -110., -90., -85., -81., -80., -50., -11., -10., 0., 10., 20., 500.]
        x[:, :n] = rng.choice(values, (rows, n))
    if mode == 'sweep':
        # Cover every finite BF16 gate encoding with different up values.
        vals = (np.arange(rows * n, dtype='u4') & 65535).astype('u2')
        x = bf16(x)
        legal = (vals & 0x7f80) != 0x7f80
        x[:, :n] = np.where(legal, vals, 0).reshape(rows, n)
    else:
        x = x.astype('e') if glm else bf16(x)
    prefix = used * n * 2
    with Buffers(dev) as mem:
        src, groups = mem.input(x), mem.input(counts)
        ref = Ref(dev, mem)
        ops, readers, graphs = [], [], []
        for side in range(2):
            dst, read = mem.output(rows * n * 2, side)
            if side:
                def op():
                    launch(dev, new, min(48, rows), [src, groups, dst, rows, experts])
            elif glm:
                def op():
                    launch(dev, baseline, min(48, rows), [src, dst, 0, 0, rows, n, 2])
            else:
                tx, ty = ref.tensor(src, 27, (rows, 2 * n)), ref.tensor(dst, 27, (rows, n))

                def op():
                    clipped(ref, tx, ty)

            op()
            dev.sync()
            replay, graph = record(dev, op)
            graphs.append(graph)
            ops.append(replay)

            def extract(fetch=read, candidate=side):
                data = fetch()
                if candidate:
                    np.testing.assert_array_equal(data[prefix:], 0xa5)
                return data[:prefix]

            readers.append(extract)
        name = 'glm53_routed_swiglu_f16' if glm else 'dsv41_routed_swiglu_bf16'
        try:
            measure(f'{name},{rows},{used},{experts},{mode}', ops, readers, 128, trials)
        finally:
            for graph in graphs:
                dev.call('aclmdlRIDestroy', graph)
            ref.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shared_elf', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--family', choices=['ds', 'glm', 'both'], default='both')
    parser.add_argument('--boundary', action='store_true')
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('expected a positive trial count')
    print('kernel,capacity,active,experts,mode,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        for glm in (False, True):
            if args.family != 'both' and (args.family == 'glm') != glm:
                continue
            prefix = 'glm53' if glm else 'dsv41'
            filename = prefix + '_aiv_kernels.elf'
            symbol = prefix + '_routed_swiglu_' + ('f16' if glm else 'bf16')
            new = dev.function(dev.load(args.candidate / filename), symbol)
            # The GLM model calls the shared FP16 implementation. Its private
            # SwiGLU divides the gate instead and can round differently.
            base = dev.function(dev.load(args.shared_elf), 'ominix_swiglu_quant_i8_f16') if glm else None
            groups, k = (32, 8) if glm else (48, 6)
            def run(capacity, active, count, mode='random'):
                case(dev, base, new, glm, capacity, active, count, mode, args.trials)

            if args.boundary:
                for t in (14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 26, 28, 32, 40, 48, 64):
                    for live in (k * t // 8, k * t):
                        run(t * k, live, groups, 'boundary')
                continue
            for t in (1, 2, 4, 6, 8, 16, 32, 64, 128, 192, 256, 512, 1024):
                typical = max(1, k * t // 8)
                for live in (0, typical, k * t) if t in (1, 8, 64) else (typical,):
                    run(t * k, live, groups)
            for t in (1, 32, 256):
                run(t * k, max(1, k * t // 16), groups // 2)
            for t, live in [(17, 7), (23, 49), (198, 95), (455, 167), (520, 809), (1165, 1631)]:
                run(t * k, live, groups, 'partial')
            run(96, 96, groups, 'extreme')
            if not glm:
                run(144, 144, groups, 'sweep')


if __name__ == '__main__':
    main()
