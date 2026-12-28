#!/usr/bin/env python3
"""Check Mistral sparse decode, gather and score scaling against the original operators and NumPy."""
import argparse
import ctypes as c
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, check, measure
from compare_moe_dispatch_aiv import Ref, launch


def measured(dev, label, launches, reads, expected, n, trials):
    graphs, replays = [], []
    try:
        for emit in launches:
            emit()
            dev.sync()
            graph = c.c_void_p()
            dev.call('aclmdlRICaptureBegin', dev.stream, 1)
            for _ in range(n):
                emit()
            dev.call('aclmdlRICaptureEnd', dev.stream, c.byref(graph))
            graphs.append(graph)

            def replay(count, g=graph):
                # Each captured graph already contains n logical operations.
                assert count in (1, n)
                dev.call('aclmdlRIExecuteAsync', g, dev.stream)
                dev.sync()
            replays.append(replay)
        measure(label, replays, reads, n, trials,
                lambda x: np.testing.assert_array_equal(x.view('u2').reshape(expected.shape), expected))
    finally:
        for graph in graphs:
            dev.call('aclmdlRIDestroy', graph)


def aclnn(dev, mem, desc, scratch, name, *args):
    ws, executor = c.c_uint64(), c.c_void_p()
    check(getattr(desc.api, name + 'GetWorkspaceSize')(
        *args, c.byref(ws), c.byref(executor)), name + ' setup')
    if ws.value not in scratch:
        scratch[ws.value] = mem.alloc(ws.value) if ws.value else None
    check(getattr(desc.api, name)(scratch[ws.value], ws, executor, dev.stream), name)


def scale_decode(dev, fn, hq, n, trials):
    rng = np.random.default_rng(131 + n + hq)
    x = rng.normal(0, 11, size=(hq, n)).astype('f4').view('u4')
    x = (x >> 16).astype('u2')
    scale = np.float32(0.0625)
    expected = (x.astype('u4') << 16).view('f4') * scale
    with Buffers(dev) as mem, ExitStack() as cleanup:
        src = mem.input(x)
        desc = Ref(dev, mem)
        cleanup.callback(desc.release)
        t = desc.tensor
        inp = t(src, 27, x.shape)
        cast = t(mem.alloc(expected.nbytes).value, 0, x.shape)
        stock, r0 = mem.output(expected.nbytes, 0)
        new, r1 = mem.output(expected.nbytes, 1)
        baseline_output = t(stock, 0, x.shape)
        scratch = {}
        desc.api.aclCreateScalar.restype = c.c_void_p
        val = c.c_float(scale)
        scalar = c.c_void_p(desc.api.aclCreateScalar(c.byref(val), 0))
        assert scalar.value
        desc.guards.append((desc.api.aclDestroyScalar, scalar))

        def baseline():
            aclnn(dev, mem, desc, scratch, 'aclnnCast', inp, 0, cast)
            aclnn(dev, mem, desc, scratch, 'aclnnMuls', cast, scalar, baseline_output)

        def fused():
            tile = (256 if 512 <= n <= 4096 and n % 256 == 0 else
                    1024 if n > 4096 and n % 1024 == 0 else n)
            parts = hq * (n // tile)
            launch(dev, fn, min(parts, 48), [src, 0, new, 1, parts, tile, tile - 1, int(scale.view('u4'))])

        measured(dev, f'scale,{hq},{n},0,0', [baseline, fused], [r0, r1],
                 expected.view('u2'), max(4, min(48, 30000000 // expected.nbytes)), trials)


def gather(dev, fns, n, width, offset, trials):
    rng = np.random.default_rng(777 + n + width)
    x = rng.integers(0, 65536, size=(n + 1, width), dtype='u2')
    ids = rng.integers(0, len(x), size=n + offset, dtype='i4')
    if n > 2:
        ids[offset:offset + 3] = [n, 0, n]
    with Buffers(dev) as mem:
        src, oi = mem.input(x), mem.input(ids)
        launches, reads = [], []
        for k, fn in enumerate(fns):
            out, read = mem.output(n * width * 2, k)
            values = [src, oi, out, offset, n, width]
            launches.append(lambda f=fn, v=values: launch(dev, f, min(n, 48), v))
            reads.append(read)
        measured(dev, f'gather,{n},{width},{offset},1', launches, reads, x[ids[offset:]],
                 max(4, min(64, 90000000 // x.nbytes)), trials)


def gather_kv(dev, fns, cap, n, trials):
    # Cache length and selected rows are independent. Include repeated indices
    # and IDs at the edges of a long cache.
    rng = np.random.default_rng(117 + n + cap)
    width = 256
    x = rng.integers(0, 65536, size=(2, cap, width), dtype='u2')
    ids = rng.integers(0, cap, size=n, dtype='i8')
    if n >= 3:
        ids[:3] = [cap - 1, 0, cap - 1]
    with Buffers(dev) as mem, ExitStack() as cleanup:
        k, v, oi = mem.input(x[0]), mem.input(x[1]), mem.input(ids)
        size = n * width * 2
        k0, r0 = mem.output(size, 0)
        v0, r1 = mem.output(size, 0)
        k1, r2 = mem.output(size, 1)
        v1, r3 = mem.output(size, 1)
        desc = Ref(dev, mem)
        cleanup.callback(desc.release)
        orig = desc.tensor(oi, 9, (1, n))
        cast = mem.alloc(n * 4)
        dest = desc.tensor(cast.value, 3, (1, n))
        scratch = {}

        def baseline():
            aclnn(dev, mem, desc, scratch, 'aclnnCast', orig, 3, dest)
            launch(dev, fns[0], min(n, 48), [k, cast.value, k0, 0, n, width])
            launch(dev, fns[0], min(n, 48), [v, cast.value, v0, 0, n, width])

        def pair():
            launch(dev, fns[1], min(n, 48), [k, v, oi, k1, v1, n])

        measured(dev, f'gather_kv,{n},{width},{cap},1', [baseline, pair],
                 [lambda: np.concatenate((r0(), r1())), lambda: np.concatenate((r2(), r3()))],
                 x[:, ids], max(4, min(64, 90000000 // (2 * size))), trials)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('shared', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--trials', type=int, default=13)
    p.add_argument('--group', choices=['all', 'gather', 'kv', 'scale'], default='all')
    args = p.parse_args()
    if args.trials < 1:
        p.error('--trials must be positive')
    print('kernel,rows,width,capacity_or_offset,indexed,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        if args.group in ('gather', 'all'):
            fns = [dev.function(dev.load(args.shared), 'ominix_gather_rows_bf16'),
                   dev.function(dev.load(args.candidate / 'mistral5_aiv_kernels.elf'), 'm5_gather_rows_bf16')]
            for width in (256, 1536):
                for n in (96, 97, 128, 256, 512, 1024, 1536, 2048, 4096, 5120, 6145, 8192):
                    for offset in (0, 13):
                        gather(dev, fns, n, width, offset, args.trials)

        if args.group in ('kv', 'all'):
            fns = [dev.function(dev.load(args.shared), 'ominix_gather_rows_bf16'),
                   dev.function(dev.load(args.candidate / 'mistral5_aiv_kernels.elf'), 'm5_gather_kv_bf16')]
            for cap in (4096, 32768, 131072):
                for n in (1, 31, 48, 49, 256, 512, 1024, 2048, 4096):
                    gather_kv(dev, fns, cap, n, args.trials)

        if args.group in ('scale', 'all'):
            fn = dev.function(dev.load(args.shared), 'ominix_scale_causal_mask_f32')
            for hq in (4, 8, 16, 32):
                for n in (32, 33, 123, 511, 512, 1000, 1024, 1536, 2047, 2048, 4096, 8191, 8192, 8193, 32768):
                    scale_decode(dev, fn, hq, n, args.trials)


if __name__ == '__main__':
    main()
