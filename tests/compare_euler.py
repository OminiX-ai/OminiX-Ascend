"""Check Euler updates with unaligned element counts and a padded reference allocation."""
import argparse
import csv
import ctypes as c
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from compare_model_aiv import Device, Buffers
from compare_moe_dispatch_aiv import launch
from compare_w4a16_mixed import upload, capture, replay

SIZES = sorted(set([*range(1, 34), 127, 128, 129, 2047, 2048, 2049, 4081, 4088,
                    4095, 4096, 4097, 8191, 8192, 8193, 32768, 50176, 100352,
                    196607, 196608, 196609, 262144, 393219, 524288, 1048576,
                    1048581, 2097152, 4194304, 4194311]))
TIMED = {4096, 8193, 32768, 50176, 100352, 196608, 196609, 262144, 524288,
         1048576, 1048581, 2097152, 4194304, 4194311}


def test(dev, fns, half, n, args, emit):
    size = n + 32
    with Buffers(dev) as mem, ExitStack() as stack:
        x, get_x = mem.output(size * 4, 0)
        y, get_y = mem.output(size * 2, 1)
        ty = 'f2' if half else 'f4'
        raw = np.zeros(size, dtype='f4')
        raw[n:] = 17
        val = np.full(size, 2, dtype=ty)
        rnd = np.full(size, -21, dtype='f2')
        pred = mem.input(val)
        coeff = 0x3e000000
        spec = ([x, pred, y] if half else [x, pred]) + [n, coeff]

        def op(tag):
            fn, tile, fixed = fns[tag]
            blocks = 48 if fixed else min(48, (n + tile - 1) // tile)
            launch(dev, fn, blocks, spec)

        results = {}
        rng = np.random.default_rng(5412 + n)
        for tag in fns:
            results[tag] = [0, 0, 0]
        for step in range(3):
            # Inputs and products are exactly representable in float32.
            # Include half-way values for the final round to float16.
            raw[:n] = rng.integers(-4096, 4097, n).astype('f4') * (2.0 ** -10)
            val[:n] = (rng.integers(-128, 129, n) * (2.0 ** -6)).astype(ty)
            upload(dev, pred, val)
            expected = raw[:n] + val[:n].astype('f4') * np.float32(.125)
            rounded = expected.astype('f2')
            for tag in fns:
                upload(dev, x, raw)
                if half:
                    upload(dev, y, rnd)
                op(tag)
                dev.sync()
                got = get_x().view('f4')
                bad = np.count_nonzero(got[:n].view('u4') != expected.view('u4'))
                tail = np.count_nonzero(got[n:] != raw[n:])
                tail16 = 0
                if half:
                    out = get_y().view('f2')
                    bad += np.count_nonzero(out[:n].view('u2') != rounded.view('u2'))
                    tail16 = np.count_nonzero(out[n:] != rnd[n:])
                assert not bad, (tag, n, step, bad)
                if not tag.startswith('old_'):
                    assert not (tail or tail16), (tag, n, step, tail, tail16)
                results[tag][0] += (6 if half else 4) * n
                results[tag][1] += tail
                results[tag][2] += tail16
        times = {tag: [] for tag in fns}
        repeats = 0
        if n in TIMED and args.trials:
            repeats = 100 if n <= 524288 else 40
            graphs = {}
            val.fill(0)
            upload(dev, pred, val)
            for tag in fns:
                graph = capture(dev, lambda: op(tag), repeats)
                stack.callback(dev.call, "aclmdlRIDestroy", graph)
                replay(dev, graph)
                graphs[tag] = graph
            versions = list(fns)
            for trial in range(args.trials):
                i = trial // 2 % len(versions)
                order = versions[i:] + versions[:i]
                if trial % 2:
                    order.reverse()
                for tag in order:
                    t = perf_counter_ns()
                    replay(dev, graphs[tag])
                    times[tag].append((perf_counter_ns() - t) * 1e-3 / repeats)
        for tag, acc in results.items():
            samples = times[tag]
            emit(['f16' if half else 'f32', n, tag, *acc, len(samples), repeats,
                  round(median(samples), 6) if samples else ''])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('engine', type=Path)
    ap.add_argument('shared', type=Path)
    ap.add_argument('--old-engine', type=Path)
    ap.add_argument('--old-shared', type=Path)
    ap.add_argument('--device', type=int, default=7)
    ap.add_argument('--trials', type=int, default=16)
    ap.add_argument('--only', choices=['f16', 'f32'])
    args = ap.parse_args()
    assert __debug__ and args.trials >= 0 and bool(args.old_shared) == bool(args.old_engine)
    with Device(args.device) as dev:
        dev.lib.aclrtGetSocName.restype = c.c_char_p
        assert dev.lib.aclrtGetSocName() == b'Ascend910B2'
        emit = csv.writer(sys.stdout, lineterminator='\n').writerow
        emit('dtype,count,arm,checked_bytes,tail_f32,tail_f16,trials,repeat,us'.split(','))
        for half in (False, True):
            ty = 'f16' if half else 'f32'
            if args.only and args.only != ty:
                continue
            fns = {}

            def pair(eng, aiv, before):
                name = 'old_' if before else 'new_'
                host = 'qwen_image21/qimg21' if half else 'minimax_h3/h3'
                private = dev.load(eng / (host + '_aiv_kernels_elf.h'))
                common = dev.load(aiv / 'prebuilt/dav-c220-vec/ominix_aiv_kernels.elf')
                sym = '_euler_step_' + ty
                fns[name + 'shared'] = (dev.function(common, 'ominix' + sym), 4096 if before else 8192, False)
                fns[name + 'private'] = (dev.function(private, host.split('/')[1] + sym), 4096, True)

            if args.old_engine:
                pair(args.old_engine, args.old_shared, True)
            pair(args.engine, args.shared, False)
            for n in SIZES:
                test(dev, fns, half, n, args, emit)


if __name__ == '__main__':
    main()
