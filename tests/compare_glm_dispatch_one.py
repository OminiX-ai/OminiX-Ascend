#!/usr/bin/env python3
"""One-token EP8/EP16 correctness and launch times on GLM."""

import argparse
import contextlib
import csv
import ctypes as c
import sys
from pathlib import Path
from time import perf_counter_ns
from statistics import median
import numpy as np
from compare_w4a16_mixed import Buffers, Device, capture, replay, upload, launch

H = 6144


def case(dev, router, dispatch, fused, first, local, args, emit):
    rng = np.random.default_rng(4237887 + first + local)
    scale = int(np.float32(2.5).view("u4"))
    with Buffers(dev) as mem, contextlib.ExitStack() as stack:
        x = rng.integers(0, 65536, size=H, dtype="u2")
        xp = mem.input(x)
        logits = mem.input(np.zeros(256, "f2"))
        bias = mem.input(np.zeros(256, "f4"))
        choices, read_choices = mem.output(32, 0)
        sizes = (8 * H * 2, 32, local * 8, 16)

        bitmap = args.bitmap and local == 32
        extra = 32 if bitmap else 0
        got_sizes = (sizes[0], sizes[1], sizes[2] + extra, sizes[3])

        def new(side):
            vals = [mem.output(size, side) for size in (got_sizes if side else sizes)]
            return [v[0] for v in vals], lambda: [v[1]() for v in vals]

        (expanded, rowid, counts, masked), old = new(0)
        outputs, read = new(1)

        def baseline():
            launch(
                dev,
                router,
                1,
                [
                    logits,
                    bias,
                    choices,
                    0,
                    masked,
                    1,
                    256,
                    8,
                    first,
                    first + local,
                    scale + (3 << 32),
                ],
            )
            launch(
                dev,
                dispatch,
                1 + local // 8,
                [xp, choices, expanded, rowid, counts, 0, 1, first, first + local],
            )

        def run():
            launch(
                dev, fused, blocks, [logits, bias, xp, *outputs, first, local, scale | (int(bitmap) << 32)]
            )

        graphs = []
        for blocks in [0] + args.blocks:
            g = capture(dev, run if blocks else baseline, args.repeat)
            stack.callback(dev.call, "aclmdlRIDestroy", g)
            graphs.append(g)
        for kind in [
            "tie",
            "flat",
            "negative",
            "large",
            "bias",
            "empty",
            "one",
            "full",
        ] + ["random"] * args.random:
            logit_values = rng.normal(size=256).astype("f2")
            b = rng.normal(0, 0.0001, 256).astype("f4")
            if kind == "tie":
                logit_values[:] = 0
                b[:] = 0
            if kind == "flat":
                logit_values[:] = rng.integers(-1, 2, 256)
                b[:] = 0
            if kind == "negative":
                logit_values[:] = -100
                b[:] = rng.normal(size=256).astype("f4")
            if kind == "large":
                logit_values[:] = rng.uniform(-38, 38, 256)
                b[:] = 0
            if kind == "bias":
                logit_values[:] = 0
                b[:] = rng.normal(size=256).astype("f4")
            if kind in ["empty", "one", "full"]:
                b[first : first + local] = -4
                num = {"empty": 0, "one": 1, "full": 8}[kind]
                b[first + np.arange(num) * 2] = 4
            upload(dev, logits, logit_values)
            upload(dev, bias, b)
            replay(dev, graphs[0])
            expected = old()
            ids = read_choices().view("i4")
            assert len(set(ids)) == 8
            valid = (ids >= first) & (ids < first + local)
            take = sorted(ids[valid])
            live = len(take)
            ix = np.asarray([take.index(i) if i in take else -1 for i in ids], "i4")
            assert np.array_equal(expected[1].view("i4"), ix)
            assert np.array_equal(
                expected[2].view("i8"), np.bincount(ids[valid] - first, minlength=local)
            )
            assert np.array_equal(
                expected[0][: live * H * 2].view("u2"), np.tile(x, live)
            )

            def check(g):
                for ptr, size in zip(outputs, got_sizes):
                    dev.call(
                        "aclrtMemset",
                        c.c_void_p(ptr),
                        c.c_size_t(size),
                        0xA5,
                        c.c_size_t(size),
                    )
                replay(dev, g)
                y = read()
                lengths = (live * H * 2, *sizes[1:])
                for number, (a, b, m) in enumerate(zip(expected, y, lengths)):
                    bad = np.flatnonzero(a[:m] != b[:m])
                    assert not len(bad), (first, local, kind, number, len(bad), bad[:3])
                assert np.all(y[0][live * H * 2 :] == 0xA5)
                if bitmap:
                    present = sum(1 << int(i - first) for i in take)
                    assert y[2][local * 8 :].view("u8").tolist() == [present, 0, 0, 0]

            for g in graphs[1:]:
                check(g)
            samples = [[] for _ in graphs]
            for t in range(args.trials):
                seq = list(range(len(graphs)))
                off = t // 2 % len(seq)
                seq = seq[off:] + seq[:off]
                if t % 2:
                    seq.reverse()
                for j in seq:
                    start = perf_counter_ns()
                    replay(dev, graphs[j])
                    samples[j].append((perf_counter_ns() - start) * 0.001 / args.repeat)
            ns = median(samples[0])
            for blocks, g, z in zip(args.blocks, graphs[1:], samples[1:]):
                check(g)
                us = median(z)
                emit(
                    [
                        local,
                        first,
                        kind,
                        live,
                        blocks,
                        live * H * 2 + 32 + local * 8 + 16,
                        args.trials,
                        args.repeat,
                        round(ns, 5),
                        round(us, 5),
                        round(ns / us, 6),
                    ]
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("elf", type=Path)
    p.add_argument("--device", type=int, default=6)
    p.add_argument("--trials", type=int, default=11)
    p.add_argument("--repeat", type=int, default=96)
    p.add_argument("--random", type=int, default=4)
    p.add_argument("--blocks", type=int, nargs="+", default=[2])
    p.add_argument("--local", type=int, nargs="+", default=[32, 16])
    p.add_argument("--all", action="store_true")
    p.add_argument("--bitmap", action="store_true", help="also verify the 32-expert bitmap")
    args = p.parse_args()
    if min(args.repeat, args.trials) < 1 or args.random < 0:
        p.error("Need positive timing counts and a nonnegative random case count")
    assert set(args.local) <= {16, 32} and set(args.blocks) <= {1, 2, 4, 8}
    emit = csv.writer(sys.stdout, lineterminator="\n").writerow
    emit(
        "local,first,fixture,live,blocks,output_bytes,trials,repeats,control_us,dispatch_us,speedup".split(
            ","
        )
    )
    with Device(args.device) as dev:
        dev.lib.aclrtGetSocName.restype = c.c_char_p
        if dev.lib.aclrtGetSocName() != b"Ascend910B2":
            print("Skipping 910B2-specific one-token dispatch", file=sys.stderr)
            return
        ref = dev.load(args.elf)
        router = dev.function(ref, "glm53_fused_router_sigmoid")
        dispatch = dev.function(ref, "glm53_expand_small_f16")
        fused = dev.function(ref, "glm53_dispatch_one")
        for local in args.local:
            for first in (
                range(0, 256, local) if args.all else [0, 64, 128, 256 - local]
            ):
                case(dev, router, dispatch, fused, first, local, args, emit)


if __name__ == "__main__":
    main()
