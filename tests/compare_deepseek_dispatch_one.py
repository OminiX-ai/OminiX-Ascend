"""One-token EP8 correctness and launch times on DeepSeek."""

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

H = 5120
BLOCKS = 2


def case(dev, router, dispatch, fused, first, local, args, emit):
    rng = np.random.default_rng(4237887 + first + local)
    scale = int(np.float32(2.5).view("u4"))
    with Buffers(dev) as mem, contextlib.ExitStack() as stack:
        x = rng.integers(0, 65536, size=H, dtype="u2")
        xp = mem.input(x)
        logits = mem.input(np.zeros(384, "u2"))
        bias = mem.input(np.zeros(384, "f4"))
        choices, read_choices = mem.output(10304, 0)
        sizes = (6 * H * 2, 24, local * 8, 12)

        def new(side):
            vals = [mem.output(size, side) for size in sizes]
            return [v[0] for v in vals], lambda: [v[1]() for v in vals]

        (expanded, rowid, counts, masked), old = new(0)
        outputs, read = new(1)

        def baseline():
            launch(dev, router, 1, [logits, bias, xp, choices, 1, scale])
            launch(
                dev,
                dispatch,
                1 + local // 8,
                [choices, expanded, rowid, counts, masked, 1, first, first + local],
            )

        def run():
            launch(
                dev, fused, BLOCKS, [logits, bias, xp, *outputs, first, local, scale]
            )

        graphs = []
        for call in (baseline, run):
            g = capture(dev, call, args.repeat)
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
            logit_values = rng.normal(size=384).astype("f4")
            b = rng.normal(0, 0.0001, 384).astype("f4")
            if kind == "tie":
                logit_values[:] = 0
                b[:] = 0
            if kind == "flat":
                logit_values[:] = rng.integers(-1, 2, 384)
                b[:] = 0
            if kind == "negative":
                logit_values[:] = -100
                b[:] = rng.normal(size=384).astype("f4")
            if kind == "large":
                logit_values[:] = rng.uniform(-38, 38, 384)
                b[:] = 0
            if kind == "bias":
                logit_values[:] = 0
                b[:] = rng.normal(size=384).astype("f4")
            if kind in ["empty", "one", "full"]:
                b[first : first + local] = -16
                num = {"empty": 0, "one": 1, "full": 6}[kind]
                b[first + np.array([47, 0, 32, 31, 15, 9], dtype=int)[:num]] = 16
            upload(dev, logits, (logit_values.view("u4") >> 16).astype("u2"))
            upload(dev, bias, b)
            replay(dev, graphs[0])
            expected = old()
            ids = read_choices()[10240:10264].view("i4")
            assert len(set(ids)) == 6
            valid = (ids >= first) & (ids < first + local)
            take = sorted(ids[valid])
            live = len(take)
            if kind in ("empty", "one", "full"):
                assert live == num, (kind, live, num)
            ix = np.asarray([take.index(i) if i in take else -1 for i in ids], "i4")
            assert np.array_equal(expected[1].view("i4"), ix)
            assert np.array_equal(
                expected[2].view("i8"), np.bincount(ids[valid] - first, minlength=local)
            )
            assert np.array_equal(
                expected[0][: live * H * 2].view("u2"), np.tile(x, live)
            )

            def check(g):
                for ptr, size in zip(outputs, sizes):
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

            check(graphs[1])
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
            check(graphs[1])
            us = median(samples[1])
            emit(
                [
                    local,
                    first,
                    kind,
                    live,
                    BLOCKS,
                    live * H * 2 + 24 + local * 8 + 12,
                    args.trials,
                    args.repeat,
                    round(ns, 5),
                    round(us, 5),
                    round(ns / us, 6),
                ]
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "elf", type=Path, help="dsv41_aiv_kernels.elf from the current engine"
    )
    p.add_argument("--device", type=int, default=6)
    p.add_argument("--trials", type=int, default=11)
    p.add_argument("--repeat", type=int, default=96)
    p.add_argument(
        "--random",
        type=int,
        default=4,
        help="random cases per rank after eight structured inputs",
    )
    args = p.parse_args()
    assert args.random >= 0 and min(args.trials, args.repeat) > 0
    emit = csv.writer(sys.stdout, lineterminator="\n").writerow
    emit(
        "local,first,fixture,live,blocks,output_bytes,trials,repeats,control_us,dispatch_us,speedup".split(
            ","
        )
    )
    if not __debug__:
        raise RuntimeError("Assertions must be enabled for byte comparisons")
    with Device(args.device) as dev:
        dev.lib.aclrtGetSocName.restype = c.c_char_p
        assert dev.lib.aclrtGetSocName() == b"Ascend910B2"
        ref = dev.load(args.elf)
        router = dev.function(ref, "dsv41_fused_router_pack_ep8_bf16_384")
        dispatch = dev.function(ref, "dsv41_unpack_route_small_bf16")
        fused = dev.function(ref, "dsv41_dispatch_one")
        for first in range(0, 384, 48):
            case(dev, router, dispatch, fused, first, 48, args, emit)


if __name__ == "__main__":
    main()
