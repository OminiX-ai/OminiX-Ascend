#!/usr/bin/env python3
"""Measure one FP16 restore-and-add launch against ACLNN Unpermute + InplaceAdd.
The tensors are updated between replays so empty routes and stale tails are exercised."""

import argparse
import csv
import sys
import ctypes as c
import contextlib
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from compare_w4a16_mixed import (
    Buffers,
    Device,
    Ref,
    capture,
    check,
    launch,
    replay,
    upload,
)

H, K = 6144, 8


class Native(Ref):
    def prepare(self, x, ids, w, shared, y, m):
        t = self.tensor
        scalar = c.c_float(1.0)
        self.api.aclCreateScalar.restype = c.c_void_p
        v = c.c_void_p(self.api.aclCreateScalar(c.byref(scalar), 0))
        assert v
        self.data.append(scalar)
        self.guards.append((self.api.aclDestroyScalar, v))
        out = t(y, 1, (m, H))
        self.ops = [
            (
                "MoeTokenUnpermute",
                [
                    t(x, 1, (m * K, H)),
                    t(ids, 3, (m * K,)),
                    t(w, 1, (m, K)),
                    c.c_bool(False),
                    None,
                    out,
                ],
            ),
            ("InplaceAdd", [out, t(shared, 1, (m, H)), v]),
        ]
        self.workspace = self.mem.alloc(32 * 1024**2)

    def run(self):
        for name, values in self.ops:
            ws, ep = c.c_uint64(), c.c_void_p()
            check(
                getattr(self.api, "aclnn" + name + "GetWorkspaceSize")(
                    *values, c.byref(ws), c.byref(ep)
                ),
                name + " plan",
            )
            assert ws.value <= 32 * 1024**2
            check(
                getattr(self.api, "aclnn" + name)(
                    self.workspace, ws, ep, self.dev.stream
                ),
                name,
            )


def data(rows, mode, rng):
    # A top-8 group contributes about one expert per token per EP8 rank.
    count = {
        "full": rows * K,
        "empty": 0,
        "local": rows,
        "partial": (rows * K + 1) // 3,
        "one": 1,
    }[mode]
    values = rng.normal(size=(rows * K, H)).astype("f2")
    ids = rng.permutation(rows * K).astype("i")
    ids[ids >= count] = -1
    prob = rng.uniform(0, 2.5, size=(rows, K)).astype("f2")
    prob[ids.reshape(rows, K) < 0] = 0
    extra = rng.normal(size=(rows, H)).astype("f2")
    values.view("u2")[count:] = 0xFFFF
    sum_ = np.zeros((rows, H), "f4")
    for j in range(K):
        ix = ids[j::K]
        valid = ix >= 0
        sum_[valid] += values[ix[valid]].astype("f4") * prob[valid, j, None].astype(
            "f4"
        )
    expected = (sum_.astype("f2") + extra).view("u1").ravel()
    return (values, ids, prob, extra), expected


def case(dev, fn, m, args, emit):
    rng = np.random.default_rng(173755 + m)
    with Buffers(dev) as mem, contextlib.ExitStack() as stack:
        size = m * H * 2
        inputs, _ = data(m, "local", rng)
        ptrs = [mem.input(a) for a in inputs]
        ref, read_ref = mem.output(size, 0)
        out, read_out = mem.output(size, 1)
        op = Native(dev, mem)
        stack.callback(op.release)
        op.prepare(*ptrs, ref, m)
        width = 3072 if m <= 8 else 6144
        blocks = min(48, m * (H // width))

        def run():
            launch(dev, fn, blocks, [*ptrs, out, m, width])

        graphs = []
        repeat = min(args.repeat, 16384 // m)
        for operation in (op.run, run):
            operation()
            dev.sync()
            g = capture(dev, operation, repeat)
            stack.callback(dev.call, "aclmdlRIDestroy", g)
            graphs.append(g)
        for mode in args.modes:
            inputs, expected = data(m, mode, rng)
            for ptr, a in zip(ptrs, inputs):
                upload(dev, ptr, a)
            replay(dev, graphs[0])
            answer = read_ref()
            host = int(np.count_nonzero(answer != expected))
            if host:
                j = int(np.flatnonzero(answer != expected)[0])
                raise AssertionError(
                    ("native vs CPU", m, mode, host, j, answer[j], expected[j])
                )

            def verify():
                dev.call(
                    "aclrtMemset",
                    c.c_void_p(out),
                    c.c_size_t(size),
                    0xA5,
                    c.c_size_t(size),
                )
                replay(dev, graphs[1])
                actual = read_out()
                if not np.array_equal(answer, actual):
                    diff = np.flatnonzero(answer != actual)
                    j = diff[0]
                    raise AssertionError(
                        (m, mode, (width, blocks), diff.size, j, actual[j], answer[j])
                    )

            verify()
            samples = [[], []]
            for trial in range(args.trials):
                for i in (0, 1) if trial % 2 == 0 else (1, 0):
                    t = perf_counter_ns()
                    replay(dev, graphs[i])
                    samples[i].append((perf_counter_ns() - t) * 0.001 / repeat)
            verify()
            base, t = map(median, samples)
            emit(
                [
                    m,
                    mode,
                    width,
                    blocks,
                    size,
                    args.trials,
                    repeat,
                    round(base, 5),
                    round(t, 5),
                    round(base / t, 6),
                ]
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--device", type=int, default=7)
    p.add_argument(
        "--rows",
        nargs="+",
        type=int,
        default=[
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            21,
            23,
            24,
            25,
            31,
            32,
            33,
            41,
            47,
            48,
            49,
            63,
            64,
            65,
            79,
            95,
            96,
            97,
            111,
            127,
            128,
            129,
            143,
            159,
            160,
            161,
            191,
            192,
            193,
            223,
            239,
            255,
            256,
        ],
    )
    p.add_argument(
        "--modes", nargs="+", default=["local", "empty", "one", "partial", "full"]
    )
    p.add_argument("--trials", type=int, default=11)
    p.add_argument("--repeat", type=int, default=128)
    args = p.parse_args()
    if (
        not 1 <= min(args.rows) <= max(args.rows) <= 256
        or min(args.repeat, args.trials) < 1
    ):
        p.error("Use 1 to 256 rows and positive timing counts")
    emit = csv.writer(sys.stdout, lineterminator="\n").writerow
    emit(
        "m,mode,width,blocks,output_bytes,trials,repeat,native_us,combined_us,speedup".split(
            ","
        )
    )
    with Device(args.device) as dev:
        dev.lib.aclrtGetSocName.restype = c.c_char_p
        if dev.lib.aclrtGetSocName() != b"Ascend910B2":
            print("Skipping 910B2-specific restore and add", file=sys.stderr)
            return
        fn = dev.function(dev.load(args.image), "glm53_restore_add")
        for m in args.rows:
            case(dev, fn, m, args, emit)


if __name__ == "__main__":
    main()
