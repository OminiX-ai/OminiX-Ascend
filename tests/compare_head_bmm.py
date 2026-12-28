#!/usr/bin/env python3
"""Compare 910B2 per-head projections to captured ACLNN graphs."""

import argparse
import ctypes as c
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from compare_model_aiv import Device, Options, check
from compare_w4a16_mixed import Buffers, capture, replay, upload
from compare_moe_dispatch_aiv import Ref, launch
from compare_qli_aiv import bf16


def load(dev, path, name, binary_magic):
    blob = path.read_bytes()
    handle = c.c_void_p()
    magic = (c.c_uint32 * 5)(2, binary_magic, 0, 0, 0)
    options = Options(c.addressof(magic), 1)
    dev.call(
        "aclrtBinaryLoadFromData",
        c.c_char_p(blob),
        c.c_size_t(len(blob)),
        c.byref(options),
        c.byref(handle),
    )
    dev.binaries.append((handle, blob))
    return dev.function(handle, name)


class Native(Ref):
    def prepare(self, x, w, y, m, h, k, n):
        self.args = [
            self.tensor(x, 27, (h, m, k) if k == 192 else (m, h, k)),
            self.tensor(w, 27, (h, k, n)),
            None,
            None,
            self.array(0, 1, 2) if k == 192 else self.array(1, 0, 2),
            self.array(0, 1, 2),
            self.array(1, 0, 2),
            c.c_int8(0),
            c.c_int32(1),
            self.tensor(y, 27, (m, h, n)),
        ]
        self.tmp = None
        self.capacity = 0

    def run(self):
        size, executor = c.c_uint64(), c.c_void_p()
        check(
            self.api.aclnnTransposeBatchMatMulGetWorkspaceSize(
                *self.args, c.byref(size), c.byref(executor)
            ),
            "descriptor",
        )
        if size.value > self.capacity:
            self.tmp = self.mem.alloc(size.value)
            self.capacity = size.value
        check(
            self.api.aclnnTransposeBatchMatMul(
                self.tmp, size, executor, self.dev.stream
            ),
            "native",
        )


def equal_bytes(x, y, what):
    if not np.array_equal(x, y):
        offsets = np.flatnonzero(x != y)[:5]
        raise AssertionError(
            f"{what} differs at {offsets} reference={x.flat[offsets]} test={y.flat[offsets]}"
        )


def compare(dev, native, run, args, setup, verify):
    graphs = []
    try:
        native.run()
        run()
        dev.sync()
        verify(0)
        for f in (native.run, run):
            graphs.append(capture(dev, f, args.repeat))
        for step in range(3):
            setup(step)
            for g in graphs:
                replay(dev, g)
            verify(step)
        times = [[], []]
        for i in range(args.trials):
            for j in (0, 1) if i % 2 == 0 else (1, 0):
                start = perf_counter_ns()
                replay(dev, graphs[j])
                times[j].append((perf_counter_ns() - start) / 1000 / args.repeat)
        verify(2)
        return tuple(map(median, times))
    finally:
        for g in graphs:
            dev.call("aclmdlRIDestroy", g)
        native.release()


def poison(dev, ptr, bytes_):
    count = c.c_size_t(bytes_)
    dev.call("aclrtMemset", c.c_void_p(ptr), count, 0xA5, count)


def project(dev, fn, m, h, k, n, args):
    rng = np.random.default_rng(624507 + 3 * k + h + m)
    shape = (h, m, k) if k == 192 else (m, h, k)
    tile = 129 if h == 8 and k == 512 or h == 16 and m > 32 else 256
    width, rows = (128, 64) if tile == 129 else (256, 32)
    grid = min(24, h * (n // width) * ((m + rows - 1) // rows))
    size = m * h * n * 2
    with Buffers(dev) as memory:
        x = memory.input(bf16(rng.standard_normal(shape, dtype="f4")))
        w = memory.input(bf16(rng.standard_normal((h, k, n), dtype="f4") * 0.014))
        ref, get_ref = memory.output(size, 0)
        out, get_out = memory.output(size, 1)
        op = Native(dev, memory)
        op.prepare(x, w, ref, m, h, k, n)

        def run():
            launch(dev, fn, grid, [x, w, out, m, h, k, grid, tile])

        def setup(step):
            if step:
                upload(
                    dev,
                    x,
                    bf16(
                        rng.standard_normal(shape, dtype="f4")
                        * (1 if step == 1 else 27)
                    ),
                )
            poison(dev, out, size)

        def verify(_):
            equal_bytes(get_ref(), get_out(), "absorbed projection")

        return tile, compare(dev, op, run, args, setup, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--device", type=int, default=7)
    p.add_argument("--trials", type=int, default=15)
    p.add_argument("--repeat", type=int, default=96)
    p.add_argument("--rows", type=int, nargs="+", default=list(range(1, 65)))
    args = p.parse_args()
    if not all(1 <= m <= 64 for m in args.rows) or min(args.repeat, args.trials) < 1:
        p.error("rows must be 1..64 and timing counts must be positive")

    print(
        "family,rows,heads,k,n,tile,trials,repeats,output_bytes,native_us,candidate_us,speedup"
    )

    def emit(kind, m, h, k, n, tile, times):
        old, new = times
        print(
            kind,
            m,
            h,
            k,
            n,
            tile,
            args.trials,
            args.repeat,
            m * h * n * 2 * 3,
            round(old, 4),
            round(new, 4),
            round(old / new, 6),
            sep=",",
            flush=True,
        )

    with Device(args.device) as dev:
        dev.lib.aclrtGetSocName.restype = c.c_char_p
        assert dev.lib.aclrtGetSocName() == b"Ascend910B2"
        fn = load(dev, args.directory / "heads.elf", "ominix_head_bmm", 0x41494343)
        for h in (8, 16):
            for k, n in ((192, 512), (512, 256)):
                for m in args.rows:
                    tile, times = project(dev, fn, m, h, k, n, args)
                    emit("heads", m, h, k, n, tile, times)


if __name__ == "__main__":
    main()
