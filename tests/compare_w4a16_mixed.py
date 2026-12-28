#!/usr/bin/env python3
"""Check mixed W4A16 graphs against ACLNN with changing expert counts on 910B2."""

import argparse
import ctypes as c
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from compare_model_aiv import Device, Options, check
from compare_model_aiv import Buffers as GuardedBuffers
from compare_moe_dispatch_aiv import Ref, launch
from compare_qli_aiv import bf16


class Buffers(GuardedBuffers):
    def alloc(self, size):
        ptr = c.c_void_p()
        self.dev.call("aclrtMalloc", c.byref(ptr), c.c_size_t(size), 0)
        self.pointers.append(ptr)
        return ptr


class Grouped(Ref):
    """One dense list entry per argument, packed ND INT4, group type 1."""

    def group(self, *args):
        data = None
        if args:
            entry = self.tensor(*args)
            data = (c.c_void_p * 1)(entry)
            self.data.append(data)
        result = c.c_void_p(self.api.aclCreateTensorList(data, c.c_uint64(bool(args))))
        if not result:
            raise ValueError("aclCreateTensorList returned null")
        if args:
            self.guards.pop()  # The list now owns the tensor.
        self.guards.append((self.api.aclDestroyTensorList, result))
        return result

    def prepare(self, x, w, coeff, counts, out):
        self.api.aclCreateTensorList.restype = c.c_void_p
        group = self.group
        self.args = [
            group(*x),
            group(*w),
            group(),
            group(),
            group(),
            group(*coeff),
            group(),
            group(),
            self.tensor(*counts),
            group(),
            group(),
            group(),
            c.c_int64(2),
            c.c_int64(0),
            c.c_int64(1),
            c.c_int64(0),
            None,
            group(*out),
            group(),
            group(),
        ]
        self.tmp = None
        self.size = None

    def run(self):
        size, exe = c.c_uint64(), c.c_void_p()
        check(
            self.api.aclnnGroupedMatmulV5GetWorkspaceSize(
                *self.args, c.byref(size), c.byref(exe)
            ),
            "GroupedMatmulV5 setup",
        )
        if self.size is None:
            self.size = size.value
            self.tmp = self.mem.alloc(size.value) if size.value else None
        assert self.size == size.value
        check(
            self.api.aclnnGroupedMatmulV5(self.tmp, size, exe, self.dev.stream),
            "GroupedMatmulV5",
        )


def load(dev, elf):
    blob = elf.read_bytes()
    handle = c.c_void_p()
    magic = (c.c_uint32 * 5)(2, 0x43554245, 0, 0, 0)
    options = Options(c.addressof(magic), 1)
    dev.call(
        "aclrtBinaryLoadFromData",
        c.c_char_p(blob),
        c.c_size_t(len(blob)),
        c.byref(options),
        c.byref(handle),
    )
    dev.binaries.append((handle, blob))
    return dev.function(handle, "ominix_routed_w4a16")


def upload(dev, dst, array):
    data = np.ascontiguousarray(array)
    size = c.c_size_t(data.nbytes)
    dev.call(
        "aclrtMemcpy", c.c_void_p(dst), size, c.c_void_p(data.ctypes.data), size, 1
    )


def capture(dev, run, repeat):
    graph = c.c_void_p()
    dev.call("aclmdlRICaptureBegin", dev.stream, 1)
    for _ in range(repeat):
        run()
    dev.call("aclmdlRICaptureEnd", dev.stream, c.byref(graph))
    return graph


def replay(dev, graph):
    dev.call("aclmdlRIExecuteAsync", graph, dev.stream)
    dev.sync()


def distributions(cap, experts, rng):
    # Change counts without recapturing, including a previously full group
    # that becomes empty and a smaller total on the next execution.
    for m in (0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128):
        if m <= cap:
            counts = np.zeros(experts, "i8")
            counts[-1] = m
            yield "last", counts
    # A hot expert can take one row per token. Include tile transitions
    # with a nonzero row base, down to just one remaining row.
    hot = cap // (6 if experts == 48 else (3 if experts == 16 else 8))
    for m in sorted({129, 255, 256, 257, 384, 512, hot}):
        if 128 < m <= hot:
            counts = np.zeros(experts, "i8")
            counts[0], counts[experts // 2], counts[-1] = 7, m, 1
            yield "hot", counts
    for m in (min(3 if experts == 16 else 6, cap), cap // 8, cap // 2, cap, 1, 0):
        yield (
            "routed",
            np.bincount(rng.integers(0, experts, m), minlength=experts).astype("i8"),
        )


def bitmap_routes(rng):
    # Sweep every one-hot position. A graph can transition to/from an empty
    # local route after any nonempty set, without writing the padded suffix.
    for i in range(32):
        one = np.zeros(32, "i8")
        one[i] = 1
        yield "one", one
    for live in (8, 0, 1, 4, 7, 2, 3, 6, 5, 8, 0):
        group = np.zeros(32, "i8")
        group[rng.choice(32, live, replace=False)] = 1
        yield "unique", group


def case(dev, ctrl, fn, brain, k, n, cap, trials, repeat, dspark, bitmap=False):
    dtype, group, experts = (27, 32, 16 if dspark else 48) if brain else (1, 128, 32)
    rng = np.random.default_rng(k * 37 + n + cap)

    def cast(x):
        return bf16(x) if brain else np.asarray(x, "e").view("u2")

    with Buffers(dev) as mem:
        x = mem.input(cast(rng.standard_normal((cap, k), dtype="f4")))
        w = mem.alloc(experts * k * n // 2).value
        sc = mem.alloc(experts * (k // group) * n * 2).value
        cols = n // 128
        wp = mem.alloc(experts * k * n // 2).value
        sp = mem.alloc(experts * (k // group) * n * 2).value
        for e in range(experts):
            wi = rng.integers(0, 256, (k, n // 2), dtype="B")
            si = cast(rng.uniform(0.0006, 0.084, (k // group, n)).astype("f4"))
            upload(dev, w + e * wi.nbytes, wi)
            upload(dev, sc + e * si.nbytes, si)
            upload(dev, wp + e * wi.nbytes, wi.reshape(k, cols, 64).transpose(1, 0, 2))
            upload(
                dev,
                sp + e * si.nbytes,
                si.reshape(k // group, cols, 128).transpose(1, 0, 2),
            )
        start = np.zeros(experts, "i8")
        start[0] = 1
        cp = mem.input(start)
        route = mem.input(np.array([1, 0, 0, 0], "u8")) if bitmap else cp
        banks = -experts if bitmap else experts
        size = c.c_size_t(cap * n * 2)
        ref, read_ref = mem.output(size.value, 0)
        out, read = mem.output(size.value, 1)
        tmp, check_tmp = mem.output(24 * 2 * 1024 * 128 * 2, 1)
        acl = Grouped(dev, mem)
        graphs = []

        def mixed():
            launch(dev, fn, 24, [ctrl, x, wp, sp, route, out, tmp, banks, cap, k, n, 24])

        def verify(rows):
            expected = read_ref()[: rows * n * 2]
            actual = read()
            assert not rows or np.any(expected)
            diff = int(np.count_nonzero(actual[: expected.size] != expected))
            tail = int(np.count_nonzero(actual[expected.size :] != 0xA5))
            assert diff + tail == 0, (k, n, cap, rows, diff, tail)

        try:
            acl.prepare(
                (x, dtype, (cap, k)),
                (w, 3, (experts, k, n // 8)),
                (sc, dtype, (experts, k // group, n)),
                (cp, 9, (experts,)),
                (ref, dtype, (cap, n)),
            )
            for run in (acl.run, mixed):
                run()
                dev.sync()
                graphs.append(capture(dev, run, repeat))
            verify(1)
            cases = bitmap_routes(rng) if bitmap else distributions(cap, experts, rng)
            for kind, counts in cases:
                rows = int(counts.sum())
                upload(dev, cp, counts)
                if bitmap:
                    mask = sum(1 << int(i) for i in np.flatnonzero(counts))
                    upload(dev, route, np.array([mask, 0, 0, 0], "u8"))
                upload(dev, x, cast(rng.standard_normal((cap, k), dtype="f4")))
                dev.call("aclrtMemset", c.c_void_p(out), size, 0xA5, size)
                for g in graphs:
                    replay(dev, g)
                verify(rows)
                times = [[], []]
                for t in range(trials):
                    for i in (0, 1) if t % 2 == 0 else (1, 0):
                        begin = perf_counter_ns()
                        replay(dev, graphs[i])
                        times[i].append((perf_counter_ns() - begin) * 0.001 / repeat)
                verify(rows)
                base, new = map(median, times)
                print(
                    "bf16" if brain else "fp16",
                    k,
                    n,
                    cap,
                    kind,
                    rows,
                    np.count_nonzero(counts),
                    counts.max(),
                    rows * n * 2,
                    trials,
                    repeat,
                    round(base, 4),
                    round(new, 4),
                    round(base / new, 5),
                    sep=",",
                    flush=True,
                )
            check_tmp()
        finally:
            for graph in graphs:
                dev.call("aclmdlRIDestroy", graph)
            acl.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="contains dsv41.elf and glm53.elf")
    p.add_argument("--device", type=int, default=7)
    p.add_argument("--trials", type=int, default=15)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument(
        "--capacities",
        type=int,
        nargs="+",
        default=[96, 128, 768, 1536, 3072, 8192, 16384],
    )
    p.add_argument(
        "--dspark",
        action="store_true",
        help="exercise the 16-expert top-3 draft layers only",
    )
    p.add_argument("--bitmap", action="store_true", help="GLM single-token bitmaps only")
    args = p.parse_args()
    if args.bitmap:
        if args.dspark:
            p.error("DSpark uses the normal count list")
        args.capacities = [8]
    if min(args.iterations, args.trials) < 1 or not all(
        1 <= n <= 65536 for n in args.capacities
    ):
        p.error("need positive repeats and capacities from 1 to 65536")
    with Device(args.device) as dev:
        dev.lib.aclrtGetSocName.restype = c.c_char_p
        if dev.lib.aclrtGetSocName() != b"Ascend910B2":
            p.error("mixed routed expert tests require a 910B2")
        addr = c.c_void_p()
        dev.call("aclrtGetHardwareSyncAddr", c.byref(addr))
        if not addr.value:
            raise RuntimeError("missing hardware synchronization address")
        print(
            "dtype,k,n,capacity,counts,rows,experts,max_group,bytes,trials,iterations,aclnn_us,mixed_us,speedup"
        )
        for stem, shapes in [
            ("dsv41", [(5120, 4608), (2304, 5120)]),
            ("glm53", [(6144, 4096), (2048, 6144)]),
        ]:
            if args.bitmap and stem != "glm53":
                continue
            if args.dspark and stem != "dsv41":
                continue
            fn = load(dev, args.directory / (stem + ".elf"))
            for k, n in shapes:
                for cap in args.capacities:
                    case(
                        dev,
                        addr.value,
                        fn,
                        stem == "dsv41",
                        k,
                        n,
                        cap,
                        args.trials,
                        args.iterations,
                        args.dspark,
                        args.bitmap,
                    )


if __name__ == "__main__":
    main()
