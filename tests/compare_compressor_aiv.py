#!/usr/bin/env python3
"""Check a fused DeepSeek HBM write against the same seven ACLNN operations."""

import argparse
import ctypes as c
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

from compare_model_aiv import Buffers, Device, check
from compare_moe_dispatch_aiv import Ref, launch
from compare_qli_aiv import bf16


def make_data(n, case):
    rng = np.random.default_rng(32637 + n + 10007 * case)
    phase = rng.uniform(-80, 80, (n, 32)).astype("f")
    cos = np.repeat(np.cos(phase), 2, axis=1)
    sin = np.repeat(np.sin(phase), 2, axis=1)
    values = bf16(rng.standard_normal((n, 512), dtype="f"))
    keys = bf16(rng.standard_normal((n, 128), dtype="f"))
    if case == 1:
        keys[::3] = 0
        keys[1::4] = np.uint16(0x8000)
        values[1::3, -64::2] = np.uint16(0x8000)
        cos[::3] = 1.0
        sin[::3] = 0.0
    if case == 2:
        # Include exact ties and adversarial neighbours for 127 / amax.
        a = rng.integers(-254, 255, (n, 128)).astype("f") * np.float32(0.5)
        a[:, 0] = 127.0
        keys = bf16(np.ldexp(a, rng.integers(-14, 4, (n, 1))))
        cos.fill(1.0)
        sin.fill(0.0)
    if case == 3:
        # Include multiple exponent ranges within each row.
        a = rng.integers(0x3980, 0x4480, size=(n, 128), dtype="<u2")
        a[:, ::2] ^= np.uint16(0x8000)
        keys = a
    if case == 4:
        # Probe many rows sharing one BF16 peak.
        a = rng.integers(0x3F00, 0x4010, size=(n, 128), dtype="<u2")
        a[:, 0] = np.arange(n, dtype="<u2") % 256 + 0x4010
        a[:, 1::2] ^= np.uint16(0x8000)
        keys = a
        sin.fill(0.0)
        cos.fill(1.0)
    if 8 <= case < 24:
        # Sweep all 32,640 finite nonnegative BF16 maxima. Include
        # zero, subnormals, values that overflow a half scale and a
        # mixture of neighboring magnitudes around each maximum.
        assert n == 2048
        peak = np.minimum(np.arange(n) + (case - 8) * n, 0x7F7F)
        vals = np.maximum(0, peak[:, None] - 3 * np.arange(128))
        keys = vals.astype("<u2")
        keys[:, 1::2] ^= np.uint16(0x8000)
        keys[1::2] ^= np.uint16(0x8000)
        keys[:, -1] = 0
        sin.fill(0.0)
        cos.fill(1.0)
    if case == 24:
        keys[:] = 0
        keys[:, ::2] = np.uint16(0x8000)
    if case == 25:
        # Test nonzero writes together with a padded tail.
        keys[::5] = 0
    capacity = (n * 2 // 128 + 3) * 128
    rows = rng.choice(np.arange(128, capacity, dtype="<i4"), n, replace=False)
    if case == 5:
        rows[::2] = 0
    if case == 6:
        rows.fill(0)
    if case == 7:
        rows = np.arange(capacity - 1, capacity - n - 1, -1, dtype="<i4")
    if case == 25:
        rows[1::3] = 0
        rows[0] = 127
    return values, keys, cos, sin, rows, capacity


def run(dev, functions, n, pattern, trials, strict):
    v, k, cos, sin, slots, capacity = make_data(n, pattern)
    with Buffers(dev) as mem:
        ref = Ref(dev, mem)
        kv = mem.input(v)
        key = mem.input(k)
        co = mem.input(cos)
        si = mem.input(sin)
        ids = mem.input(slots)
        raw = [mem.output(capacity * size, 1) for size in (1024, 128, 2)]
        # Compare all unoccupied rows as well. Slot zero is reserved.
        slots_out = [p for p, _ in raw]
        vout, kout, sout = slots_out
        code = mem.alloc(n * 128).value
        sc32 = mem.alloc(n * 4).value
        sc16 = mem.alloc(n * 2).value
        cdesc = ref.tensor(co, 0, (n, 1, 1, 64))
        sdesc = ref.tensor(si, 0, (n, 1, 1, 64))
        sid = ref.tensor(ids, 3, (n, 1))

        def rotate(ptr, width):
            return (
                ref.tensor(ptr, 27, (n, 1, 1, width)),
                cdesc,
                sdesc,
                c.c_int64(1),
                ref.array(width - 64, width),
            )

        chain = [
            ("InplacePartialRotaryMul", rotate(key, 128)),
            (
                "DynamicQuant",
                (
                    ref.tensor(key, 27, (n, 128)),
                    None,
                    ref.tensor(code, 2, (n, 128)),
                    ref.tensor(sc32, 0, (n,)),
                ),
            ),
            ("Cast", (ref.tensor(sc32, 0, (n, 1)), 1, ref.tensor(sc16, 1, (n, 1)))),
            (
                "ScatterNdUpdate",
                (
                    ref.tensor(kout, 2, (capacity, 128)),
                    sid,
                    ref.tensor(code, 2, (n, 128)),
                ),
            ),
            (
                "ScatterNdUpdate",
                (ref.tensor(sout, 1, (capacity, 1)), sid, ref.tensor(sc16, 1, (n, 1))),
            ),
            ("InplacePartialRotaryMul", rotate(kv, 512)),
            (
                "ScatterNdUpdate",
                (
                    ref.tensor(vout, 27, (capacity, 512)),
                    sid,
                    ref.tensor(kv, 27, (n, 512)),
                ),
            ),
        ]
        scratch = {}

        def reference():
            for pos, (op, args) in enumerate(chain):
                name = "aclnn" + op
                ws, exe = c.c_uint64(), c.c_void_p()
                check(
                    getattr(ref.api, name + "GetWorkspaceSize")(
                        *args, c.byref(ws), c.byref(exe)
                    ),
                    name + " setup",
                )
                if pos not in scratch:
                    scratch[pos] = (ws.value, mem.alloc(ws.value) if ws.value else None)
                size, space = scratch[pos]
                assert size == ws.value
                check(getattr(ref.api, name)(space, ws, exe, dev.stream), name)

        def reset():
            for p, x in [(kv, v), (key, k)]:
                size = c.c_size_t(x.nbytes)
                dev.call(
                    "aclrtMemcpy",
                    c.c_void_p(p),
                    size,
                    c.c_void_p(x.ctypes.data),
                    size,
                    1,
                )
            for p, nbytes in zip(slots_out, (1024, 128, 2)):
                size = c.c_size_t(capacity * nbytes)
                dev.call("aclrtMemset", c.c_void_p(p), size, 0x37, size)

        def outputs(candidate):
            buffers = []
            for (_, read), width in zip(raw, (1024, 128, 2)):
                x = read()
                if candidate:
                    assert np.all(x[:width] == 0x37)
                x[:width] = 0x37
                buffers.append(x)
            return buffers

        def operation(i):
            if i < 0:
                reference()
            else:
                launch(
                    dev,
                    functions[i],
                    min(48, n),
                    [kv, key, co, si, ids, vout, kout, sout, n, capacity],
                )

        graphs = {}
        differences = {}
        order = [-1] + list(functions)
        iterations = min(32, max(4, 8192 // n))

        def capture(i, reps):
            graph = c.c_void_p()
            dev.call("aclmdlRICaptureBegin", dev.stream, 1)
            for _ in range(reps):
                operation(i)
            dev.call("aclmdlRICaptureEnd", dev.stream, c.byref(graph))
            return graph

        def replay(graph):
            dev.call("aclmdlRIExecuteAsync", graph, dev.stream)
            dev.sync()

        try:
            reset()
            reference()
            dev.sync()
            expected = outputs(False)
            for i in order:
                totals = [0] * 3
                g = capture(i, 1)
                try:
                    for graph in (False, True):
                        reset()
                        if graph:
                            replay(g)
                        else:
                            operation(i)
                            dev.sync()
                        for j, (a, b) in enumerate(zip(expected, outputs(i >= 0))):
                            ix = np.flatnonzero(a != b)
                            if len(ix) and not graph:
                                u = ix[0]
                                print(
                                    "different",
                                    n,
                                    pattern,
                                    i,
                                    j,
                                    len(ix),
                                    u,
                                    hex(int(a[u])),
                                    hex(int(b[u])),
                                    file=sys.stderr,
                                )
                            totals[j] += len(ix)
                finally:
                    dev.call("aclmdlRIDestroy", g)
                differences[i] = totals
                if i < 0 or strict:
                    assert sum(totals) == 0, (n, pattern, i, totals)
                if trials:
                    graphs[i] = capture(i, iterations)
                    reset()
                    replay(graphs[i])
            times = {i: [] for i in order}
            for trial in range(trials):
                for i in order if trial % 2 == 0 else order[::-1]:
                    reset()
                    t = time.perf_counter_ns()
                    replay(graphs[i])
                    times[i].append((time.perf_counter_ns() - t) / 1000 / iterations)
            for i in order[1:]:
                base = median(times[-1]) if trials else 0.0
                alt = median(times[i]) if trials else 0.0
                print(
                    n,
                    pattern,
                    i,
                    int(np.count_nonzero(slots)),
                    2 * capacity * 1154,
                    *differences[i],
                    trials,
                    iterations,
                    round(base, 4),
                    round(alt, 4),
                    round(base / alt, 6) if trials else "",
                    sep=",",
                    flush=True,
                )
        finally:
            for g in graphs.values():
                dev.call("aclmdlRIDestroy", g)
            ref.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("elf", type=Path)
    p.add_argument("--device", type=int, default=7)
    p.add_argument("--trials", type=int, default=15)
    args = p.parse_args()
    if args.trials <= 0:
        p.error("positive trial count required")
    print(
        "rows,pattern,variant,active,bytes,latent_diff,key_diff,scale_diff,trials,iterations,base_us,aiv_us,ratio"
    )
    with Device(args.device) as d:
        lib = d.load(args.elf)
        funcs = {0: d.function(lib, "dsv41_store_compressed")}
        for n in (
            1,
            2,
            3,
            6,
            8,
            12,
            16,
            24,
            32,
            48,
            49,
            64,
            96,
            128,
            192,
            256,
            384,
            512,
            1024,
            2048,
        ):
            cases = list(range(8)) if n in (1, 6, 49, 192, 1024) else [0, 5]
            if n == 2048:
                cases.extend(range(8, 24))
            if n in (1, 2, 6, 24, 96, 192, 2048):
                cases.extend([24, 25])
            for case in cases:
                run(
                    d,
                    funcs,
                    n,
                    case,
                    args.trials if case in (0, 5) else 0,
                    True,
                )


if __name__ == "__main__":
    main()
