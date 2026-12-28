#!/usr/bin/env python3
"""Check isolated B2 partial rotations against the CANN interleaved operator."""

import argparse
import ctypes as c
from pathlib import Path
from statistics import median
import time
import sys

import numpy as np
from compare_model_aiv import Device, Buffers, check
from compare_moe_dispatch_aiv import Ref, launch
from compare_qli_aiv import bf16


def benchmark(dev, fns, trials, tokens, heads, width, pattern):
    rng = np.random.default_rng(202612 + tokens + heads * 5 + pattern)
    phase = rng.uniform(-90.0, 90.0, size=(tokens, 32)).astype(np.float32)
    cos = np.repeat(np.cos(phase), 2, axis=-1)
    sin = np.repeat(np.sin(phase), 2, axis=-1)
    raw = bf16(rng.standard_normal((tokens, heads, width), dtype=np.float32))
    if pattern == 1:
        # Include arbitrary paired F32 values, negative zeros and small normals.
        cos[0, 0::2] = -1.0
        sin[0, 1::2] = 0.0
        raw[0, :, -64::4] = 0
        raw[0, :, -63::4] = 0x8000
        raw[0, :, -62::4] = 0x0134
        raw[0, :, -61::4] = 0x8165
    if pattern == 2:
        cos[0, :] = 1
        sin[0, :] = -0.0
        sin[-1, :] = 0.0
        raw.flat[0::11] = 0
        raw.flat[1::11] = 0x8000
    with Buffers(dev) as mem:
        x, read = mem.output(raw.nbytes, 0)

        def reset():
            n = c.c_size_t(raw.nbytes)
            dev.call("aclrtMemcpy", c.c_void_p(x), n, c.c_void_p(raw.ctypes.data), n, 1)

        def output():
            a = read().view(np.uint16).reshape(raw.shape)
            np.testing.assert_array_equal(a[:, :, :-64], raw[:, :, :-64])
            return a[:, :, -64:].copy()

        cptr, sptr = mem.input(cos), mem.input(sin)
        ref = Ref(dev, mem)
        refargs = (
            ref.tensor(x, 27, (tokens, 1, heads, width)),
            ref.tensor(cptr, 0, (tokens, 1, 1, 64)),
            ref.tensor(sptr, 0, (tokens, 1, 1, 64)),
            c.c_int64(1),
            ref.array(width - 64, width),
        )
        workspace = None
        bytes_ = None

        def vendor():
            nonlocal workspace, bytes_
            ws = c.c_uint64()
            executor = c.c_void_p()
            check(
                ref.api.aclnnInplacePartialRotaryMulGetWorkspaceSize(
                    *refargs, c.byref(ws), c.byref(executor)
                ),
                "rotary setup",
            )
            if bytes_ is None:
                bytes_ = ws.value
                workspace = mem.alloc(bytes_) if bytes_ else None
            assert bytes_ == ws.value
            check(
                ref.api.aclnnInplacePartialRotaryMul(
                    workspace, ws, executor, dev.stream
                ),
                "rotary",
            )

        keys = [0] + list(fns)
        durations = {k: [] for k in keys}
        diffs = {}
        graphs = {}
        iterations = max(4, min(64, 200000000 // raw.nbytes))
        try:
            for group in keys:
                if group:
                    tasks = (tokens * heads + group - 1) // group
                    blocks = min(48, tasks)

                    def op():
                        launch(
                            dev,
                            fns[group],
                            blocks,
                            [x, cptr, sptr, tokens, heads, width],
                        )
                else:
                    op = vendor
                reset()
                op()
                dev.sync()
                a = output()
                if not group:
                    expected = a
                diffs[group] = int(np.count_nonzero(a != expected))
                if diffs[group]:
                    ii = tuple(np.argwhere(a != expected)[0])
                    print(
                        "mismatch",
                        tokens,
                        heads,
                        width,
                        pattern,
                        group,
                        diffs[group],
                        ii,
                        hex(int(expected[ii])),
                        hex(int(a[ii])),
                        file=sys.stderr,
                    )
                graph = c.c_void_p()
                dev.call("aclmdlRICaptureBegin", dev.stream, 1)
                for _ in range(iterations):
                    op()
                dev.call("aclmdlRICaptureEnd", dev.stream, c.byref(graph))
                graphs[group] = graph
                reset()
                dev.call("aclmdlRIExecuteAsync", graph, dev.stream)
                dev.sync()
                a = output()
                if not group:
                    expected_graph = a
                diffs[group] += int(np.count_nonzero(a != expected_graph))
            for repeat in range(trials):
                for group in keys if repeat % 2 == 0 else reversed(keys):
                    start = time.perf_counter_ns()
                    dev.call("aclmdlRIExecuteAsync", graphs[group], dev.stream)
                    dev.sync()
                    durations[group].append(
                        (time.perf_counter_ns() - start) / iterations / 1000
                    )
            base = median(durations[0])
            for group in keys[1:]:
                us = median(durations[group])
                print(
                    tokens,
                    heads,
                    width,
                    pattern,
                    group,
                    raw.nbytes,
                    diffs[group],
                    trials,
                    iterations,
                    round(base, 4),
                    round(us, 4),
                    round(base / us, 6),
                    sep=",",
                    flush=True,
                )
            if any(diffs.values()):
                raise AssertionError(f"rotary mismatch {diffs}")
        finally:
            for g in graphs.values():
                dev.call("aclmdlRIDestroy", g)
            ref.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("elf", type=Path)
    p.add_argument("--device", type=int, default=7)
    p.add_argument("--trials", type=int, default=17)
    p.add_argument("--extended", action="store_true")
    a = p.parse_args()
    with Device(a.device) as dev:
        handle = dev.load(a.elf)
        funcs = {32: dev.function(handle, "dsv41_partial_rope")}
        print(
            "tokens,heads,width,pattern,group,bytes,diff,trials,iterations,base_us,aiv_us,speedup"
        )
        for heads, width, limit in [
            (1, 128, 2048),
            (1, 512, 2048),
            (8, 512, 512),
            (16, 512, 384),
            (32, 512, 192),
        ]:
            rows = {32, 33, 47, 48, 49, 64, 72, 96, 128, 144, 192, limit - 1, limit}
            if a.extended:
                rows.update(
                    [
                        1,
                        2,
                        3,
                        6,
                        7,
                        8,
                        12,
                        16,
                        23,
                        24,
                        25,
                        31,
                        63,
                        65,
                        79,
                        95,
                        97,
                        111,
                        127,
                        129,
                        159,
                        160,
                        191,
                    ]
                )
                rows.update(
                    n
                    for n in [
                        193,
                        225,
                        256,
                        320,
                        383,
                        384,
                        511,
                        512,
                        768,
                        1023,
                        1024,
                        1025,
                        1536,
                        2047,
                        2048,
                    ]
                    if n <= limit
                )
            for t in sorted(rows):
                for pattern in [0, 1, 2] if t in (32, 49, 192, limit) else [0]:
                    benchmark(dev, funcs, a.trials, t, heads, width, pattern)


if __name__ == "__main__":
    main()
