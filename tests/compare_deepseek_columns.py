"""Compare the complete attention and FFN residual, norm, INT8 output and FP32 scales."""

from pathlib import Path
import argparse
import contextlib
import csv
import ctypes as c
import sys
from statistics import median
from time import perf_counter_ns
import numpy as np
from compare_w4a16_mixed import (
    Buffers,
    Device,
    Ref,
    launch,
    capture,
    replay,
    check,
    upload,
)
from compare_qli_aiv import bf16

D = 5120


class Add(Ref):
    def prepare(self, a, b, y, m):
        self.api.aclCreateScalar.restype = c.c_void_p
        sc = c.c_float(1.0)
        v = c.c_void_p(self.api.aclCreateScalar(c.byref(sc), 0))
        assert v
        self.data.append(sc)
        self.guards.append((self.api.aclDestroyScalar, v))
        ta, tb, ty = [self.tensor(x, 27, (m, D)) for x in (a, b, y)]
        self.args = ta, tb, v, ty
        self.ws = self.mem.alloc(1 << 20)

    def run(self):
        ws, ep = c.c_uint64(), c.c_void_p()
        check(
            self.api.aclnnAddGetWorkspaceSize(*self.args, c.byref(ws), c.byref(ep)),
            "Add plan",
        )
        assert ws.value <= 1 << 20
        check(self.api.aclnnAdd(self.ws, ws, ep, self.dev.stream), "Add")


def arrays(m, seed):
    rng = np.random.default_rng(seed + 1079 * m)
    x = bf16(rng.normal(size=(m, 4, D)))
    r = rng.uniform(-1, 1, (m, 4, 4)).astype("f4")
    o = bf16(rng.normal(size=(m, D)))
    p = rng.uniform(-1, 2, (m, 4)).astype("f4")
    q = rng.uniform(-1, 1, (m, 4)).astype("f4")
    g = bf16(rng.uniform(0.05, 1.75, D))
    z = bf16(rng.normal(size=(m, D)))
    if seed == 1:
        x[:, 2] = x[:, 1]
        q[:] = [0, 1, -1, 0]
        r[:] = np.eye(4)
        p[:] = 0
    if seed == 2:
        z = o ^ 32768
        p[:] = 1
        r[:] = 0
    if seed == 3:
        z[:] = 0x3B80
        o[:] = rng.integers(0x3F80, 0x4000, size=(m, D))
        q[:, 0] = 0
    return x, r, o, p, q, g, z


def case(dev, fns, m, shared, quant, a, emit):
    old, split, finish = fns
    with Buffers(dev) as mem, contextlib.ExitStack() as stack:
        ptrs = [mem.input(x) for x in arrays(m, 0)]
        x, r, o, p, q, g, z = ptrs
        sizes = [m * D * 8, m * D * 2] + ([m * D, m * 4] if quant else [])

        def outputs(arm):
            result = [mem.output(n, arm) for n in sizes]
            return [ptr for ptr, _ in result] + (
                [] if quant else [0, 0]
            ), lambda: np.concatenate([fetch() for _, fetch in result])

        orig, baseline = outputs(0)
        dest, read = outputs(1)
        eps = int(np.float32(1e-6).view("u4"))
        if shared:
            y, get_sum = mem.output(m * D * 2, 0)
            add = Add(dev, mem)
            add.prepare(o, z, y, m)
            stack.callback(add.release)

        def control():
            if shared:
                add.run()
            launch(
                dev,
                old,
                m,
                [x, r, y if shared else o, p, q, g, *orig, m, int(quant), eps],
            )

        def candidate():
            h, b, v, w = dest
            launch(
                dev,
                split,
                m * lanes,
                [x, r, o, p, q, h, b, z if shared else 0, m, lanes],
            )
            launch(dev, finish, m, [b, g, b, v, w, m, eps])

        graphs = []
        group = 8 if m == 1 else 4 if m <= 5 else 2
        for lanes in (0, group):
            call = control if not lanes else candidate
            call()
            dev.sync()
            graph = capture(dev, call, a.repeat)
            stack.callback(dev.call, "aclmdlRIDestroy", graph)
            graphs.append((lanes, graph))
        for seed in range(a.seeds):
            values = arrays(m, seed)
            for ptr, array in zip(ptrs, values):
                upload(dev, ptr, array)
            replay(dev, graphs[0][1])
            expected = baseline()
            if shared:

                def asfloat(x):
                    return (x.astype("u4") << 16).view("f4")

                oracle = bf16(asfloat(values[2]) + asfloat(values[6]))
                assert np.array_equal(oracle.view("u1").ravel(), get_sum())

            def validate(lanes, graph):
                for ptr, size in zip(dest, sizes):
                    dev.call(
                        "aclrtMemset",
                        c.c_void_p(ptr),
                        c.c_size_t(size),
                        0xA5,
                        c.c_size_t(size),
                    )
                replay(dev, graph)
                result = read()
                bad = np.flatnonzero(result != expected)
                assert len(bad) == 0, (m, shared, quant, lanes, seed, len(bad), bad[:4])

            for lanes, graph in graphs[1:]:
                validate(lanes, graph)
            timing = [[] for _ in graphs]
            for j in range(a.trials):
                offset = j // 2 % len(graphs)
                seq = list(range(len(graphs)))
                seq = seq[offset:] + seq[:offset]
                if j % 2:
                    seq.reverse()
                for i in seq:
                    start = perf_counter_ns()
                    replay(dev, graphs[i][1])
                    timing[i].append((perf_counter_ns() - start) * 1e-3 / a.repeat)
            ref = median(timing[0])
            for i, (lanes, graph) in enumerate(graphs[1:], 1):
                validate(lanes, graph)
                our = median(timing[i])
                emit(
                    [
                        m,
                        shared,
                        quant,
                        lanes,
                        seed,
                        len(expected),
                        a.trials,
                        a.repeat,
                        round(ref, 5),
                        round(our, 5),
                        round(ref / our, 6),
                    ]
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "elf", type=Path, help="dsv41_aiv_kernels.elf from the current engine"
    )
    p.add_argument("--device", type=int, default=5)
    p.add_argument("--trials", type=int, default=13)
    p.add_argument("--repeat", type=int, default=64)
    p.add_argument("--seeds", type=int, default=9)
    p.add_argument("--rows", type=int, nargs="+", default=list(range(1, 25)))
    a = p.parse_args()
    assert min(a.repeat, a.trials, a.seeds) > 0 and all(1 <= n <= 24 for n in a.rows)
    emit = csv.writer(sys.stdout, lineterminator="\n").writerow
    emit(
        "rows,shared,quant,lanes,seed,bytes,trials,repeat,baseline_us,columns_us,speedup".split(
            ","
        )
    )
    if not __debug__:
        raise RuntimeError("Assertions must be enabled for byte comparisons")
    with Device(a.device) as dev:
        dev.lib.aclrtGetSocName.restype = c.c_char_p
        assert dev.lib.aclrtGetSocName() == b"Ascend910B2"
        image = dev.load(a.elf)
        fns = [
            dev.function(image, "dsv41_fused_mhc_post_collapse_norm"),
            dev.function(image, "dsv41_post_columns"),
            dev.function(image, "dsv41_fused_rms_norm_bf16_i8"),
        ]
        for m in a.rows:
            for shared, quant in [(0, 1), (1, 0)]:
                if not shared and m > 8:
                    continue
                case(dev, fns, m, shared, quant, a, emit)


if __name__ == "__main__":
    main()
