"""GLM residual normalization. Compare both after one call and after graph replay."""

from pathlib import Path
import argparse
import contextlib
import ctypes as c
import csv
import sys
from statistics import median
from time import perf_counter_ns
import numpy as np
from compare_w4a16_mixed import Buffers, Device, capture, launch, replay, upload
from compare_qli_aiv import bf16


def inputs(m, d, flags, seed):
    rng = np.random.default_rng(327777 * seed + 1634 * flags + 97 * m + d)
    x = rng.normal(size=(m, d)).astype("f4")
    delta = rng.normal(size=(m, d)).astype("f4")
    gamma = rng.normal(size=d).astype("f4")
    if seed == 1:
        x[:] = 0
        delta[:] = 0
    if seed == 2:
        x = (bf16(x).astype("u4") << 16).view("f4")
        delta = -x
    if seed == 3:
        gamma.fill(1)
        x[:] = rng.integers(-126, 127, size=x.shape) + np.float32(0.5)
        x[:, 0] = 127
        delta[:] = 0
    if seed == 4:
        gamma.fill(0.5)
        x[:] = rng.integers(-3, 4, size=x.shape)
        delta[:] = 1 / 256
    if seed == 5:
        gamma.fill(0)
    return bf16(x), delta.astype("f2") if flags & 2 else bf16(delta), bf16(gamma)


def case(dev, fns, m, d, flags, alias, a, emit):
    q = flags & 1
    size = m * d * 2
    counts = [size, size, m * d, m * 4]
    blocks = min(48, m)
    repeats = max(2, min(a.repeat, max(1, 6144 // m)))
    with contextlib.ExitStack() as stack:
        mem = stack.enter_context(Buffers(dev))
        x, delta, gamma = map(mem.input, inputs(m, d, flags, 0))
        items = []
        eps = int(np.float32(1.0e-5).view("u4"))
        for j, fn in enumerate(fns.values()):
            pairs = [mem.output(n, j > 0) for n in counts]
            dest = [p for p, _ in pairs]
            args = [
                dest[0] if alias else x,
                delta,
                gamma,
                *dest[:2],
                *(dest[2:] if q else [0, 0]),
                m,
                d,
                flags,
                eps,
            ]

            def run(fn=fn, args=args):
                launch(dev, fn, blocks, args)

            if alias:
                upload(dev, dest[0], inputs(m, d, flags, 0)[0])
            run()
            dev.sync()
            graph = capture(dev, run, repeats)
            stack.callback(dev.call, "aclmdlRIDestroy", graph)
            items.append((run, graph, pairs))
        for seed in range(a.seeds):
            data = inputs(m, d, flags, seed)
            for p, z in zip((x, delta, gamma), data):
                upload(dev, p, z)
            for replay_mode in [False, True]:
                for j, (run, graph, pairs) in enumerate(items):
                    poison = 0xA5 if j else 0x5A
                    for (ptr, read), n in zip(pairs, counts):
                        dev.call(
                            "aclrtMemset",
                            c.c_void_p(ptr),
                            c.c_size_t(n),
                            poison,
                            c.c_size_t(n),
                        )
                    if alias:
                        upload(dev, pairs[0][0], data[0])
                    if replay_mode:
                        replay(dev, graph)
                    else:
                        run()
                        dev.sync()
                    result = []
                    for o, (_, read) in enumerate(pairs):
                        buf = read()
                        if not q and o >= 2:
                            assert np.all(buf == poison)
                        else:
                            result.append(buf)
                    if j == 0:
                        expected = result
                    else:
                        for o, (ref, z) in enumerate(zip(expected, result)):
                            if not np.array_equal(ref, z):
                                bad = np.flatnonzero(ref != z)
                                raise ValueError(
                                    (
                                        list(fns)[j],
                                        m,
                                        d,
                                        flags,
                                        alias,
                                        seed,
                                        replay_mode,
                                        o,
                                        len(bad),
                                        bad[:8],
                                    )
                                )
            times = [[] for _ in fns]
            for t in range(a.trials):
                k = t // 2 % len(fns)
                order = list(range(len(fns)))
                order = order[k:] + order[:k]
                if t % 2:
                    order.reverse()
                for j in order:
                    _, graph, pairs = items[j]
                    if alias:
                        upload(dev, pairs[0][0], data[0])
                    before = perf_counter_ns()
                    replay(dev, graph)
                    times[j].append((perf_counter_ns() - before) * 1e-3 / repeats)
            row = [
                m,
                d,
                flags,
                alias,
                seed,
                2 * sum(len(b) for b in expected),
                repeats,
                a.trials,
            ]
            emit(row + [round(median(t), 6) for t in times])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "candidate", type=Path, help="glm53_aiv_kernels.elf from the current engine"
    )
    p.add_argument(
        "--reference",
        type=Path,
        help="earlier glm53_aiv_kernels.elf with the generic kernel",
    )
    p.add_argument("--device", type=int, default=4)
    p.add_argument(
        "--generic",
        action="store_true",
        help="compare generic kernels between two builds",
    )
    p.add_argument(
        "--rows",
        nargs="+",
        type=int,
        default=[1, 2, 4, 6, 8, 16, 31, 32, 48, 49, 96, 192, 512],
    )
    p.add_argument("--width", nargs="+", type=int, default=[6144])
    p.add_argument("--alias", nargs="+", type=int, choices=(0, 1), default=[1])
    p.add_argument("--flags", nargs="+", type=int, choices=range(8), default=[5, 3])
    p.add_argument("--trials", type=int, default=13)
    p.add_argument("--repeat", type=int, default=96)
    p.add_argument("--seeds", type=int, default=7)
    a = p.parse_args()
    assert all(d > 0 and d % 32 == 0 and d <= 6144 for d in a.width)
    assert all(m > 0 for m in a.rows) and a.seeds > 0
    assert min(a.repeat, a.trials) > 0
    if a.generic:
        assert a.reference, "--generic needs --reference"
    else:
        assert a.width == [6144] and set(a.flags) <= {3, 5}
    emit = csv.writer(sys.stdout, lineterminator="\n").writerow
    sym = "glm53_fused_add_rms_norm_bf16_i8"
    if not __debug__:
        raise RuntimeError("Assertions must be enabled for byte comparisons")
    with Device(a.device) as dev:
        dev.lib.aclrtGetSocName.restype = c.c_char_p
        assert dev.lib.aclrtGetSocName() == b"Ascend910B2"
        new = dev.load(a.candidate)
        old = (
            dev.load(a.reference) if a.reference and a.reference != a.candidate else new
        )
        fns = {
            "baseline_us": dev.function(old, sym),
            "release_us": dev.function(
                new, sym if a.generic else "glm53_add_norm_6144"
            ),
        }
        emit(
            "rows,d,flags,alias,seed,verified_bytes,repeats,trials".split(",")
            + list(fns)
        )
        for d in a.width:
            for m in a.rows:
                for flags in a.flags:
                    for alias in a.alias:
                        case(dev, fns, m, d, flags, alias, a, emit)


if __name__ == "__main__":
    main()
