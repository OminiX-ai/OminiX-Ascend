#!/usr/bin/env python3
"""Rank-local active row counts, including entirely idle microbatches."""

import argparse
import ctypes as c
import statistics as st
import time
from pathlib import Path
import numpy as np
from compare_model_aiv import Buffers, Device, bits


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("elf", type=Path)
    ap.add_argument("--device", type=int, default=7)
    ap.add_argument("--trials", type=int, default=17)
    args = ap.parse_args()
    if args.trials < 1:
        ap.error("trials must be positive")
    print("rows,active,offset,bytes,different,trials,runs,old_us,new_us,speedup")
    with Device(args.device) as d:
        lib = d.load(args.elf)
        fns = [
            d.function(lib, k)
            for k in (
                "dsv41_fused_router_pack_ep8_bf16_384",
                "dsv41_pack_live_bf16_384",
            )
        ]
        for rows in [
            1,
            2,
            3,
            4,
            5,
            6,
            8,
            9,
            11,
            12,
            15,
            16,
            17,
            19,
            23,
            24,
            31,
            32,
            37,
            47,
            48,
            49,
            64,
            127,
            256,
        ]:
            rng = np.random.default_rng(rows * 5)
            logits = (
                rng.standard_normal((rows, 384), dtype=np.float32).view(np.uint32) >> 16
            ).astype("<u2")
            logits[0, :] = 0
            bias = rng.standard_normal(384, dtype=np.float32) * 0.05
            raw = rng.integers(0, 256, (rows, 10240), dtype=np.uint8)
            for offset in [rows, 2 * rows + 1]:
                with Buffers(d) as m:
                    ins = [m.input(x) for x in (logits, bias, raw)]
                    lengths = np.full(offset + 2, rows + 1, dtype=np.int32)
                    nrows = m.input(lengths) + offset * 4
                    out = [m.output(rows * 10304, side) for side in (0, 1)]
                    bench = [
                        d.launch(
                            fn,
                            min(rows, 48),
                            ins + [out[i][0], rows, bits(1.5)] + ([nrows] if i else []),
                        )
                        for i, fn in enumerate(fns)
                    ]
                    bench[0](1)
                    original = out[0][1]().reshape((rows, 10304))
                    np.testing.assert_array_equal(original[:, :10240], raw)
                    for count in dict.fromkeys([rows, 0, 1, rows - 1, rows // 2, rows]):
                        val = c.c_int32(count)
                        d.call(
                            "aclrtMemcpy",
                            c.c_void_p(nrows),
                            c.c_size_t(4),
                            c.byref(val),
                            c.c_size_t(4),
                            1,
                        )
                        ref = original.copy()
                        words = ref.view("<i4")
                        words[count:, 2560:2566] = 384
                        words[count:, 2566:2572] = 0
                        bench[1](2)
                        got = out[1][1]().reshape(ref.shape)
                        np.testing.assert_array_equal(got, ref)
                        speed = [[], []]
                        runs = 40
                        for i in range(args.trials):
                            for a in [i % 2, 1 - i % 2]:
                                start = time.perf_counter_ns()
                                bench[a](runs)
                                speed[a].append(
                                    (time.perf_counter_ns() - start) / 1e3 / runs
                                )
                        np.testing.assert_array_equal(
                            out[1][1]().reshape(ref.shape), ref
                        )
                        med = [st.median(x) for x in speed]
                        print(
                            rows,
                            count,
                            offset,
                            ref.size,
                            0,
                            args.trials,
                            runs,
                            *[round(x, 4) for x in med],
                            round(med[0] / med[1], 4),
                            sep=",",
                            flush=True,
                        )


if __name__ == "__main__":
    main()
