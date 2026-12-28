#!/usr/bin/env python3
"""Compare DSpark's packed TP winner selection with captured ACLNN TopK and Gather."""

import argparse
import ctypes as c
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from compare_mistral_cache_aiv import aclnn, measured
from compare_model_aiv import Buffers, Device
from compare_moe_dispatch_aiv import Ref, launch


def case(dev, fn, ranks, batch, ties, trials):
    rng = np.random.default_rng(ranks * 76 + batch + 995)
    vals = rng.standard_normal((ranks, batch), dtype=np.float32)
    if ties:
        vals[:] = rng.integers(-2, 3, size=vals.shape)
        vals[:, ::4] = 0.0
        vals[1::2, ::4] = -0.0
        vals[:, 1::7] = -np.inf
        vals[:, 2::7] = np.inf
        vals[1:, 3::7] = 4.0
    ids = rng.integers(0, 7000, size=vals.shape, dtype=np.int32)
    ids += np.arange(ranks, dtype=np.int32)[:, None] * 7000
    packed = np.stack([vals.view(np.int32), ids], axis=1)
    expected = ids[np.argmax(vals, axis=0), np.arange(batch)]
    with Buffers(dev) as mem, ExitStack() as cleanup:
        desc = Ref(dev, mem)
        cleanup.callback(desc.release)
        t = desc.tensor
        v = t(mem.input(vals), 0, vals.shape)
        tokens = t(mem.input(ids), 3, ids.shape)
        best = t(mem.alloc(batch * 4).value, 0, (1, batch))
        pos = t(mem.alloc(batch * 8).value, 9, (1, batch))
        ref, read0 = mem.output(batch * 4, 0)
        dest = t(ref, 3, (1, batch))
        src = mem.input(packed)
        prev, read1 = mem.output(batch * 4, 1)
        # Draft rows at batch 1, 2 and 4 can be unaligned.
        row, read2 = mem.output(batch * 4 * 5, 1)
        scratch = {}

        def stock():
            aclnn(
                dev,
                mem,
                desc,
                scratch,
                "aclnnTopk",
                v,
                c.c_int64(1),
                c.c_int64(0),
                c.c_bool(True),
                c.c_bool(True),
                best,
                pos,
            )
            aclnn(dev, mem, desc, scratch, "aclnnGather", tokens, c.c_int64(0), pos, dest)

        def test():
            launch(dev, fn, min(48, (batch + 7) // 8), [src, prev, row + batch * 4, batch, ranks])

        def read():
            data = read2().reshape(5, -1)
            assert (data[[0, 2, 3, 4]] == 0xA5).all()
            np.testing.assert_array_equal(data[1], read1())
            return data[1]

        measured(
            dev,
            f"markov,{batch},{ranks},{int(ties)}",
            [stock, test],
            [read0, read],
            expected.view(np.uint16),
            32,
            trials,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--trials", type=int, default=13)
    args = p.parse_args()
    if args.trials < 1:
        p.error("--trials must be positive")
    print("kernel,batch,ranks,ties,bytes,differences,trials,launches,base_us,new_us,speedup")
    with Device(args.device) as dev:
        binary = dev.load(args.candidate / "dsv41_aiv_kernels.elf")
        fn = dev.function(binary, "dsv41_markov_select")
        for ties in (False, True):
            for ranks in (4, 8, 2, 1, 16):
                for batch in (1, 2, 3, 4, 7, 8, 9, 12, 16, 23, 24, 32, 48, 64, 65, 127, 512):
                    case(dev, fn, ranks, batch, ties, args.trials)
