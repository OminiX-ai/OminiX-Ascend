#!/usr/bin/env python3
"""Compare peer-local expert IDs and group sizes with the two host uploads."""

import argparse
import ctypes as c
from pathlib import Path

import numpy as np
from compare_model_aiv import Buffers, Device, measure


def case(dev, fn, peers, rank, local, rows, skew, trials):
    rng = np.random.default_rng(73 * peers + 15 * rows + rank + local)
    counts = rng.integers(0, 32, size=(peers, peers, local), dtype=np.int32)
    receive = counts[:, rank, :]
    bins = np.arange(peers * local)
    if skew:
        bins = np.unique([0, len(bins) // 2, len(bins) - 1])
    picks = rng.choice(bins, rows)
    receive[:] = np.bincount(picks, minlength=peers * local).reshape(peers, local)
    ids = np.repeat(np.tile(np.arange(local, dtype=np.int32), peers), receive.ravel())
    groups = receive.sum(axis=0, dtype=np.int64)
    expected = np.concatenate([ids.view(np.uint8), groups.view(np.uint8)])

    with Buffers(dev) as mem:
        src = mem.input(counts)
        ref_ids, read_ids = mem.output(ids.nbytes, 0)
        ref_groups, read_groups = mem.output(groups.nbytes, 0)
        test_ids, get_ids = mem.output(ids.nbytes, 1)
        test_groups, get_groups = mem.output(groups.nbytes, 1)

        def upload(dst, data):
            n = c.c_size_t(data.nbytes)
            dev.call("aclrtMemcpy", c.c_void_p(dst), n, c.c_void_p(data.ctypes.data), n, 1)

        def stock(reps):
            for _ in range(reps):
                upload(ref_ids, ids)
                upload(ref_groups, groups)
            dev.sync()

        candidate = dev.launch(
            fn, min(local, 48), [src, test_ids, test_groups, peers, rank, local, rows]
        )
        reads = [
            lambda: np.concatenate([read_ids(), read_groups()]),
            lambda: np.concatenate([get_ids(), get_groups()]),
        ]
        measure(
            f"recv_metadata,{peers},{rank},{local},{rows},{int(skew)}",
            [stock, candidate],
            reads,
            12,
            trials,
            lambda data: np.testing.assert_array_equal(data, expected),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--trials", type=int, default=15)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    print("kernel,peers,rank,local,rows,skew,bytes,differences,trials,launches,base_us,new_us,speedup")
    with Device(args.device) as dev:
        obj = dev.load(args.candidate / "dsv41_aiv_kernels.elf")
        fn = dev.function(obj, "dsv41_recv_metadata")
        for peers, local in [
            (1, 384),
            (2, 192),
            (4, 96),
            (8, 48),
            (16, 24),
            (32, 12),
            (64, 6),
            (128, 3),
            (384, 1),
            (1, 512),
            (8, 64),
            (16, 8),
            (512, 1),
            (2, 1),
            (3, 13),
            (7, 5),
        ]:
            for i, rows in enumerate([1, 7, 8, 17, 64, 127, 256, 521, 2048, 4096, 4410, 8192, 12037]):
                for skew in [False, True]:
                    rank = [0, peers // 2, peers - 1][i % 3]
                    case(dev, fn, peers, rank, local, rows, skew, args.trials)
