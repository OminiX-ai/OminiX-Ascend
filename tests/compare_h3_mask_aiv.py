"""Compare uploading repeated masks with replicating the compact FIAv2 keys in HBM."""

import argparse
import ctypes as c
from pathlib import Path

import numpy as np
from compare_model_aiv import Buffers, Device, measure
from compare_moe_dispatch_aiv import launch


def case(dev, fn, windows, query, key, trials):
    rng = np.random.default_rng(751 + windows + key)
    mask = rng.integers(0, 2, size=(windows, key), dtype=np.uint8)
    mask[0, :] = 0
    if windows > 1:
        mask[-1, :] = 1
    expected = np.repeat(mask[:, None, :], query, axis=1)
    blocks = min(48, windows * ((query + 31) // 32))
    with Buffers(dev) as mem:
        compact = mem.alloc(mask.nbytes)
        ref, read0 = mem.output(expected.nbytes, 0)
        out, read1 = mem.output(expected.nbytes, 1)

        def upload(address, data):
            n = c.c_size_t(data.nbytes)
            dev.call("aclrtMemcpy", c.c_void_p(address), n, c.c_void_p(data.ctypes.data), n, 1)

        def baseline(count):
            for _ in range(count):
                upload(ref, expected)
            dev.sync()

        def candidate(count):
            for _ in range(count):
                upload(compact.value, mask)
                launch(dev, fn, blocks, [compact.value, out, windows, query, key])
            dev.sync()

        # Exclude CPU replication and allocation from the baseline time.
        measure(
            f"expand_mask,{windows},{query},{key},{mask.nbytes}",
            [baseline, candidate],
            [read0, read1],
            1,
            trials,
            lambda buf: np.testing.assert_array_equal(buf, expected.ravel()),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--trials", type=int, default=9)
    args = p.parse_args()
    print(
        "kernel,windows,queries,keys,compact_bytes,bytes,differences,trials,launches,base_us,new_us,speedup"
    )
    with Device(args.device) as dev:
        fn = dev.function(dev.load(args.binary), "h3_dwd_expand_mask")
        for shape in [
            (1, 1, 1),
            (3, 31, 29),
            (4, 32, 31),
            (5, 33, 32),
            (2, 65, 33),
            (1, 5, 2053),
            (4, 5, 6725),
            (8, 5, 20165),
            (7, 5, 32767),
            (3, 5, 32768),
            (5, 5, 32769),
            (6, 5, 81925),
            (1, 1280, 1290),
            (13, 1280, 1290),
            (24, 1280, 1290),
            (32, 1280, 1290),
            (127, 1280, 1290),
            (144, 1280, 1290),
            (192, 1280, 1290),
        ]:
            case(dev, fn, *shape, args.trials)
