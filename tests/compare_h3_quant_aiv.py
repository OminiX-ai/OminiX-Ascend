#!/usr/bin/env python3
"""Compare H3 cold weight preparation against independent NumPy references."""

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
from compare_model_aiv import Buffers, Device
from compare_moe_dispatch_aiv import launch


def case(dev, fold, quant, rows, cols, dtype, trials):
    rng = np.random.default_rng(52 * cols + rows + dtype)
    base = rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(0.03125)
    base[0] = 0
    base[1] *= np.float32(1e-8)
    base[2, :11] = np.arange(-5, 6, dtype="f4") * 0.5
    base[2, -1] = 127
    if dtype in (2, 3):
        x = (base.view(np.uint32) >> 16).astype(np.uint16)
        expected = (x.astype(np.uint32) << 16).view(np.float32)
    elif dtype == 1:
        x = base.astype(np.float16)
        expected = x.astype(np.float32)
    else:
        x = expected = base
    if dtype == 3:
        left = (rng.standard_normal((64, cols)) * 0.02).astype(np.float16)
        right = (rng.standard_normal((rows, 64)) * 0.02).astype(np.float16)
        right[:3] = 0
        left[:, 0] = np.float16(2**-20)
        right[-2:, 0:4] = np.float16(2**-21)
        # FP16 products are exact in FP32. A BLAS matrix multiplication
        # can reorder the sum and move results across quantization ties.
        a, b = left.astype(np.float32), right.astype(np.float32)
        for i in range(64):
            expected += b[:, i : i + 1] * a[i]
    scale = np.maximum(np.max(np.abs(expected), axis=1) / np.float32(127), np.float32(1e-8))
    codes = np.rint(expected * (np.float32(1) / scale[:, None])).clip(-127, 127).astype(np.int8)

    with Buffers(dev) as mem:
        src = mem.input(x)
        active = rows // 32 * (cols // 256)
        if dtype == 3:
            ad, bd = mem.input(left), mem.input(right)
            merged, read_w = mem.output(expected.nbytes, 0)
        else:
            merged = src
        q, read_q = mem.output(codes.nbytes, 1)
        sc, read_s = mem.output(scale.nbytes, 0)

        def run():
            if dtype == 3:
                launch(dev, fold, min(48, active), [src, ad, bd, merged, rows, cols])
            launch(dev, quant, min(48, rows), [merged, q, sc, rows, cols, dtype % 3])

        def verify():
            dev.sync()
            if dtype == 3:
                np.testing.assert_array_equal(read_w(), expected.view(np.uint8).ravel())
            np.testing.assert_array_equal(read_s(), scale.view(np.uint8).ravel())
            np.testing.assert_array_equal(read_q(), codes.view(np.uint8).ravel())

        run()
        verify()
        repeats = max(2, min(16, 3000000 // codes.size))
        times = []
        for _ in range(trials):
            start = time.perf_counter()
            for _ in range(repeats):
                run()
            dev.sync()
            times.append((time.perf_counter() - start) * 1e6 / repeats)
        verify()
        n = codes.nbytes + scale.nbytes + (expected.nbytes if dtype == 3 else 0)
        kind = ["f32", "f16", "bf16", "lora"][dtype]
        print(f"quant_{kind},{rows},{cols},{n},0,{trials},{repeats},{statistics.median(times):.3f}")


def check_transpose(dev, pack, n, k, pitch, offset, trials):
    rng = np.random.default_rng(675 + k)
    x = rng.integers(-128, 128, size=(n, k), dtype=np.int8)
    x.flat[:256] = np.arange(-128, 128, dtype=np.int8)
    order = np.arange(4096, dtype=np.uint32).reshape(64, 64).T * 2
    expected = np.full((k, pitch), 0x5A, dtype=np.uint8)
    expected[:, offset : offset + n] = x.T.view(np.uint8)
    with Buffers(dev) as mem:
        src = mem.input(x)
        perm = mem.input(order)
        out, read = mem.output(expected.size, 0)

        def run():
            launch(dev, pack, min(48, n * k // 4096), [src, perm, out + offset, n, k, pitch])

        def verify():
            dev.sync()
            np.testing.assert_array_equal(read(), expected.ravel())

        run()
        verify()
        repeats = max(2, min(32, 90000000 // x.size))
        samples = []
        for _ in range(trials):
            start = time.perf_counter()
            for _ in range(repeats):
                run()
            dev.sync()
            samples.append((time.perf_counter() - start) * 1e6 / repeats)
        verify()
        print(f"pack_i8,{n},{k},{expected.size},0,{trials},{repeats},{statistics.median(samples):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--trials", type=int, default=9)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    print("kernel,rows,cols,bytes,differences,trials,launches,us")
    with Device(args.device) as dev:
        binary = dev.load(args.binary)
        fold = dev.function(binary, "h3_fold_lora64")
        quant = dev.function(binary, "h3_quant_rows")
        pack = dev.function(binary, "h3_i8_pack_kn")
        for n, k, pitch, offset in [
            (64, 64, 64, 0),
            (64, 128, 256, 64),
            (128, 64, 192, 64),
            (192, 3136, 384, 192),
            (2048, 5376, 21504, 14336),
            (1024, 5376, 21504, 20480),
            (2048, 5376, 28672, 26624),
            (1280, 14336, 5376, 4096),
            (2048, 7168, 5376, 2048),
        ]:
            check_transpose(dev, pack, n, k, pitch, offset, args.trials)
        for kind in (3, 2, 1, 0):
            shapes = [(32, 256), (64, 512), (96, 768), (256, 5376), (192, 7168), (128, 14336)]
            if kind != 3:
                shapes += [(5, 32), (47, 160), (49, 2528), (95, 14304)]
            for n, k in shapes:
                case(dev, fold, quant, n, k, kind, args.trials)
