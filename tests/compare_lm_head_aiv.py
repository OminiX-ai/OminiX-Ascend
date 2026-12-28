#!/usr/bin/env python3
"""Check packed GLM and DeepSeek local top-1 against the full-output AIV call."""

import argparse
from pathlib import Path

import numpy as np
from compare_model_aiv import Buffers, Device, measure
from compare_qli_aiv import bf16


def check(dev, fn, packed, name, width, rows, trials):
    is_glm = name == "glm53"
    index = np.int32 if is_glm else np.int64
    rng = np.random.default_rng(width + 103 * rows)
    x = bf16(rng.standard_normal((rows, width), dtype=np.float32))
    x[0, -1] = 0x4300
    if rows > 1:
        x[1, 0] = x[1, -1] = 0x4380
    if rows > 2:
        x[2] = 0xFF80
    if rows > 3:
        x[3] = 0xFF7F
        x[3, -1] = 0xFF76
    if rows > 4:
        x[4, -1] = x[4, min(16383, width - 1)] = 0x7F80
    if rows > 5:
        x[5, ::2] = 0
        x[5, 1::2] = 0x8000
    if rows > 6:
        x[6, min(20479, width - 1)] = x[6, -1] = 0x4680
    expected = (x.astype(np.uint32) << 16).view(np.float32)

    def validate(raw):
        pairs = raw.view(np.int32).reshape(rows, 2)
        np.testing.assert_array_equal(pairs[:, 0].view(np.float32), expected.max(axis=1))
        np.testing.assert_array_equal(pairs[:, 1], expected.argmax(axis=1))

    with Buffers(dev) as mem:
        src = mem.input(x)
        full, read = mem.output(x.size * 4, 0)
        score, read_score = mem.output(rows * 4, 0)
        idx, read_idx = mem.output(rows * np.dtype(index).itemsize, 0)
        dst, result = mem.output(8 * rows, 1)

        def reference():
            values = read_score().view(np.int32)
            ids = read_idx().view(index).astype(np.int32)
            return np.stack((values, ids), axis=1).view(np.uint8).ravel()

        grid = min(rows, 48)
        ops = [
            dev.launch(fn, grid, [src, full, score, idx, rows, width]),
            dev.launch(packed, grid, [src, dst, rows, width]),
        ]
        reads = [reference, result]
        measure(
            f"{name},{rows},{width}", ops, reads, max(3, min(80, 16000000 // x.size)), trials, validate
        )
        np.testing.assert_array_equal(read().view(np.uint32), expected.ravel().view(np.uint32))


def check_widening(dev, fn, name):
    raw = np.arange(65536, dtype=np.uint16)
    with Buffers(dev) as mem:
        output, read = mem.output(4 * raw.size, 0)
        scores, _ = mem.output(16, 0)
        idx, _ = mem.output(32, 0)
        dev.launch(fn, 4, [mem.input(raw), output, scores, idx, 4, 16384])(1)
        bits = read().view(np.uint32)
        expected = raw.astype(np.uint32) << 16
        # On dav-c220-vec the cast converts every BF16 NaN encoding
        # into the same positive FP32 NaN, including negative inputs.
        expected[(raw & 0x7FFF) > 0x7F80] = 0x7FFFFFFF
        np.testing.assert_array_equal(bits, expected)
        print(f"{name}_widen,4,16384,{bits.nbytes},0,0,0,,,", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shared", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--trials", type=int, default=15)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    print("kernel,rows,width,bytes,differences,trials,launches,base_us,new_us,speedup")
    with Device(args.device) as dev:
        models = [
            (
                "glm53",
                args.candidate / "glm53_aiv_kernels.elf",
                "glm53_fused_cast_f32_argmax",
                (9680, 19360, 38720),
            ),
            ("dsv41", args.shared, "ominix_cast_f32_argmax_bf16", (8080, 16160, 32320, 64640)),
        ]
        for name, binary, symbol, widths in models:
            private = dev.load(args.candidate / (name + "_aiv_kernels.elf"))
            packed = dev.function(private, name + "_top1_bf16")
            fn = dev.function(private if name == "glm53" else dev.load(binary), symbol)
            for width in widths:
                for rows in (1, 2, 3, 4, 5, 6, 8, 13, 16, 32, 48, 49, 64, 96, 128, 192, 256):
                    check(dev, fn, packed, name, width, rows, args.trials)
            for width in (1, 5, 13, 17, 127, 4095, 4097, 16383, 16385, 20479, 20481, 38721, 64641):
                check(dev, fn, packed, name, width, 7, args.trials)
            check_widening(dev, fn, name)


if __name__ == "__main__":
    main()
