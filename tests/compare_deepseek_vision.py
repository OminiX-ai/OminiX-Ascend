#!/usr/bin/env python3
"""Compare the five DeepSeek-V4.1 vision kernels with guarded outputs on a 910B2.

Source CANN and supply the exact dsv41_aiv_kernels.elf from the Rust build.
Use --wide for full-size inputs and additional nonaligned softmax lengths.
"""
import argparse
from contextlib import ExitStack
import ctypes as c
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, check
from compare_moe_dispatch_aiv import Ref, launch
from compare_qli_aiv import bf16


class Native(Ref):
    """Keep ACLNN workspace alive until the stream has finished."""

    def call(self, name, *values):
        size, fn = c.c_uint64(), c.c_void_p()
        check(getattr(self.api, name + "GetWorkspaceSize")(
            *values, c.byref(size), c.byref(fn)), name + " setup")
        workspace = self.mem.alloc(size.value) if size.value else None
        check(getattr(self.api, name)(workspace, size, fn, self.dev.stream), name)


def f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def compare(name, rows, cols, case, expected, read):
    ref = np.ascontiguousarray(expected, dtype=np.uint16).reshape(-1)
    got = read().view(np.uint16)
    if got.shape != ref.shape:
        raise ValueError((name, ref.shape, got.shape))
    n = int(np.count_nonzero(ref != got))
    print(name, rows, cols, case, ref.size, n, sep=",", flush=True)
    if n:
        i = np.argmax(ref != got)
        raise ValueError(f"{name} at {i}: 0x{got[i]:04x} vs 0x{ref[i]:04x}")


def projection(dev, fn, merge, n, tile):
    rng = np.random.default_rng(3021 + n)
    x = bf16(rng.standard_normal((n, 3072), dtype=np.float32))
    bias = bf16(rng.standard_normal(3072, dtype=np.float32) * 0.1)
    angles = rng.standard_normal((n, 1, 32), dtype=np.float32) * 20
    cos, sin = np.cos(angles), np.sin(angles)
    # Bias is added and rounded before rotating the two halves of each head.
    qkv = bf16(f32(x) + f32(bias)).reshape(n, 48, 64)
    left, right = np.split(f32(qkv[:, :32]), 2, axis=2)
    qkv[:, :32, :32] = bf16(left * cos - right * sin)
    qkv[:, :32, 32:] = bf16(right * cos + left * sin)
    q, k, v = np.split(qkv, 3, axis=1)
    packed = np.concatenate([q[r:r+tile].transpose(1, 0, 2).ravel()
                             for r in range(0, n, tile)])
    with Buffers(dev) as mem:
        ld = (n + 63) // 64 * 64
        outputs = [mem.output(2 * nr * 1024, True) for nr in (n, ld, n)]
        args = [mem.input(a) for a in (x, bias, cos, sin)]
        launch(dev, fn, 48, args + [p for p, _ in outputs] + [n, tile])
        dev.sync()
        # An unwritten K tail must retain the output poison. Real calls
        # initialize it with zeros. No padded values enter softmax.
        padded = np.full((16, ld, 64), 0xa5a5, np.uint16)
        padded[:, :n] = k.transpose(1, 0, 2)
        refs = (packed, padded, v.transpose(1, 0, 2))
        for letter, ref, (_, read) in zip("qkv", refs, outputs):
            compare(letter, n, 1024, tile, ref, read)
        merged, read_merged = mem.output(2 * n * 1024, True)
        launch(dev, merge, 48, [outputs[0][0], merged, n, tile])
        dev.sync()
        compare("merge", n, 1024, tile, q, read_merged)


def softmax(dev, fn, n, q, spread):
    rng = np.random.default_rng(7895 + n * 7 + q)
    shape = (16, q, n)
    scores = bf16(rng.standard_normal(shape, dtype=np.float32) * spread)
    with Buffers(dev) as mem, ExitStack() as stack:
        op = Native(dev, mem)
        stack.callback(op.release)
        stride = (n + 63) // 64 * 64
        padded = np.full((16, q, stride), 0x7fc0, np.uint16)
        padded[:, :, :n] = scores
        x = mem.input(padded)
        # Multiplication by 2^-3 is exact on these BF16 inputs in FP32.
        scaled = mem.input(f32(scores) * np.float32(0.125))
        probs = mem.alloc(scores.size * 4).value
        base, read = mem.output(scores.nbytes, False)
        out, got = mem.output(scores.nbytes, True)
        a = op.tensor(scaled, 0, shape)
        b = op.tensor(probs, 0, shape)
        y = op.tensor(base, 27, shape)
        op.call("aclnnSoftmax", a, c.c_int64(-1), b)
        op.call("aclnnCast", b, 27, y)
        launch(dev, fn, 48, [x, out, 16 * q, n])
        dev.sync()
        ref = read().view(np.uint16)
        if not np.all(ref < 0x7f80) or not np.any(ref):
            raise ValueError("invalid native probabilities")
        compare("softmax", n, q, spread, ref, got)


def activation(dev, fn, n):
    rng = np.random.default_rng(13987 + n)
    cols = 2816
    gate = bf16(rng.standard_normal((n, cols), dtype=np.float32) * 5)
    up = bf16(rng.standard_normal((n, cols), dtype=np.float32) * 1.5)
    if gate.size >= 65536:
        # Include every finite BF16 pattern with an exact unit multiplier.
        pattern = np.arange(65536, dtype=np.uint16)
        pattern[(pattern & 0x7f80) == 0x7f80] = 0
        gate.reshape(-1)[:65536] = pattern
        up.reshape(-1)[:65536] = 0x3f80
    with Buffers(dev) as mem, ExitStack() as stack:
        op = Native(dev, mem)
        stack.callback(op.release)
        gp, hp = mem.input(gate), mem.input(up)
        gu = mem.input(np.hstack((gate, up)))
        mid = mem.alloc(gate.nbytes).value
        base, read = mem.output(gate.nbytes, False)
        out, got = mem.output(gate.nbytes, True)
        g, h, a, b = [op.tensor(p, 27, (n, cols)) for p in (gp, hp, mid, base)]
        op.call("aclnnSilu", g, a)
        op.call("aclnnMul", a, h, b)
        launch(dev, fn, 48, [gu, out, n])
        dev.sync()
        compare("ffn", n, cols, 0, read().view(np.uint16), got)


def unfold(dev, fn, height, width):
    rng = np.random.default_rng(443 + 1024 * height + width)
    x = rng.integers(65536, size=(height, width, 1024), dtype=np.uint16)
    padded = np.pad(x, ((0, -height % 3), (0, -width % 3), (0, 0)))
    h, w = (height + 2) // 3, (width + 2) // 3
    ref = padded.reshape(h, 3, w, 3, 1024).transpose(0, 2, 4, 1, 3)
    lane = np.arange(9216, dtype=np.int32)
    table = 2 * ((lane % 9) * 1024 + lane // 9)
    with Buffers(dev) as mem:
        out, read = mem.output(ref.nbytes, True)
        launch(dev, fn, 48, [mem.input(x), mem.input(table), out, height, width])
        dev.sync()
        compare("down", height, width, 3, ref, read)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("elf", type=Path)
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--wide", action="store_true")
    cli.add_argument("--op", choices=["all", "qkv", "softmax", "ffn", "down"], default="all")
    args = cli.parse_args()
    with Device(args.device) as dev:
        dev.lib.aclrtGetSocName.restype = c.c_char_p
        if dev.lib.aclrtGetSocName() != b"Ascend910B2":
            raise ValueError("requires an Ascend910B2")
        binary = dev.load(args.elf)
        print("op,rows,columns,case,elements,different")
        if args.op in ("all", "qkv"):
            fn = dev.function(binary, "dsv41_vision_qkv")
            merge = dev.function(binary, "dsv41_vision_merge")
            sizes = [1, 3, 47, 48, 49, 127, 128, 129, 1521]
            for n in sizes + ([3025, 8418, 9216] if args.wide else []):
                projection(dev, fn, merge, n, 128)
        if args.op in ("all", "softmax"):
            fn = dev.function(binary, "dsv41_vision_softmax")
            sizes = [1521, 1872, 2944, 3025, 5280, 8418]
            if args.wide:
                sizes += [1500, 1535, 1536, 1537, 2047, 2048, 2049, 4095, 4096, 4097,
                          5329, 6400, 8100, 8191, 8192, 8193, 8464, 8556, 8649, 9215, 9216]
            for n in sizes:
                for q in (128, n % 128 or 1):
                    for spread in (6, 30, 0):
                        softmax(dev, fn, n, q, spread)
        if args.op in ("all", "ffn"):
            fn = dev.function(binary, "dsv41_vision_ffn")
            sizes = [1, 2, 3, 24, 31, 48, 63, 65, 95, 96, 97, 129, 641, 1521]
            for n in sizes + ([3025, 8418, 9216] if args.wide else []):
                activation(dev, fn, n)
        if args.op in ("all", "down"):
            fn = dev.function(binary, "dsv41_vision_down")
            grids = [(h, w) for h in range(1, 5) for w in range(1, 5)] + [(39, 39), (40, 41)]
            if args.wide:
                grids += [(87, 97), (96, 96), (1, 912), (912, 1), (31, 70), (69, 122)]
            for h, w in grids:
                unfold(dev, fn, h, w)


if __name__ == "__main__":
    main()
