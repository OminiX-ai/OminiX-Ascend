#!/usr/bin/env python3
"""Compare the DeepSeek ViT BMM, FP32 softmax and value BMM with the B2 layout.

Partition the length range with --shard INDEX COUNT. Each length runs a full
tile and, when needed, the last tile. Output and guards must match exactly.
"""
import argparse
from contextlib import ExitStack
import ctypes as c
from pathlib import Path

import numpy as np

from compare_deepseek_vision import Buffers, Device, Native, bf16, launch


def k_transpose(op, ptr, ld):
    shape = (c.c_int64 * 3)(16, 64, ld)
    strides = (c.c_int64 * 3)(ld * 64, 1, 64)
    storage = (c.c_int64 * 3)(16, ld, 64)
    op.data.extend([shape, strides, storage])
    t = c.c_void_p(op.api.aclCreateTensor(shape, c.c_uint64(3), 27, strides, c.c_int64(0), 2,
                                         storage, c.c_uint64(3), c.c_void_p(ptr)))
    if not t:
        raise ValueError("cannot create K transpose")
    op.guards.append((op.api.aclDestroyTensor, t))
    return t


def evaluate(dev, fn, inputs, n, ld, report, check_probs):
    query, key, value = inputs
    with Buffers(dev) as shared, ExitStack() as desc:
        ops = Native(dev, shared)
        desc.callback(ops.release)
        # Match the checkpoint path's physically transposed K and contiguous V.
        kt = ops.tensor(shared.input(key[:, :n].transpose(0, 2, 1)), 27, (16, 64, n))
        vt = ops.tensor(shared.input(value[:, :n]), 27, (16, n, 64))
        k = np.zeros((16, ld, 64), np.uint16)
        k[:, :n] = key[:, :n]
        kt_new = k_transpose(ops, shared.input(k), ld)

        ops.api.aclCreateScalar.restype = c.c_void_p
        scale = c.c_float(0.125)
        scalar = c.c_void_p(ops.api.aclCreateScalar(c.byref(scale), 0))
        if not scalar:
            raise ValueError("cannot create scale")
        ops.guards.append((ops.api.aclDestroyScalar, scalar))
        for rows in [128] + ([n % 128] if n % 128 else []):
            with Buffers(dev) as mem, ExitStack() as stack:
                op = Native(dev, mem)
                stack.callback(op.release)
                shape = (16, rows, 64)
                size = 16 * rows * n
                elements = 16 * rows * 64
                q = op.tensor(mem.input(query[:, :rows]), 27, shape)
                out, read = mem.output(elements * 2, False)
                new_out, got = mem.output(elements * 2, True)
                old_scores = op.tensor(mem.alloc(size * 2).value, 27, (16, rows, n))
                src, scaled, probs = [op.tensor(mem.alloc(size * 4).value, 0, (16, rows, n)) for _ in range(3)]
                bf, read_bf = mem.output(size * 2, False)
                bf_t = op.tensor(bf, 27, (16, rows, n))
                total = 16 * rows * ld
                scores = mem.alloc(total * 2).value
                p, read_p = mem.output(size * 2, True)
                score_t = op.tensor(scores, 27, (16, rows, ld))
                prob_t = op.tensor(p, 27, (16, rows, n))
                op.call("aclnnBatchMatMul", q, kt, old_scores, c.c_int8(0))
                op.call("aclnnCast", old_scores, 0, src)
                op.call("aclnnMuls", src, scalar, scaled)
                op.call("aclnnSoftmax", scaled, c.c_int64(-1), probs)
                op.call("aclnnCast", probs, 27, bf_t)
                op.call("aclnnBatchMatMul", bf_t, vt, op.tensor(out, 27, shape), c.c_int8(0))
                op.call("aclnnBatchMatMul", q, kt_new, score_t, c.c_int8(0))
                launch(dev, fn, 48, [scores, p, 16 * rows, n])
                op.call("aclnnBatchMatMul", prob_t, vt, op.tensor(new_out, 27, shape), c.c_int8(0))
                dev.sync()
                a = read().view(np.uint16)
                b = got().view(np.uint16)
                changes = int(np.count_nonzero(a != b))
                if not np.any(a) or np.any((a & 0x7f80) == 0x7f80):
                    raise ValueError(f"invalid attention output at {n}x{rows}")
                checked = different = 0
                if check_probs or changes:
                    expected = read_bf().view(np.uint16).reshape(-1, n)
                    actual = read_p().view(np.uint16).reshape(-1, n)
                    checked = size
                    different = int(np.count_nonzero(expected != actual))
                report(n, rows, ld, elements, changes, checked, different)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("elf", type=Path)
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--lengths", default="1500,1521,1536,2049,3025,5280,8418,9216")
    cli.add_argument("--shard", type=int, nargs=2, default=[0, 1])
    cli.add_argument("--all", action="store_true")
    cli.add_argument("--probabilities", action="store_true")
    args = cli.parse_args()
    index, shards = args.shard
    if not 0 <= index < shards:
        cli.error("expected 0 <= INDEX < COUNT")
    lengths = list(range(1500, 9217)) if args.all else [int(x) for x in args.lengths.split(",")]
    rng = np.random.default_rng(9876)
    inputs = tuple(bf16(rng.standard_normal((16, m, 64), dtype=np.float32) * amp)
                   for m, amp in ((128, 2), (9216, 2), (9216, 1)))
    errors = []

    def report(*row):
        print(*row, sep=",", flush=True)
        if row[4] or row[6]:
            errors.append(row[:3])

    print("patches,rows,stride,elements,different,probs,prob_errors")
    with Device(args.device) as dev:
        dev.lib.aclrtGetSocName.restype = c.c_char_p
        if dev.lib.aclrtGetSocName() != b"Ascend910B2":
            raise ValueError("requires an Ascend910B2")
        fn = dev.function(dev.load(args.elf), "dsv41_vision_softmax")
        for n in lengths[index::shards]:
            if n < 1500 or n > 9216:
                cli.error("patch count outside [1500, 9216]")
            ld = (n + 64 - 1) // 64 * 64
            evaluate(dev, fn, inputs, n, ld, report, args.probabilities)
    if errors:
        raise ValueError(f"{len(errors)} mismatching cases, first examples {errors[:5]}")


if __name__ == "__main__":
    main()
