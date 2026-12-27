#!/usr/bin/env python3
"""Run paired Ascend C tests against the ELF headers from two source trees.

Requires NumPy and a sourced CANN 9.3 environment on an Ascend 910B.
No installed model runtime or checkpoint is required.
"""
import argparse
import ctypes as c
from pathlib import Path
import re
import statistics
import time

import numpy as np


class Options(c.Structure):
    _fields_ = [('options', c.c_void_p), ('numOpt', c.c_size_t)]


def check(code, name):
    if code:
        raise RuntimeError(f'{name} failed with ACL status {code}')


class Device:
    def __init__(self, index):
        self.lib = c.CDLL('libascendcl.so')
        self.index = index
        self.stream = c.c_void_p()
        self.binaries = []

    def __enter__(self):
        self.call('aclInit', None)
        self.call('aclrtSetDevice', self.index)
        self.call('aclrtCreateStream', c.byref(self.stream))
        return self

    def __exit__(self, *args):
        self.sync()
        for handle, _ in self.binaries:
            self.call('aclrtBinaryUnLoad', handle)
        self.call('aclrtDestroyStream', self.stream)
        self.call('aclrtResetDevice', self.index)
        self.call('aclFinalize')

    def call(self, name, *args):
        check(getattr(self.lib, name)(*args), name)

    def sync(self):
        self.call('aclrtSynchronizeStream', self.stream)

    def load(self, header):
        blob = header.read_bytes() if header.suffix == ".elf" else bytes.fromhex(''.join(re.findall(r'0x([a-fA-F0-9]{2})', header.read_text())))
        if not blob.startswith(b'\x7fELF'):
            raise ValueError(f'{header} is missing its ELF data')
        handle = c.c_void_p()
        magic = (c.c_uint32 * 5)(2, 0x41415246, 0, 0, 0)
        options = Options(c.addressof(magic), 1)
        self.call('aclrtBinaryLoadFromData', c.c_char_p(blob), c.c_size_t(len(blob)),
                  c.byref(options), c.byref(handle))
        self.binaries.append((handle, blob))
        return handle

    def function(self, handle, name):
        result = c.c_void_p()
        self.call('aclrtBinaryGetFunction', handle, name.encode(), c.byref(result))
        return result

    def launch(self, fn, blocks, values):
        packed = (c.c_uint64 * len(values))(*values)
        args = (fn, c.c_uint32(blocks), self.stream, None, c.byref(packed),
                c.c_size_t(c.sizeof(packed)), None, 0)
        launch = self.lib.aclrtLaunchKernelWithHostArgs

        def run(count):
            for _ in range(count):
                check(launch(*args), 'aclrtLaunchKernelWithHostArgs')
            self.sync()
        return run


class Buffers:
    """Guard the ends of each output and poison unwritten bytes differently."""
    guard = 64

    def __init__(self, dev):
        self.dev = dev
        self.pointers = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        for ptr in self.pointers:
            self.dev.call('aclrtFree', ptr)

    def alloc(self, size):
        ptr = c.c_void_p()
        self.dev.call('aclrtMalloc', c.byref(ptr), c.c_size_t(size), 2)
        self.pointers.append(ptr)
        return ptr

    def input(self, array):
        array = np.ascontiguousarray(array)
        ptr = self.alloc(array.nbytes)
        self.dev.call('aclrtMemcpy', ptr, c.c_size_t(array.nbytes),
                      c.c_void_p(array.ctypes.data), c.c_size_t(array.nbytes), 1)
        return ptr.value

    def output(self, size, side):
        n = c.c_size_t(size + 2 * self.guard)
        ptr = self.alloc(n.value)
        poison = 0xa5 if side else 0x5a
        self.dev.call('aclrtMemset', ptr, n, poison, n)

        def read():
            buf = np.empty(n.value, np.uint8)
            self.dev.call('aclrtMemcpy', c.c_void_p(buf.ctypes.data), n, ptr, n, 2)
            if np.any(buf[:self.guard] != poison) or np.any(buf[-self.guard:] != poison):
                raise AssertionError('device write outside the output')
            return buf[self.guard:-self.guard]
        return ptr.value + self.guard, read


def bits(value):
    return int(np.float32(value).view(np.uint32))


def measure(name, run, read, repeat, trials, validate=None, reset=None):
    for side, op in enumerate(run):
        if reset:
            reset[side]()
        op(1)
    ref, got = [f() for f in read]
    diff = np.count_nonzero(ref != got)
    if diff:
        pos = np.flatnonzero(ref != got)[:5]
        raise AssertionError(f'{name} differs at {diff}/{ref.size} bytes, '
                             f'first offsets {pos} stock {ref[pos]} new {got[pos]}')
    if validate:
        validate(got)
    times = [[], []]
    for i in range(trials):
        for side in (i % 2, 1 - i % 2):
            if reset:
                reset[side]()
            start = time.perf_counter()
            run[side](repeat)
            times[side].append((time.perf_counter() - start) * 1e6 / repeat)
    for side, f in enumerate(read):
        if reset:
            reset[side]()
            run[side](1)
        if not np.array_equal(f(), ref):
            raise AssertionError(f'{name} changed across repeated launches')
    a, b = map(statistics.median, times)
    print(f'{name},{ref.size},{diff},{trials},{repeat},{a:.3f},{b:.3f},{a/b:.3f}', flush=True)


def pack_qkv(dev, bins, args, image):
    name = 'qimg21_qkv_rope_pack_ulysses_i8' if image else 'h3_fused_qkv_rope_pack_ulysses_i8'
    funcs = [dev.function(b, name) for b in bins]
    cases = ([(2, 2, 16, 128), (6, 4, 8, 128), (10, 8, 4, 128),
              (96, 8, 4, 128), (514, 8, 4, 128), (1024, 4, 8, 128), (2048, 2, 16, 128)]
             if image else
             [(2, 8, 7, 0), (4, 8, 7, 96), (6, 4, 8, 128), (10, 2, 4, 64),
              (98, 8, 7, 96), (512, 8, 7, 0), (768, 8, 7, 96), (1024, 8, 7, 96),
              (2048, 8, 7, 96), (3072, 8, 7, 96), (3584, 8, 7, 96), (4094, 8, 7, 96),
              (4096, 8, 7, 96), (4100, 8, 7, 96), (4736, 8, 7, 96), (6144, 8, 7, 96), (8192, 8, 7, 96)])
    for rows, peers, local, rot in cases:
        rng = np.random.default_rng(51 + rows)
        stride = (local + 7) & ~7
        shape = (rows, 3, peers, local, 128)
        src = rng.standard_normal(shape, dtype=np.float32).astype(np.float16)
        # Include exact zeros, subnormal scales, and extreme finite inputs.
        src[0, :, 0, 0] = 0
        src[0, :, 0, 1] *= np.float16(2.0**-16)
        src[0, 2, 0, 2, :2] = [-65504, 65504]
        dtype = np.float32 if image else np.float16
        w = rng.uniform(.5, 1.5, (2, 128)).astype(dtype)
        off = 5 if image else 0
        rope_rows = rows + off - 1 if image else rows
        angle = rng.uniform(-5, 5, (rope_rows, 128)).astype(np.float32)
        angle[:, rot:] = 0
        size = peers * 3 * rows * (local * 128 + 2 * stride)
        tail = ([rows, off, rope_rows, peers, local] if image else
                [rows, peers, local, rot]) + [bits(1.e-6 if image else 1.e-5)]

        def validate(arr):
            # Independent V-plane check. FP16 scale rounding precedes inversion.
            chunk = arr.reshape(peers, -1)
            count = 3 * rows * local * 128
            data = chunk[:, :count].view(np.int8).reshape(peers, 3, rows, local, 128)
            scale = np.ascontiguousarray(chunk[:, count:]).view(np.float16).reshape(peers, 3, rows, stride)
            if not np.all(scale[:, :, :, local:] == np.float16(1.e-7)):
                raise AssertionError('incorrect scale padding')
            v = src[:min(rows, 4), 2].transpose(1, 0, 2, 3).astype(np.float32)
            sc = np.maximum(np.abs(v).max(axis=-1) / 127, 1.e-7).astype(np.float16)
            if not np.array_equal(scale[:, 2, :v.shape[1], :local], sc):
                raise AssertionError('incorrect V scales')
            q = v * (1.0 / sc.astype(np.float32))[..., None]
            q = np.clip(q, -127, 127).astype(np.float16)
            if not np.array_equal(data[:, 2, :v.shape[1]], np.rint(q).astype(np.int8)):
                i = np.where(data[:, 2, :v.shape[1]] != np.rint(q).astype(np.int8))
                raise AssertionError(f'incorrect V quantization {q[i][:8]} vs {data[:, 2, :v.shape[1]][i][:8]}')

        with Buffers(dev) as mem:
            inputs = [mem.input(x) for x in [src, w[0], w[1]]]
            inputs += [mem.input(np.cos(angle)), mem.input(np.sin(angle))] if rot else [0, 0]
            outputs = [mem.output(size, i) for i in range(2)]
            ops = [dev.launch(f, min(rows // 2, 48), inputs + [ptr] + tail)
                   for f, (ptr, _) in zip(funcs, outputs)]
            label = f'{name},{rows},{peers},{local},{rot}'
            measure(label, ops, [r for _, r in outputs], max(2, min(64, 4096 // rows)),
                    args.trials, validate)



def image_adaln(dev, bins, args):
    name = 'qimg21_fused_adaln_quant_i8_f16'
    funcs = [dev.function(b, name) for b in bins]
    for rows, width, flags, text in [
        (1, 4096, 8, 0), (8, 4096, 9, 0), (14, 4096, 15, 5),
        (41, 4096, 7, 8), (48, 4096, 10, 16), (49, 4096, 11, 23),
        (512, 4096, 9, 0), (520, 4096, 11, 41), (1032, 4096, 11, 75),
        (2048, 4096, 5, 0), (512, 4096, 17, 0), (3081, 128, 15, 819),
    ]:
        rng = np.random.default_rng(8 + rows)
        shape = (rows, width)
        h = rng.standard_normal(shape, dtype=np.float32).astype(np.float16)
        with Buffers(dev) as mem:
            delta = mem.input(rng.standard_normal(shape, dtype=np.float32).astype(np.float16)) if flags & 1 else 0
            m = (2 if flags & 2 else 1, width)
            scale = mem.input(rng.uniform(.5, 1.5, m).astype(np.float32)) if not flags & 16 else 0
            gate = mem.input(rng.uniform(-.75, .75, m).astype(np.float32)) if flags & 1 else 0
            ops, reads, reset = [], [], []
            for side, fn in enumerate(funcs):
                hp, rh = mem.output(h.nbytes, side)
                reset.append(lambda p=hp: dev.call('aclrtMemcpy', c.c_void_p(p), c.c_size_t(h.nbytes),
                                                  c.c_void_p(h.ctypes.data), c.c_size_t(h.nbytes), 1))
                fields = [rh]
                outputs = []
                for bit, n in [(4, h.nbytes), (8, h.size), (8, ((rows + 7) & ~7) * 4)]:
                    if flags & bit:
                        ptr, read = mem.output(n, side)
                        fields.append(read)
                        outputs.append(ptr)
                    else:
                        outputs.append(0)
                reads.append(lambda f=fields: np.concatenate([r() for r in f]))
                values = [hp, delta, scale, gate] + outputs + [rows, width, text, bits(1.e-6), flags]
                blocks = min(rows if side else (rows + 7) // 8, 48)
                ops.append(dev.launch(fn, blocks, values))
            label = f'{name},{rows},{width},{flags},{text}'
            measure(label, ops, reads, max(3, min(64, 4096 // rows)), args.trials, reset=reset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--model', choices=['all', 'image', 'h3', 'adaln'], default='all')
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    print('kernel,rows,peers_or_width,heads_or_flags,rot_or_text,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        for model, header in [('image', 'qwen_image21/qimg21_aiv_kernels_elf.h'),
                              ('h3', 'minimax_h3/h3_aiv_kernels_elf.h')]:
            if args.model in ('all', model) or (model == 'image' and args.model == 'adaln'):
                bins = [dev.load(root / header) for root in (args.baseline, args.candidate)]
                if args.model != 'adaln':
                    pack_qkv(dev, bins, args, model == 'image')
                if model == 'image':
                    image_adaln(dev, bins, args)


if __name__ == '__main__':
    main()
