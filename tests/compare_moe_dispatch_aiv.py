#!/usr/bin/env python3
"""Compare short DeepSeek and GLM W4A16 expansion to ACLNN routing on identical packets."""
import argparse
import ctypes as c
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, check, measure
from compare_qli_aiv import bf16


class Ref:
    """Own the tensor descriptors used by the reference ACLNN operation."""

    def __init__(self, dev, mem):
        self.api = c.CDLL('libopapi.so')
        self.api.aclCreateTensor.restype = c.c_void_p
        self.api.aclCreateIntArray.restype = c.c_void_p
        self.dev = dev
        self.mem = mem
        self.guards = []
        self.data = []

    def tensor(self, data, dtype, shape):
        rank = len(shape)
        dims = (c.c_int64 * rank)(*shape)
        strides = (c.c_int64 * rank)(*[int(np.prod(shape[k+1:])) for k in range(rank)])
        self.data.extend([dims, strides])
        p = c.c_void_p(self.api.aclCreateTensor(
            dims, c.c_uint64(rank), dtype, strides, c.c_int64(0), 2,
            dims, c.c_uint64(rank), c.c_void_p(data)))
        if not p:
            raise ValueError('aclCreateTensor returned null')
        self.guards.append((self.api.aclDestroyTensor, p))
        return p

    def array(self, *values):
        raw = (c.c_int64 * len(values))(*values)
        self.data.append(raw)
        p = c.c_void_p(self.api.aclCreateIntArray(raw, c.c_uint64(len(values))))
        if not p:
            raise ValueError('aclCreateIntArray returned null')
        self.guards.append((self.api.aclDestroyIntArray, p))
        return p

    def route(self, *args):
        ws, executor = c.c_uint64(), c.c_void_p()
        check(self.api.aclnnMoeInitRoutingV3GetWorkspaceSize(
            *args, c.byref(ws), c.byref(executor)), 'MoeInitRoutingV3 setup')
        temp = self.mem.alloc(ws.value) if ws.value else None
        check(self.api.aclnnMoeInitRoutingV3(temp, ws, executor, self.dev.stream),
              'MoeInitRoutingV3')

    def release(self):
        for fn, p in self.guards:
            check(fn(p), fn.__name__)


def record(dev, run):
    # Amortize host and graph replay overhead over the same number of
    # logical dispatches. measure() also runs one untimed warmup.
    graph = c.c_void_p()
    dev.call('aclmdlRICaptureBegin', dev.stream, 1)
    for _ in range(64):
        run()
    dev.call('aclmdlRICaptureEnd', dev.stream, c.byref(graph))

    def replay(count):
        assert count == 1 or count % 64 == 0
        for _ in range(max(1, count // 64)):
            dev.call('aclmdlRIExecuteAsync', graph, dev.stream)
        dev.sync()

    return replay, graph


def launch(dev, fn, blocks, values):
    args = (c.c_uint64 * len(values))(*values)
    dev.call('aclrtLaunchKernelWithHostArgs', fn, c.c_uint32(blocks), dev.stream, None,
             c.byref(args), c.c_size_t(c.sizeof(args)), None, 0)


def case(dev, unpack, route, rows, first, local, mode, trials, variant):
    glm, direct = variant.startswith('glm'), variant == 'glm-direct'
    k, h, experts, dtype = (8, 6144, 256, 1) if glm else (6, 5120, 384, 27)
    draft = variant == 'dspark'
    if draft:
        k, experts = 3, 128
    pairs, last = rows * k, first + local
    rng = np.random.default_rng(4213 + rows + first)
    pack = rng.integers(0, 256, size=(rows, h * 2 + (32 if draft else 64)), dtype=np.uint8)
    ids = rng.integers(0, experts, size=(rows, k), dtype=np.int32)
    if mode == 'empty':
        ids.fill(last % experts)
    if mode == 'full':
        ids = rng.integers(first, last, size=(rows, k), dtype=np.int32)
    if mode == 'same':
        ids.fill(first)
    if mode == 'edges':
        edges = [first, last - 1, (first - 1) % experts, last % experts,
                 first + 1, last - 2, first, last - 1]
        ids[:] = edges[:k]
    weights = rng.uniform(0.01, 0.5, size=ids.shape).astype('f')
    meta = pack.view('i')[:, h // 2:]
    meta[:, :k] = ids
    meta[:, k:2 * k] = weights.view('i')
    valid = (ids >= first) & (ids < last)
    active = int(valid.sum())
    # Build an independent oracle for stable expert expansion and inverse indices.
    slots = np.flatnonzero(valid.ravel())[np.argsort(ids[valid], kind='stable')]
    idx_ref = np.full(pairs, -1, dtype='i')
    idx_ref[slots] = np.arange(active)
    counts = np.bincount(ids[valid] - first, minlength=local).astype('q')
    expected = [pack[slots // k, :h * 2].flatten(), idx_ref.view('B'), counts.view('B')]
    if not direct:
        masked = np.where(valid, weights, 0.)
        rounded = masked.astype('e') if glm else bf16(masked)
        expected.append(rounded.view('B').flatten())
    expected = np.concatenate(expected)
    with Buffers(dev) as mem:
        ref = Ref(dev, mem)
        if direct:
            inp = mem.input(pack[:, :h * 2])
            ids_ptr = mem.input(ids)
        else:
            src = mem.input(pack)
            inp, _ = mem.output(rows * h * 2, 0)
            ids_ptr, _ = mem.output(pairs * 4, 0)
        scale, _ = mem.output(pairs * 4, 0)
        ops, readers, graphs = [], [], []
        for side in (0, 1):
            out = [mem.output(size, side) for size in [pairs * h * 2, pairs * 4, local * 8, pairs * 2]]
            px, pi, pc, pw = [a for a, _ in out]
            if direct:
                out.pop()
            if side == 0:
                t = ref.tensor
                i = c.c_int64
                # ACL_FLOAT16 = 1, ACL_BF16 = 27, ACL_INT32 = 3, ACL_INT64 = 9, ACL_FLOAT = 0.
                args = [t(inp, dtype, (rows, h)), t(ids_ptr, 3, (rows, k)), None, None,
                        i(pairs), i(0), i(experts), i(0), i(1), True, i(-1), ref.array(first, last), i(0),
                        t(px, dtype, (pairs, h)), t(pi, 3, (pairs,)), t(pc, 9, (local,)), t(scale, 0, (pairs,))]

                def run():
                    if not direct:
                        flag = first | (1 << 32) if glm else first
                        launch(dev, unpack, min(48, rows), [src, inp, ids_ptr, pw, rows, flag, last])
                    ref.route(*args)
            else:
                def run():
                    if direct:
                        args_in = [inp, ids_ptr, px, pi, pc, 0]
                    elif glm:
                        args_in = [src, 0, px, pi, pc, pw]
                    else:
                        args_in = [src, px, pi, pc, pw]
                    blocks = min(48, rows + (local + 7) // 8)
                    launch(dev, route, blocks, args_in + [rows, first, last])

            run()
            dev.sync()
            replay, graph = record(dev, run)
            graphs.append(graph)
            ops.append(replay)

            def read(outputs=out, candidate=side):
                data = [reader() for _, reader in outputs]
                if candidate:
                    np.testing.assert_array_equal(data[0][active * h * 2:], 0xa5)
                data[0] = data[0][:active * h * 2]
                return np.concatenate(data)

            readers.append(read)

        try:
            def validate(data):
                np.testing.assert_array_equal(data, expected)

            measure(f'{variant},{rows},{first},{local},{mode}',
                    ops, readers, 128 if rows <= 128 else 64, trials, validate)
        finally:
            for graph in graphs:
                dev.call('aclmdlRIDestroy', graph)
            ref.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--family', choices=['all', 'deepseek', 'dspark', 'glm-direct', 'glm-packed'], default='all')
    parser.add_argument('--max-rows', type=int, default=384,
                        help='upper row bound, inclusive (1 to 384, GLM capped at 256)')
    args = parser.parse_args()
    if not 1 <= args.max_rows <= 384:
        parser.error('expected 1 to 384 rows')
    if args.trials < 1:
        parser.error('expected a positive trial count')
    print('kernel,rows,first,local,mode,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        for variant in ('deepseek', 'dspark', 'glm-direct', 'glm-packed'):
            if args.family not in ('all', variant):
                continue
            if variant == 'dspark':
                name = 'dsv41_aiv_kernels.elf'
                unpack_name = 'dsv41_fused_unpack_mask_bf16'
                new_name = 'dsv41_dspark_unpack_route_bf16'
                ranks = [(0, 16), (48, 16), (112, 16), (88, 8)]
            elif variant == 'deepseek':
                name = 'dsv41_aiv_kernels.elf'
                unpack_name = 'dsv41_fused_unpack_mask_bf16_384'
                new_name = 'dsv41_unpack_route_small_bf16'
                ranks = [(0, 48), (144, 48), (336, 48), (216, 24)]
            else:
                name = 'glm53_aiv_kernels.elf'
                unpack_name = 'glm53_fused_unpack_mask_ep8_bf16'
                new_name = 'glm53_expand_small_f16'
                ranks = [(0, 32), (96, 32), (224, 32), (144, 16)]
            unpack = dev.function(dev.load(args.baseline / name), unpack_name)
            route = dev.function(dev.load(args.candidate / name), new_name)
            # 48 cores share token and group-count work. Include both sides
            # of the first worker wrap on each of the production EP sizes.
            limit = 256 if variant.startswith('glm') else 384
            shapes = [(n, a, b) for a, b in ranks for n in range(1, 9)]
            for first, local in ranks:
                workers = 48 - (local + 7) // 8
                sizes = {9, 16, workers, workers + 1, 64, 127, 128,
                         129, 192, 255, 256, limit - 1, limit}
                if limit > 256:
                    sizes.update((257, 320))
                shapes.extend((n, first, local) for n in sorted(sizes))
            # Also exercise a partial last count block and the widest shard.
            for local in (1, 3, 7, 8, 15, 61, 64):
                shapes.extend((n, 64, local) for n in (1, 37, 128, limit))
            for rows, first, local in shapes:
                if rows <= args.max_rows:
                    for mode in ('random', 'empty', 'edges', 'full', 'same'):
                        case(dev, unpack, route, rows, first, local, mode, args.trials, variant)


if __name__ == '__main__':
    main()
