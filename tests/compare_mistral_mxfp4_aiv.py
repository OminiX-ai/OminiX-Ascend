#!/usr/bin/env python3
"""Check MXFP4 expert selection, nibble order, scale bytes and BF16 output."""
import argparse
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, measure


def check_layout(dev, bins, name, trials):
    label = 'm5_mxfp4_' + name
    funcs = [dev.function(binary, label) for binary in bins]
    grouped = 'list' in name
    # The tile spans 448 groups of 32 weights. Exercise whole rows, partial
    # rows, wrap into the next expert, and repeated and non-monotonic IDs.
    cases = [
        (1, 1, 32), (3, 5, 96), (16, 61, 480), (3, 449, 32), (7, 15, 288),
        (4, 275, 2048), (10, 46, 896), (10, 47, 896), (10, 48, 896),
        (10, 49, 896), (5, 137, 1536), (5, 191, 1792), (3, 201, 3584),
        (4, 97, 4096), (2, 91, 4128), (9, 15, 7168), (7, 29, 14336),
        (2, 73, 14368), (3, 119, 16928),
    ]
    if grouped:
        # Last case crosses the 32-ID local window on a 48-core launch.
        cases += [(24, 37, 448), (64, 8, 32), (128, 3, 2048), (512, 1, 32), (1537, 1, 32)]
    code = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype='f')
    lut = np.concatenate((code, -code))
    for top, r, k in cases + [(8, 128, 512)]:
        rng = np.random.default_rng(3039 + top + r + k)
        e = top + 3
        raw = rng.integers(0, 256, (e, r, k // 2), dtype='u1')
        sc = rng.integers(64, 170, (e, r, k // 32), dtype='u1')
        ids = rng.integers(0, e, (3, top), dtype='i4')
        off = 0 if grouped else 2
        ids[off, 0] = 0
        if top > 1:
            ids[off, 1:min(top, 3)] = e - 1
        if (top, r, k) == (8, 128, 512):
            # Include subnormals and the reserved exponent. For this case
            # compare device behavior to the original kernel byte for byte.
            sc.flat[:] = np.arange(256, dtype='u1')
            validate = None
        else:
            # E2M1 values times these powers of two are exact BF16 values.
            inp = raw[ids[off]]
            nibbles = np.stack((inp & 15, inp >> 4), axis=-1)
            expected = lut[nibbles].reshape(top, r, k // 32, 32)
            powers = sc[ids[off], ..., None].astype('i4') - 127
            expected = np.ldexp(expected, powers).reshape(top, r, k)
            if 'w2' in name:
                expected = expected.transpose(1, 0, 2)
            expected = (expected.view('u4') >> 16).astype('u2').ravel()

            def validate(data):
                np.testing.assert_array_equal(data.view('u2'), expected)

        with Buffers(dev) as buf:
            inputs = [buf.input(x) for x in (raw, sc, ids)]
            tail = [top, r, k] if grouped else [off, top, r, k]
            runs, reads = [], []
            for side, fn in enumerate(funcs):
                out, read = buf.output(2 * top * r * k, side)
                runs.append(dev.launch(fn, 48, inputs + [out] + tail))
                reads.append(read)
            measure(f'{label},{top},{r},{k}', runs, reads, 20, trials, validate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('expected a positive trial count')
    print('kernel,experts,rows,k,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        bins = [dev.load(path / 'mistral5_aiv_kernels.elf') for path in (args.base, args.candidate)]
        for name in ['dequant_topk_rows', 'dequant_topk_w2_concat', 'dequant_expert_list_bf16']:
            check_layout(dev, bins, name, args.trials)


if __name__ == '__main__':
    main()
