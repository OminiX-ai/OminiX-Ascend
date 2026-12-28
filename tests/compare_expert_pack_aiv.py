#!/usr/bin/env python3
"""Compare the expert loader's weight and scale packing kernels to plain NumPy."""

import argparse
import statistics as st
import time
from pathlib import Path

import numpy as np
from compare_model_aiv import Buffers, Device

mag = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], np.float32)
values = np.r_[mag, -mag]
steps = np.array([0.5, 4 / 7, 0.625, 2 / 3, 5 / 7, 0.75, 0.8, 6 / 7], np.float32)
scaled = values[None, :] / steps[:, None]
absolute = np.abs(scaled)
whole = np.floor(absolute)
qfloat = ((whole + (absolute - whole >= 0.5)) * np.sign(scaled)).clip(-7.0, 7.0)
codes = (qfloat.astype(np.int32) & 15).astype(np.uint8)
diff = mag - qfloat[:, :8] * steps[:, None]
errors = diff * diff
s_exp = np.ldexp(np.ones(256, np.float32), np.r_[np.arange(-127, 128), 0])
s_exp[-1] = 0.0
scale_bits = (s_exp * steps[:, None]).view(np.uint32)
scale_lut = ((scale_bits + 0x7FFF + ((scale_bits >> 16) & 1)) >> 16).astype(np.uint16)


def lookup(mx):
    data = np.zeros(4160 if mx else (1152 + 1024 + 32768), np.uint32)
    p = np.arange(1024)
    data[:1024] = (p // 16 + p % 16 * 4 * 64) * 2
    b = np.arange(256, dtype=np.uint16)
    if not mx:
        data[1024:1152].view(np.uint16)[:] = (b & 15 ^ 8) | ((b >> 4 ^ 8) << 8)
        data[1152:2176] = (p // 64 + p % 64 * 16) * 2
        codes16 = np.arange(65536, dtype=np.uint32)
        bits = codes16 << 16
        with np.errstate(over="ignore", invalid="ignore"):
            mapping = bits.view(np.float32).astype(np.float16).view(np.uint16)
        data[2176:].view(np.uint16)[codes16 ^ 32768] = mapping
        return data
    for j in range(2):
        for i in range(4):
            m = 1 + 4 * j + i
            cnt = ((b & 7) == m).astype(np.uint32) + ((b >> 4 & 7) == m)
            data[1024 + 256 * j : 1280 + 256 * j].view(np.float32)[:] += cnt << (6 * i)
    data[1536:1600] = errors.view(np.uint32).ravel()
    data[1600:1856] = (b // 4 * 32 + b % 4) * 2
    data[1856:2112] = (b // 64 + b % 64 * 4) * 2
    pair = codes[:, b & 15].astype(np.uint16) | (codes[:, b >> 4].astype(np.uint16) << 8)
    data[2112:3136].view(np.uint16)[:] = pair.ravel()
    data[3136:].view(np.uint16)[:] = scale_lut.ravel()
    return data


def reference(x, exp, mx):
    batch, n, half = x.shape
    k = 2 * half
    dest = np.empty((batch, k, n // 2), np.uint8)
    sf = np.empty((batch, k // 32, n), np.uint16) if mx else None
    for i in range(batch):
        for a in range(0, n, 128):
            sub = x[i, a : a + 128]
            r = len(sub)
            dense = np.empty((r, k), np.uint8)
            dense[:, ::2] = sub & 15
            dense[:, 1::2] = sub >> 4
            if mx:
                groups = dense.reshape(-1, 32)
                unsigned = groups & 7
                err = np.zeros((len(groups), 8), np.float32)
                for j in range(1, 8):
                    count = (unsigned == j).sum(1, dtype=np.float32)
                    err += count[:, None] * errors[:, j]
                best = err.argmin(1)
                sf[i, :, a : a + r] = scale_lut[best.reshape(r, -1), exp[i, a : a + r]].T
                dense = codes[best[:, None], groups].reshape(r, k)
            else:
                dense ^= 8
            dest[i, :, a // 2 : (a + r) // 2] = (dense[::2] | (dense[1::2] << 4)).T
    return dest, sf


def check(dev, fn, mx, shape, trials, pattern=0, scale=None):
    batch, n, k = shape
    rng = np.random.default_rng(331 + n + k + batch + pattern)
    packed = rng.integers(0, 256, (batch, n, k // 2), dtype=np.uint8)
    exp = rng.integers(0, 256, (batch, n, k // 32), dtype=np.uint8)
    exp.flat[:256] = np.arange(256)
    packed.flat[:256] = np.arange(256)
    if pattern == 1:
        packed.reshape(-1, 16)[:] = np.arange(packed.size // 16, dtype=np.uint8)[:, None]
    if pattern == 2:
        packed[:] = rng.choice([0x00, 0x80, 0x08, 0x88], size=packed.shape)
        packed.reshape(-1, 16)[:, 0] = np.arange(packed.size // 16, dtype=np.uint8)
    if pattern == 3:
        packed[:] = rng.choice([0x17, 0x81, 0x88, 0x37, 0xB5, 0x29, 0xCD], size=packed.shape)
    wp, sc = reference(packed, exp, mx)
    with Buffers(dev) as mem:
        w = mem.input(packed)
        tbl = mem.input(lookup(mx))
        out, read = mem.output(wp.nbytes, 0)
        if mx:
            sb, rs = mem.output(sc.nbytes, 1)
            args = [w, mem.input(exp), tbl, out, sb, *shape]
        else:
            if k % 2048 == 0:
                values = rng.integers(0, 65536, (batch, n, k // 128), dtype=np.uint16)
                if values.size >= 65536:
                    values.flat[:65536] = np.arange(65536, dtype=np.uint16)
                codes16 = values.astype(np.uint32)
                with np.errstate(over="ignore", invalid="ignore"):
                    sc = (
                        (codes16 << 16)
                        .view(np.float32)
                        .astype(np.float16)
                        .view(np.uint16)
                        .transpose(0, 2, 1)
                        .copy()
                    )
                sb, rs = mem.output(sc.nbytes, 1)
                args = [w, mem.input(values), tbl, out, sb, *shape]
                op = dev.launch(scale[0], 48, args)
                op(1)
                np.testing.assert_array_equal(rs().view(np.uint16), sc.ravel())
            else:
                args = [w, 0, tbl, out, 0, *shape]
        run = dev.launch(fn, 48, args)

        def verify():
            if mx:
                raw = rs().view(np.uint16).reshape(sc.shape)
                if np.any(raw != sc):
                    pos = np.argwhere(raw != sc)[:8]
                    print(
                        "scales",
                        np.sum(raw != sc),
                        [(t.tolist(), int(raw[tuple(t)]), int(sc[tuple(t)])) for t in pos],
                    )
                np.testing.assert_array_equal(raw, sc)
            got = read().reshape(wp.shape)
            if np.any(got != wp):
                pos = np.argwhere(got != wp)[:8]
                print(
                    "weights",
                    np.sum(got != wp),
                    [(t.tolist(), int(got[tuple(t)]), int(wp[tuple(t)])) for t in pos],
                )
            np.testing.assert_array_equal(got, wp)

        run(1)
        verify()
        if not mx and k % 2048 == 0:
            for name, kernel, expected in (
                ("glm53_scales", scale[0], sc),
                ("glm53_scales_f16", scale[1], values.transpose(0, 2, 1)),
            ):
                op = dev.launch(kernel, 48, args)
                op(1)
                np.testing.assert_array_equal(rs().view(np.uint16), expected.ravel())
                vals = []
                for _ in range(trials):
                    start = time.perf_counter()
                    op(16)
                    vals.append((time.perf_counter() - start) * 1e6 / 16)
                np.testing.assert_array_equal(rs().view(np.uint16), expected.ravel())
                print(
                    name,
                    *shape,
                    pattern,
                    expected.nbytes,
                    0,
                    trials,
                    16,
                    round(st.median(vals), 3),
                    round(expected.nbytes / st.median(vals) * 1e-3, 3),
                    sep=",",
                    flush=True,
                )
        times = []
        it = max(1, min(36, 16000000 // wp.size))
        for _ in range(trials):
            start = time.perf_counter()
            run(it)
            times.append((time.perf_counter() - start) * 1e6 / it)
        verify()
        b = wp.nbytes + (sc.nbytes if mx else 0)
        print(
            "dsv41" if mx else "glm53",
            *shape,
            pattern,
            b,
            0,
            trials,
            it,
            round(st.median(times), 3),
            round(b / st.median(times) * 1e-3, 3),
            sep=",",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--trials", type=int, default=15)
    p.add_argument("--small", action="store_true")
    p.add_argument("--family", default="both", choices=["dsv41", "glm53", "both"])
    a = p.parse_args()
    if a.trials < 1:
        p.error("--trials must be positive")
    print("kernel,matrices,rows,cols,pattern,bytes,differences,trials,launches,us,gb_s")
    with Device(a.device) as d:
        for mx, label in [(False, "glm53"), (True, "dsv41")]:
            if a.family not in ("both", label):
                continue
            obj = d.load(a.candidate / (label + "_aiv_kernels.elf"))
            fn = d.function(obj, label + "_expert_pack")
            scale = None
            if not mx:
                scale = (d.function(obj, "glm53_expert_scales"), d.function(obj, "glm53_expert_scales_f16"))
            for sh in [(1, 64, 128), (3, 128, 256), (2, 192, 384), (5, 64, 1024), (2, 192, 2048)]:
                for pat in range(4):
                    check(d, fn, mx, sh, a.trials, pat, scale)
            # Real routed projections, plus batched projections at full K.
            if not a.small:
                shapes = (
                    [(1, 4608, 5120), (1, 5120, 2304), (3, 256, 5120), (5, 512, 2304)]
                    if mx
                    else [(1, 4096, 6144), (1, 6144, 2048), (5, 256, 6144), (10, 512, 2048)]
                )
                for shape in shapes:
                    check(d, fn, mx, shape, a.trials, scale=scale)
