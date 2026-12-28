# Euler step guard cases

On 910B2, both private Euler kernels and their shared implementations rounded
the last DMA beyond some unaligned lengths. The check reserves 32 spare
elements after the requested end and two outer 64-byte guards. It compares
the updated latent, the rounded FP16 result where present, and the untouched
suffix with a CPU calculation for three input patterns.

| Path | Affected lengths out of 61, before → after | Median ratio on 14 timed lengths |
| --- | --- | --- |
| Qwen Image FP16, private | 46 → 0 | 1.0030 |
| Qwen Image FP16, shared | 46 → 0 | 1.0353 |
| H3 FP32, private | 43 → 0 | 1.0093 |
| H3 FP32, shared | 43 → 0 | 1.0049 |

Use the shared library from commit 1f84ae1 or newer with the corresponding
private images. In each CSV the two suffix counts sum the number of changed
elements across three inputs. All active output bytes matched. The separate
private.csv covers 36 Qwen Image and H3 kernel cases on the new image,
including 1,043,437,664 compared bytes. The shared reference suite and all
155 A/B cases passed. No video or image generation speedup is inferred here.

Run with a sourced CANN 9.3 environment and NumPy on an available 910B2 device.

~~~bash
python3 tests/compare_euler.py . ../ominix-aiv-kernels --device 7 --trials 18 \
    --old-engine "$PREVIOUS_ENGINE" --old-shared "$PREVIOUS_AIV"
~~~

Both old paths are optional. The script sizes the old shared launch for
4096 elements per block and the new shared launch for 8192. The private
launch remains at 48 blocks.
