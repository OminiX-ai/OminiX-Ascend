# GLM expert selection on eight Ascend 910B2 devices

One token selects eight distinct experts. A rank in the 32-local-expert
TP8 path can represent its subset with one bit per expert. The dispatcher
still writes the 32 counts for SwiGLU. It appends an aligned 32-byte block
containing the bitmap. Both mixed FP16 × INT4 projections visit set bits
in increasing expert order. An empty rank skips the projections. A disabled
dispatcher, unsupported weight layout, or another batch size retains the
count input. Set `OMINIX_W4_BITMAP_DISABLE=1` before starting the process
to force counts. The 16-local-expert path also uses counts.

## What changed

The GLM-5.3 engine used converted GLM-5.4 weights as a compatible text
fixture. These runs omit the additional GLM-5.4 layer passes. The engine
test varied only the route representation for eligible calls. The process
order was counts, bitmap, bitmap, counts. Each timed shape used seven
measurements of four calls each. All four complete output buffers matched
within each mode, including the greedy and speculative checks in TP8.

| Configuration | Context | Counts, ms | Bitmap enabled, ms | Ratio |
| --- | ---: | ---: | ---: | ---: |
| TP8, 78 layers and MTP, one token | 17 | 22.278 | 21.914 | 1.0166× |
| TP8, 78 layers and MTP, one token | 512 | 24.398 | 23.953 | 1.0185× |

The median across **all** nine shapes was 1.0018×, including calls outside
the selector. The 64-layer DP2/TP4 control used counts on both sides and
measured 1.0003×. Timing includes graph replay. It excludes model loading
and prefill. Both are recorded separately in the accompanying data.

The earlier within-process check selected twelve contexts from 17 to 2,102
tokens. With specialized normalization enabled, the bitmap was faster in
287 of 288 paired samples with a median ratio of 1.0190× (arms 5 and 21).
The corresponding check without specialized normalization gave 1.0207×
(arms 1 and 17). DeepSeek showed substantially more variation and retains
count-based routing. Its exploratory results use the xad243 label.

## Longer sequences

The four prefill schedules used the same weights. Every trial checked the
greedy ID, final hidden vector and all vocabulary logits. For each mode,
seven shapes × four schedules × eighteen repeats passed. The middle
sixteen repeats form the timing sample. The dynamic dual schedule beat
the selected fixed schedule on one of seven TP8 shapes and three of seven
DP2 shapes. Median ratios were 0.9972× and 0.9985×. Keep the fixed schedule.

## Verification

On a sourced CANN 9.3 host use `tests/compare_glm_dispatch_one.py` with
the GLM AIV ELF, with and without `--bitmap`. There were 96 cases with
32 local experts and 192 cases with 16 per run. Use
`tests/compare_w4a16_mixed.py --bitmap` with the mixed GLM ELF to check
both projections across all 32 one-hot positions and 11 additional
patterns including empty ranks. The checks also protect padding and
output guards. Run `python3 check_bitmap.py` here to verify the saved
case counts, timing calculations and output digest agreement.
