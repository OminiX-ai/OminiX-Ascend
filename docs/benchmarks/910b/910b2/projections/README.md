# Short BF16 head projections on 910B2

GLM uses two small batched products around sparse attention. The first takes
192 input channels to 512, the second 512 to 256. The Cube loads the input and
weights directly, accumulates into FP32 and uses Fixpipe to write BF16 in
token-major order. This avoids materializing an extra transpose. The selected
kernel supports contiguous 8- or 16-head tensors and one through 64 rows.
The caller checks the input, weight and output permutations, devices, strides,
types and alignment. Other shapes and chips continue to use
`aclnnTransposeBatchMatMul`. Set `OMINIX_HEADS_DISABLE=1` before starting the
engine to use that reference for every shape.

The tile field encodes two schedules. The value 256 uses 256 output channels
and 32 rows. The value 129 uses 128 channels and 64 rows. The second schedule
gives more parallel work for the 8-head value projection and avoids a second
row pass on long 16-head calls.

## Measurements

On 910B2 with CANN 9.3, the final standalone kernel won 256 of 256 cases,
with median speedup **1.978×** and a 1.381× minimum. Three input sets per
shape yielded 230,031,360 equal output bytes. An independent test that cycled
through at least 512 MiB of weights for selected shapes won 16 of 16, with
median speedup 1.806×. See [all shapes](head_bmm.csv) and
[the address rotation comparison](timing_summary.csv).

The engine experiment toggled only the head kernel in the same executable.
Both arms used mixed INT4 experts and the same experimental W8A8 projections.
Each configuration used four process launches in reference, candidate,
candidate, reference order. For each shape, take the median of 14 timings
per arm, each timing covering four graph iterations. The final column is
the median of the nine ratios of reference to candidate latency.

| Configuration | Text layers | Faster shapes | Batch 1, query 1, 17 tokens | Median speedup |
|---|---:|---:|---:|---:|
| TP8 | 78 | 9 / 9 | 24.944 → 23.708 ms | 1.0372× |
| DP2/TP4 | 64 | 9 / 9 | 30.571 → 30.050 ms | 1.0172× |

The [outputs](glm_check.csv) include logits and greedy generation checks.
All four hashes agreed within each configuration. The data came from
GLM‑5.4-derived weights in the GLM‑5.3 engine. The 78-layer measurement
runs without repeating the middle layers. The shorter DP2 test reduces
weight memory. [Per-shape results](glm_replay.csv) retain both prefill and
decode, including slower first calls. Time spent capturing a graph and
loading a model is outside the decode measurement.

Separate diagnostic executables compared both outputs on the same stream
on every replay. The head tests covered 588,064 TP8 and 140,288 DP2 calls
with zero differing blocks. A [GLM‑5.4 text run](loop_check.csv) that actually
repeats layers checked another 29,520 head calls and 75,888 W8A8 calls.
Instrumentation uses its own scratch buffers. Its runtime is excluded.

## Alternatives and limitations

* A custom W8A8 kernel won 656 of 656 repeated-weight shapes. When rotating
  addresses it won 41 of 54, with median speedup 1.070×. On complete replays
  the median ratios were 0.954× and 0.991× for [DeepSeek](w8_ds.csv) and
  0.997× and 0.996× for [GLM](w8_glm.csv), TP8 and DP2 respectively. The
  shared expert can overlap with routed computation. Saving time on one
  stream does not ensure a shorter step. Keep native W8A8.
* Joint input projections of the query and KV states, optionally with the
  index weights, won all 32 [selected operator cases](joint_summary.csv).
  The [on-stream check](joint_check.csv) found no differences in 611,496
  projections. The [TP8 replay](joint_glm.csv) won two of nine shapes with
  median speedup 0.994×. Keep separate projections.
* Results for individual kernels and integration experiments use different
  controls. Their speedups cannot be multiplied into a serving estimate.

## Selective W8A8 projections

The 78-layer TP8 fixture with MTP kept native activation quantization and
shared FFN projections. Eight runs used masks 0, 3, 12, 1, 1, 12, 3 and 0.
Mask 0 used native W8A8. The three comparisons share the two reference
processes. Each candidate changes eligible shapes only. Widths in the
table refer to the local projection on this rank.

| Mask | Candidate input → output widths | Faster shapes | Median ratio |
|---:|---|---:|---:|
| 1 | 6144 → 2048 for up to 16 rows | 0/9 | 0.9852× |
| 3 | Mask 1 plus 6144 → 576 or 128 | 2/9 | 0.9871× |
| 12 | 2048 → 2048 plus 2048 → 6144 for up to 16 rows | 2/9 | 0.9973× |

Each [process](select_runs.csv) produced the same 91,165,096 bytes of
diagnostic output. The [step times](select_samples.csv) contain seven
four-replay trials at each shape per process. Divide the median native
time by the median candidate time for each shape. The median across
shapes stays below one. Keep native W8A8 on these projections.
Run `python3 check_selections.py` here to check the process order,
output digests and ratios.

## Combining the query projection and rotation

For a 256-channel query, one mixed kernel can send the first 192 channels
to the Cube and rotate the last 64 channels on the two vector subblocks.
The [operator comparison](query_operators.csv) matched 187,038,720 bytes
across 144 cases. Only one case ran faster. At one row with eight heads
and fixed weights, two launches took 5.33 µs and the mixed launch took
9.33 µs. With 16 heads the same comparison was 6.93 vs 12.39 µs.

The [graph comparison](query_graphs.csv) used the same executable for three
paths. Path 0 ran separate operators and kept the temporary buffer until
attention finished. Path 1 used the mixed kernel when eligible. Path 5 ran
the separate operators and returned the temporary storage earlier. Each
[decode case](query_pairs.csv) has 24 measured trials per path, with three
replays per trial. Trial order rotates and reverses. The TP8 run used 78
text layers and MTP. The DP2 run used 64 text layers. Both tests used the
GLM‑5.3 runtime with converted GLM‑5.4 weights. [Output digests](query_checks.csv)
matched the reference for each configuration.

| Mode | Faster mixed cases | Median speed ratio | One token at position 17, separate → mixed |
|---|---:|---:|---:|
| TP8 | 3/9 | 0.9951× | 22.186 → 22.695 ms |
| DP2/TP4 | 1/9 | 0.9932× | 28.233 → 28.574 ms |

Keep the separate kernels. Returning scratch earlier had no consistent
effect on latency. The prefill rows in the data include shapes outside
the 64-row kernel limit. See `reproduction/glm/query/run.sh` in the
measurement package for the private build and both experiments.

## Reproduction

On an idle 910B2 with the CANN environment active, use a free device index.
The test defaults to compiling the image in a private directory. Setting
`PROJECTION_ELFS` to the GLM Cargo build script output directory tests the
actual embedded image. The script alternates timing order and changes the
input after graph capture.

```sh
bash tests/compare_head_bmm.sh 7 --trials 13 --repeat 96
```
