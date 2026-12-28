# Ascend 910B1 and 910B2 AIV optimization

## 1. Goal

Reduce measured vector-kernel latency for each of the seven native model families on 910B1 and 910B2 while retaining the numerical behavior of the deployed kernels on supported model shapes.

## 2. Non-goals

No model, weight, precision, or service configuration changes. No in-place replacement of running servers. Standalone kernel gains do not establish end-to-end speedups.

## 3. Current state

The starting OminiX-Ascend tree at 95c7817e0 matches upstream c7f1c935. The working directory also has pending cache and semantic-boundary changes that are outside this optimization. The shared library moved from `1b762bf` to `80bbfe0`. The stock 28-kernel suite passed on B1, and both B1 and B2 passed the 32-case RAM gather and long QLI probes. Each chip type passed 28 shared reference checks, 155 shared comparisons, 307 private DeepSeek and GLM cases, 444 router and exchange cases, 268 private Mistral cases, 45 greedy readout cases, 81 visual cases, 75 H3 attention cases, 191 H3 decoder cases and 268 speech cases. The integrated Mistral release passed all five suites on eight B2s, and all eleven native operator suites passed on each chip type. All 113 workspace tests passed on aarch64 before the last Mistral changes. Four real-weight speech trials per server matched locally, including 14 ASR transcripts and nine WAV files. The visual release matched all four image latents and three complete H3 videos including audio. The three rectangular PNGs changed where the original VAE skipped writes. The baseline and optimized text-only Mistral runs on B1 agreed on 89,300,992 bytes of block values and logits with host-staged experts. The first short expert path passed 160 additional dispatch cases on both chips, followed by a 22-shape full-graph test on B2. Ten same-process Qwen Image requests matched fresh runs at equal parallelism.

Each decoder suite now covers 1,635 cases on each chip type. The GLM engine ran both parallel modes with 11 text layers from a local compatible fixture. An initial DP2 repeat stalled after prefill. The retry and four further DP2 runs completed with exact outputs.

The clean 910B build passed all 78 workspace tests on aarch64. A separate two-host TCP exercise passed 320 active RAM negotiations on each B1. The live inference sessions did not participate.

B1 is reserved for the deployed DeepSeek service. All additional experiments use B2. On both chip types, all 204 weight conversion cases and the ASR, TTS and Turbo weight checks passed. The B2 paired ASR readiness time fell from 31.63 to 5.72 s, TTS stream load from 22.55 to 7.00 s and 2048 × 2048 Turbo readiness from 38.07 to 7.45 s. These are process starts with cached files.

All 82 tests in the clean aarch64 workspace passed with the DeepSeek KV address guard. This includes tests at 64 simultaneous sequences and across a C2 block boundary.

The B2 GLM prefix run matched all 91,163,560 bytes in TP8 and 182,327,120 bytes in DP2/TP4 across all four processes per mode. The two DeepSeek vector experiments covered 30 shapes, 2,176 paired timing groups and 19,584 measured forward calls. The vector option beat the original operators on 26 shapes. Each chip type also passed 151 weighted restoration checks.

The second B2 media run matched 4,480,183,554 bytes across 932 cases. Four fresh process groups in baseline–candidate–candidate–baseline order produced identical 14-clip transcripts and nine WAVs. The median warm single stream took 416 ms for a 4.97 s sample, down from 449 ms. Eight-stream generation fell from 610 to 491 ms.

All 2,240 B2 router comparisons matched the original operators across 8,240,039,696 bytes. The vector rank medians were 2.60× for DeepSeek, 2.43× for DSpark, 2.47× for direct GLM and 2.66× for packed GLM. Three DeepSeek builds passed six deterministic cases, six speculative comparisons and five golden token checks each. Their graph scratch peaks were 2.272, 1.921 and 1.385 MiB. A direct 2,102-token GLM call in DP2/TP4 on the 11-layer fixture used 827.605 MiB of eager scratch, down from 1,760.167 MiB, with identical outputs. These are allocation high-water marks. The arena reservations are unchanged.

Mistral passed all 347 private kernel comparisons on B2 including 65 additional expert-layout cases and 14 TP8 GEMV cases. The two medians were 1.445× and 1.480×. TP8 expert scratch tensors shrank from 2,740.5 to 1,344 MiB per rank. The four-block synthetic fixture matched all 10,016,280 output bytes on the default eager path. The graph boundary test matched 546 rows of FP32 logits with each of the two accumulation choices against its own eager reference. All 90 clean-tree aarch64 tests passed.

The second B2 Mistral build matched the reference for all 135 cache cases and all 10,016,280 bytes of the four-block fixture. Its two graph modes again matched all 546 rows each. The two 23-trial runs measured 3.18× and 3.28× median speedup for joint key and value retrieval. Reading 2,048 entries at 128K capacity fell from 168.6 to 8.1 μs in the repeat.

On B2, all 16 measured AllToAllV prefill shapes improved, with 16,677,120 exact logits. DSpark exchanges one packet per selection. DeepSeek and GLM keep BF16 head output through top-1, then widen on the host only for requested logits. The DeepSeek head checks cover 3,803 rows across TP8 and DP2/TP4, including overlapped decode.

Eight B2 DeepSeek HTTP processes completed 1,232 requests. TP8 shared single-client throughput rose 8.37% and DP2 shared concurrency 64 rose 10.30%. TP8 shared concurrency 32 fell 3.89%. All 48 deterministic chat checks matched. A separate GLM-5.4 text pilot passed all 26 helper, eight attention and six prompt checks. Both graph trials on each prompt generated the same tokens as eager execution.

On B2, device-side expert conversion for DeepSeek, DSpark and GLM matched 692,104,200,192 bytes of packed matrices and scales across all 119 routed layers. Every measured layer improved. Median CPU-to-device speedups were 9.99× on DeepSeek and 4.87× on the quantized GLM fixture.

On eight B2s, all 52 GLM-5.4 text replays including speculative decoding matched the 13 eager references. Across five 128-token outputs the median decode rates were 14.64 tokens/s eager, 19.94 with warm graphs and 29.97 with warm graphs and three drafts. Short replies can still favor plain replay.

Shorter expert sort merges matched all 3,296 selection, width and packet cases on B2. Above 255 rows the 19-trial paired ratios were 1.111× DeepSeek, 1.063× GLM and 1.125× Mistral on the mixed and fixed-width suites. Below that boundary the medians were within 1% of the prior vector router.

A corrected GLM text fixture matched 91,165,096 bytes in four TP8 processes at all 78 layers plus MTP. The candidate improved nine of nine replay shapes with a median ratio of 1.023×. Rank 0 weight loading averaged 28.29 s against 95.75 s for the baseline. The 64-layer DP2 stress case is tracked separately.

On B2, GLM expert scales now follow their stored dtype. Both inputs matched the CPU unpacker for every expert layer and MTP. Three drafts improved GLM-5.4 warm decode by 69% in a five-prompt BF16-scale test. The FP16 test exposed two mismatches at the same position. Keep strict greedy as the default for the standalone text pilot.

DeepSeek and GLM now stream compatible FP8 weights to the AIV for row quantization and NZ packing. TP8 and TP4 matched 94,560,104,448 bytes against the CPU paths on eight 910B2s. The median ratio for individual conversions was 1.70× to 2.67×.

The EP8 decoder counts real rows in each sequence-parallel slice and keeps fixed-size collectives. On 910B2 the two DeepSeek runs compared 9,246 complete logit rows. In the reverse-order run the padded cases had a median paired ratio of 1.041× on TP8 and 1.093× on DP2. Full DP2 cases cost about 1% more.

The GLM-5.4 pilot matched greedy generation in all 60 boundary runs with up to three drafts after splitting at 2,048 tokens. At width five the teacher-forced experiment found 419 divergent rows even outside the transition.

All 2,960 rank-level DeepSeek FP8 to BF16 uploads matched 49,090,134,016 bytes. The median of paired slowest-rank ratios was 1.16× at TP8 and 1.44× at TP4 across 185 matrix groups each.

The DP2 GLM 64-layer fixture agreed with a synchronized control on 425/425 calls after the shared reduction moved before the routed gather. The old order diverged on 130 calls with 17 changed IDs. A synthetic burst of collectives still showed differences in both orders.

Fifteen MiniMax H3 invocations matched all 75 media files. Both new 19,280,870,408-byte quantization caches and six text embeddings matched their reference. Complete process time fell from 307.84 to 37.31 s in the single fresh pair, from 148.03 to 24.86 s with the quantized cache and from 27.09 to 18.27 s with both caches at 768 × 448.

The shortened GLM-5.4 verification step matched all 186 three-draft graph generations on the two 31-prompt text runs. With FP16 input scales the warm request rate rose from 13.83 to 19.91 tokens/s. With BF16 input scales it rose from 13.73 to 19.58 tokens/s. Each run had five slower replies of three tokens. Compare only against the same scale file.

The BF16 vocabulary loader matched 77,946,224,640 bytes on 320 paired transfers. Median rank speedups ranged from 2.21× to 2.88×. All 960 additional GLM embedding stripe trials matched.

The DeepSeek partial rotation matched 252 eager and graph inputs on B2. On the supported shapes all 154 ordinary inputs were faster, by a median 1.83×. Inputs below 32 tokens stay on ACLNN.

The C1/C2 fused decode write agreed on all 100 cache checks. Median graph speedups were 5.17× on full destinations and 6.31× with alternate rows suppressed. The paired rotation and write paths matched the 1,289-row TP8 and 2,514-row DP2 reference streams.

The GLM-5.4 text experiment retained all first-pass entries and reduced each second-pass cache from 68 pages to nine. On B2, all 49 generation pairs matched through 8,209 input tokens and all 26,443,776 compared attention output bytes matched. The 28 extra caches use 232.3125 MiB less per device in this configuration. This is an isolated, single-request experiment.

Two continuous device-zero captures cover 119,717 compute calls after 38,876 overlapping mixed-task pairs were combined. Native W8A8 accounts for 37.2% of summed compute duration in the first GLM TP8 window. Timing comparisons use separate unprofiled runs.

On 910B2 the mixed W4A16 expert kernel matched all 925,618,503,680 bytes from 1,448,496 routed projections, including both streams of DeepSeek throughput graphs and the GLM‑5.4 loop pilot. Distributed isolated routes improved on 93 of 96 main-model cases and 46 of 48 DSpark cases. Single-expert down projections and extreme skew can regress.

On 910B2, the GLM head products run directly in token-major output order on Cube for up to 64 rows. All 256 standalone cases matched native BF16 results. The 78-layer TP8 and 64-layer DP2/TP4 replays of the GLM‑5.4-derived fixture improved on all 18 shapes by median factors of 1.037× and 1.017×. A diagnostic run of the complete GLM‑5.4 text loop also passed. The W8A8 and joint input projection candidates stay in the experiment package because replay timings did not improve.

On 910B2 the GLM direct expert path now restores routed rows and adds the shared projection in one vector kernel for up to 256 tokens. All 250 isolated cases and 285,864 comparisons in captured and eager execution matched the two native operations. The 78-layer TP8 replay gained a median 1.14% across nine decode shapes.

The 910B2 GLM direct one-token path now combines top-eight selection and expansion for 32 or 16 local experts. All 384 operator cases and 133,664 individual EP8 calls matched. The two applicable TP8 replay shapes improved by 1.59% and 1.07%. Four greedy continuations improved by 0.67% to 1.72%.

All 6,240 real expert tensors passed the panel layout comparison across the eight 910B2 ranks. The median per-layer gain over CPU conversion was 11.14× for DeepSeek with DSpark and 4.86× or 4.77× for GLM with FP16 or BF16 source scales. The check covers 1,070,799,519,744 bytes across three runs.

The 910B2 panel kernels now synchronize accumulator reuse and vary the strip length by input width. The five all-rank comparisons covered 1,448,496 projections and 925,618,503,680 matching bytes. Replaying 640 measured DeepSeek prefill distributions with test operands reduced the sum of the two projection times by 33.7% against ACLNN and by 6.3% against the first panels. GLM DP2/TP4 decoding improved with the new schedule on all nine 64-layer cases. Its three prefill cases slowed by a median of 1.2% against the first panels.

DeepSeek TP8 now retains up to three residual rows per worker. A four-process test generated identical 455-token outputs. The 445 steady-state steps rose from 42.50 to 49.14 tokens/s with no draft generation. A separate pair matched 22,624,000 vocabulary scores and all 525 DSpark candidates. The 48-size collective test matched 10,758,389,760 bytes per candidate on 910B2.

At 2,048 and 2,176 padded sparse slots, the GLM index width matters even when every discarded entry is −1. Shortening the index list changed BF16 results on 49 of 297 tested shapes. The second-pass circular KV allocation keeps the original index width.

With the B2 FP16 expert schedule, all 14 prefill inputs improved in both halves of the 16 timed trials. Relative to the previous short-input schedule, median prefill ratios were 1.0555× for 78 layers on TP8 and 1.0347× for 64 layers on DP2/TP4. Both use compatible GLM‑5.4 weights without the loop. A separate instrumented build repeated 1,448,496 live projections including the GLM‑5.4 text loop. All 925,618,503,680 bytes matched ACLNN.

Offline checks reconstruct the speech, video, image and Mistral results from the stored process and kernel measurements. The image comparison verifies four matching latents, the aligned PNG and the three changed rectangular outputs. The separate 45 VAE tests include 18 padded or CPU references.

Selecting only the short GLM W8A8 attention projections kept all eight 91,165,096-byte outputs identical on B2. Across nine TP8 replay shapes the three medians were 0.9852×, 0.9871× and 0.9973×. Native W8A8 remains enabled.

The GLM query experiment matched 187,038,720 operator output bytes. Combining the query projection and rotary suffix was faster in one of 144 microbenchmarks and four of 18 decode comparisons. The separate kernels remain enabled.

Testing on B2 with text-only DeepSeek showed a 1.403× replay gain over native grouped matmul when all W4-related paths were enabled. Two optional AIV paths for mHC and dispatch did not show stable incremental gains over W4 with replicated rows. They are opt-in. An independent vision test is measuring the image encoder.

The fixed 6,144-channel GLM add and normalization path is enabled for the two supported B2 mixed quantization layouts. Its isolated median improved by 4.16%. The 9-shape engine medians changed by less than 0.15%.

DeepSeek, GLM and Mistral now use common startup cleanup for device resources and local worker threads. All 18 process checks completed on B2. Use shared AIV commit `7e60dd9` or later to release the shared image on symbol resolution failures.

Qwen Image and MiniMax H3 now publish complete AIV handles independently per device. The shared C cache at `0be6943` also isolates current-device lookups. The median eight-device registration time fell from 6.372 to 3.502 ms across 16 B2 processes.

Both private and shared Euler paths use bounded tail transfers. Use shared library revision `1f84ae1` or later. All 244 release-path length checks preserved the suffix and matched the CPU result for three inputs per length.

With the two extra DeepSeek opt-ins disabled, default mixed W4 and short replicated TP8 rows achieved 51.17 versus 37.31 generated tokens/s in replay. The complete generation loop, with no vision input, reached 36.96 versus 28.82 tokens/s. The comparison excludes HTTP and weight loading.

The GLM 32-expert TP8 bitmap passed 86 mixed projections and both sets of 288 dispatcher checks. With specialized normalization it improved 287 of 288 within-process one-token pairs. Four fresh processes matched 91,165,096 TP8 output bytes and 182,327,120 DP2 bytes per process. The two eligible TP8 shapes improved by 1.66% and 1.85%. The 16-expert control still uses counts. All 1,008 full-output prefill comparisons passed. The dynamic tile schedules did not consistently improve prefill.

The DeepSeek 910B2 image encoder uses fused QKV packing and rotation, FP32 softmax with the original reduction order, a head merge, gated activation and downsampling. In 36 paired image sizes the median ratio was 2.125×, all 158 timed comparisons were faster, and the median temporary arena reduction was 71.37%. The 1920 × 1080 case used 292.09 MiB at peak. The service still reserves the same amount. Check the HTTP measurements separately.

Two mirrored rounds of greedy TP8 text generation reached 36.96 versus 28.61 tokens/s including prefill and on-demand capture. Replay accounted for 92.0% of the time saved. With up to five draft tokens at the HTTP layer, vision accounted for 82.5% of the first-content saving on 12 new images and 43.8% of the full saving through 65 tokens. For new 1920 × 1080 images those fractions were 93.1% and 70.4%. Both controls use the same text-only or vision-enabled binary within a comparison.

For H3 AudioVAE, converting the 135 normalized FP32 tensors took 39.67 ms with up to eight workers, down from 436.91 ms. In the isolated runtime, load and synthesis improved in 20 of 20 pairs. Audio finished sooner in all 12 whole-video pairs. Wall time for the entire application improved in six of the twelve pairs.

## 4. Architecture target

```text
   shared Ascend C source --> dav-c220-vec ELF
                                    |
                 +------------------+------------------+
                 |                                     |
       Rust crate embeds ELF                   generated C header
       DeepSeek / GLM / Mistral                ASR / TTS / Image / H3
                 |                                     |
                 +------- same inputs on B1/B2 --------+
                    compare outputs, time matched runs
```

## 5. Milestones

1. Sequential baseline
   - [x] Identify deployed hardware, validate matching baseline ELF and run both DeepSeek probes.
   - [x] Establish a reproducible kernel comparison with representative and edge shapes.
2. Parallel measurements in separate scratch directories
   - [x] DeepSeek and GLM. Check clipped, unclipped and unquantized SwiGLU.
   - [x] ASR and TTS. Check FP16 residual normalization and SwiGLU for small batches.
   - [x] Qwen Image and H3. Check wide activations and adaptive normalization for diffusion.
   - [x] Mistral. Check packed weight conversion, recurrent convolution and state output.
3. Sequential integration
   - [x] Remove the separate Mistral history copy after bitwise token-by-token and prefill parity.
   - [x] Compare all five Mistral fixture suites on a baseline and candidate with private weights.
   - [x] Verify the shared candidate against baseline on both chip types, including the full 28-kernel suite.
   - [x] Match the generated C header and Rust prebuilt ELF with independent B1 and B2 builds.
   - [x] Compare the private DeepSeek and GLM kernels, including grouped rotary embedding, Engram, residuals and argmax tails. Run the model operator binaries and DeepSeek golden checks.
   - [x] Verify DeepSeek C2 state writes, interleaved key rotation and GLM dense index generation.
   - [x] Check the private image and H3 kernels, non-aligned VAE sizes and media outputs.
   - [x] Verify private speech kernels, including caches, batch projections, streaming and vocoder output.
   - [x] Check Mistral private kernels, native operator tests and distributed inference with synthetic weights.
   - [x] Verify H3 sharded weight uploads with both newly computed and mapped weights.
   - [x] Compare H3 attention and decoder changes on real video and multiple-input cases.
   - [x] Verify the DeepSeek and GLM router, EP8 pack and unpack paths with ties and partial tiles.
   - [x] Check text-only Mistral with the real checkpoint, including resident expert timings.
   - [x] Measure small DeepSeek expert batches and verify placement against the original operator.
   - [x] Check changing Qwen Image inputs in a single process.
   - [x] Check compact grouped activations against the DeepSeek and GLM production operators.
   - [x] Check direct and packet-based GLM expansion and the full GLM engine using a local prefix fixture.
   - [x] Recheck DeepSeek short-batch regressions and tune selection by shape.
   - [x] Check the active RAM block plan on nodes with unequal free memory.
   - [x] Benchmark weighted expert output restoration and padded dispatch on both chip types.
   - [x] Verify image weight conversion on both checkpoints and on nonzero device groups.
   - [x] Verify speech weight conversion with real checkpoint bytes on both chips.
   - [x] Check the DeepSeek replay allocator, KV bounds and compressed carry boundaries in Rust.
   - [x] Evaluate B2 vector rank and expert grouping with full graph replays.
   - [x] Compare speech GEMV and code predictor changes on B2.
   - [x] Check buffer lifetimes for the GLM and DeepSeek expert paths and the DSpark top-3 packet.
   - [x] Test a full-depth GLM text and MTP fixture if device memory permits.
   - [x] Compare the Mistral MXFP4 expert layouts on B2 with an independent CPU reference and the existing kernels.
   - [x] Verify dense graph replay, sparse handoff and rollback in the Mistral fixture.
   - [x] Check Mistral single-token projection views, sparse cache gather and causal scaling on B2, then repeat eager and captured replay checks.
   - [x] Check large prefill exchange and DSpark with correctly sized per-sequence KV tables.
   - [x] Compare fresh DeepSeek HTTP servers in both single-node modes on B2.
   - [x] Profile H3 output preparation, decode and file writing on B2.
   - [x] Verify device conversion of all routed DeepSeek matrices and the GLM INT4 fixture against host conversion.
   - [x] Check paired GLM throughput under deterministic ACL settings and account for repeat variation.
   - [x] Test GLM-5.4 loop components in an isolated text-only pilot.
   - [x] Check GLM-5.4 speculative decoding and text across the 128 and 2,048-token boundaries in the isolated pilot.
   - [x] Measure expert selection for all 512 widths and check ordered ties after shortening sort merges.
   - [x] Compare the W8A8 projection loader with CPU conversion on both tensor-parallel shapes.
   - [ ] Check CPU affinity against PCIe locality on both B2 hosts and measure it on the experimental host.
   - [x] Reproduce the GLM-5.4 text pilot outside the benchmark harness and recheck draft length against repeated warm runs.
   - [x] Validate GLM FP16 and BF16 expert scales in both loaders and compare the direct FP16 text pilot with its own eager reference.
   - [x] Localize GLM-5.4 speculative differences at the sparse boundary.
   - [x] Verify greedy GLM throughput and the reordered shared reduction on uneven replica batches.
   - [x] Check direct BF16 layout uploads and DeepSeek partial rotation on 910B2.
   - [ ] Verify engine loading and greedy outputs after combining W8A8, BF16 and embedding changes.
   - [ ] Check the two-batch graph path with counted packets and an idle replica.
   - [ ] Repeat the HTTP comparison with per-request stream digests.
   - [x] Repeat the shortened GLM-5.4 verification step on a broader prompt set with both scale types.
   - [ ] Repeat the isolated collective checks with the built-in AIV choice removed and compare the 64-layer DP2 runs.
   - [ ] Check the combined 910B2 media ELFs and the new H3 text, weight, mask and output kernels.
   - [x] Test the fused C1/C2 cache write across BF16 exponents and against model replay.
   - [ ] Compare mixed Cube and AIV routed experts with native grouped matmul on real routes and measure both models.
   - [x] Test a bounded second-pass KV window on GLM-5.4 against the full text runner.
   - [x] Identify decode costs by kernel and shape on 910B2 and check for overlapping tasks.
   - [x] Measure native and mixed W8A8 decode projections on both engines with unchanged weights.
   - [x] Check a parallel H3 audio weight transform against the serial normalization and native audio output.
   - [x] Check a larger prefill tile on recorded per-rank routes, then repeat the full output comparison.
   - [x] Compare joint GLM input projections and per-head matrix products in isolation and in replay.
   - [x] Measure the GLM direct restore and shared expert addition with native FP16 rounding.
   - [x] Check fused selection and expansion for a single GLM token, including empty ranks and route ties.
   - [x] Check whether 910B2 TP8 can avoid exchanging seven padding rows on single-token DeepSeek graphs without changing BF16 reductions.
   - [x] Compare prefill schedules for GLM on the 78-layer and 64-layer fixtures with one set of weights per process.
   - [x] Measure attention and FFN residual reductions plus direct single-token dispatch in the DeepSeek graphs.
   - [x] Measure 6,144-channel GLM residual normalization inside the quantized graph.
   - [x] Exercise initialization failure before the first collective, during KV allocation and while binding the AIV image on B2.
   - [x] Measure the short expert list and dynamic tile candidates against the current schedules.
   - [x] Check the Euler suffix writes in shared and private media images, including unaligned lengths.
   - [x] Verify DeepSeek vision encoder output vectors and time representative image sizes independently of text.
   - [x] Repeat DeepSeek replay and the application-specific operator checks on the final combination.
   - [x] Repeat the available workspace tests on the final combined build.
   - [ ] Record measurements, unmeasured workloads, constraints and reproduction steps.

## 6. Acceptance criteria

Compare outputs byte for byte for changes to scheduling and data movement, including per-row scales, residuals and recurrent state. Independently check any correction to a previously unwritten output. Require a lower median on representative shapes for each family over repeated paired timings, and 28 of 28 existing reference checks on each device family. Track changes to long inputs and single rows separately. Report whole-model timing only when run with real weights on matching inputs. Any changed media sample needs objective comparison plus user listening or viewing on at least three samples before a subjective quality claim.

## 7. Risk register

- Other workloads occupy device memory. Limit tests to available headroom and use private files.
- Partial rows and non-aligned scale writes need checks with sentinel bytes and repeated runs.
- Compiler and model versions differ between hosts. Pair measurements on the same device.
- A large replay with aliased or out-of-range table entries can corrupt later measurements. Use unique block IDs, validate the physical limits and discard the entire affected run.

## 8. Decision log

- 2026-12-27. Use both B1 and B2 at the user's request. Reuse existing runners, models and dependencies. Compile changed kernels in isolation. Keep deployed binaries unchanged.
- 2026-12-27. The three convolution history rows are disjoint across channel tiles. Update them in place after the last input tile. Native Mistral test 3c passed on B2 and independent alias cases passed on both devices.
- 2026-12-27. Reject a vector-only normalization experiment for widths such as 5376 after scale differences appeared. Retain the original expression on these widths.
- 2026-12-27. Check narrow BF16 clipping against a host-clipped input and a known constant result. The stock 128-wide kernel can return 160 for a clipped value of 100. Check 16-byte INT8 tails independently because the stock kernel skipped them.
- 2026-12-27. Keep model data in private test directories on the authorized machines. Complete the B2 H3 test fixture using the two missing adapter components from the B1 installation.
- 2026-12-27. Create a unique Mistral fixture under TMPDIR per run. A fixed path with recursive removal could erase another run's data. Synthetic weights exercise distributed inference and do not establish production throughput.
- 2026-12-27. Preserve FP32 operation order in private query preparation. A shorter reciprocal sequence changed INT8 ties. Test all finite BF16 magnitudes and use the original scalar sequence for extreme and zero heads.
- 2026-12-27. Extend the Qwen Image checks to widths with partial vector blocks. At 896 × 640 the deployed decoder skipped outputs. Compare new pixels with independent operations and repeated seed runs, and compare latent bytes with the baseline.
- 2026-12-27. Use the synchronized identity-modulation path as a reference for narrow `NO_ADALN` cases. The original can read before normalization weight multiplication finishes. Separate all independent oracle cases from timed comparisons.
- 2026-12-27. Keep both C and Rust block-count choices with the shared ELF in `80bbfe0`. The isolated test script compares the prebuilt Rust ELF with the generated C header in both versions and checks the original 28 operators.
- 2026-12-27. Run stock and optimized DeepSeek releases with the same 1214 weights and a short-context allocation alongside existing services. Check exact tokens and log probabilities in addition to the CLI's own golden checks.
- 2026-12-27. Verify 529,789,062 output bytes per chip across 307 private DeepSeek and GLM cases. Use host results for 22 argmax cases with missing stock writes. Keep individual timing regressions visible. The B2 DeepSeek six-case run averaged 100.8 tokens/s against 104.8 in the reverse-order baseline, with the same token and log-probability digest. Investigate with fixed-work graph replays.
- 2026-12-27. Keep only the supported exact FP64 accumulation order for the H3 CPU projections. Compare all generated files after removing redundant final state replication.
- 2026-12-27. Require a synchronized reference for the original TTS multi-tile flash decoder. Compare large batches with smaller calls that keep processed rows in local memory.
- 2026-12-27. A full Mistral indexer tile can be read or written before the previous vector operations finish. Use a reference with two additional barriers and an independent NumPy mask and reduction check. Preserve the four-part query reduction and ordered value accumulation in dense and sparse attention. Verify 574,479,816 bytes per chip, including recurrent snapshots.
- 2026-12-27. Verify Mistral alongside the visual and speech tests on separate devices. The release fixture uses the committed history update and shared library. A synthetic fixture cannot establish the throughput of the full weight set.
- 2026-12-27. Alternate the original and optimized releases within one DeepSeek replay harness using the same loaded weights. All 260 timed groups across 13 shapes passed. Paired timing ratios ranged from 0.982 to 1.032 across shapes.
- 2026-12-27. Give each core contiguous pairs of rows in the Ulysses packer. Include rows immediately around 4096 as well as 6144 and 8192 after observing a device-dependent slowdown with a strided assignment.
- 2026-12-27. Separate H3 decoder measurements from diffusion. Validate audio edges with a host oracle or padded channels because the original kernels can leave stale bytes or overwrite adjacent rows. Retest the complete media after changes.
- 2026-12-27. Keep the code predictor's two input rows together through each product reduction. Verify all 268 speech cases and 586,780,012 bytes on both chip types, including a split-call baseline where the old large-batch normalization would discard the residual. The median batched projection alone was 0.993× on both chips. Batch-eight generation improved by 19.4% on B1 and 16.7% on B2. Report streaming separately.
- 2026-12-27. Compare speech to the original on each host. The common audio inputs matched by SHA-256. The locally installed ASR decoder and some TTS GGUF files differ across hosts, so cross-host output equality is not an acceptance test.
- 2026-12-27. Reject the grouped sum for decoder normalization. It passed synthetic inputs but changed eight scale bytes during a real 768 × 448 H3 video. The original per-row reduction preserved every checked intermediate and the complete encoded output.
- 2026-12-27. Process groups of keys, preserve the BF16 rounding point before rotary embedding, and keep the reduction order per row. Negative slots skip the store. The model dedicates slot zero to padding. Check every live cache row.
- 2026-12-27. Batch GLM dense indices in the unified buffer. Filling every row independently slowed large batches. Compare aligned widths with the original and NumPy. Check six unaligned widths against NumPy with an output guard.
- 2026-12-27. Preserve FP32 carry writes and both indexing modes in C2. All 523 decoder cases passed the full rebuild on B1. Repeat the integrated DeepSeek replay on the final combination.
- 2026-12-27. Use the same RoPE and INT8 packing implementation for both diffusion models with the corresponding weight type and rotation convention. Keep the rounded half scale on the wire. Rebuild the headers in scratch and compare them to the committed bytes.
- 2026-12-27. Reuse the Qwen Image rotary tables and attention mask only for a matching layout. Changing any dimension invalidates the cached values. For unaligned VAE rows compare against an independent reference or a padded original, then require image repeats to match.
- 2026-12-27. Retain ordered double accumulation for H3 CPU projections. Quantized cache bytes matched the original for all 50 layers, including a fresh weight fold. Map cached weights read-only, replace the file atomically and release mappings after all ranks join.
- 2026-12-27. Verify all three H3 sizes including a three-step run. Original and candidate MP4, WAV, storyboard, first frame and middle frame matched for each. Keep the cache and upload timings separate because mapping defers page reads.
- 2026-12-27. Divide the 50-layer weights into eight contiguous host shards and rebuild the complete device tensor with HCCL before NZ conversion. Each INT8 matrix crosses the host bus once. Keep a direct-copy path for a non-divisible matrix. Three cached inputs, a repeat and a complete cold run matched the original. The cold check compared the text embeddings and the entire weight cache as well as the media.

- 2026-12-27. Keep stable score ties in H3 routing and preserve the scalar weighted sum for the second attention branch. The first vector-only merge differed by eleven bytes. Recheck 75 attention cases per chip and 615 total media cases on B1. With the final rank-local readback and CPU row tiles, all media matched in the cold run and four cached runs. At 1344 × 768 with two steps, diffusion took 4.37 s against 14.02 s and decode took 9.02 s against 14.38 s.
- 2026-12-27. An existing DeepSeek service limits free B1 device memory. For whole-model Mistral correctness, use only a scratch runner that stages original MXFP4 bytes in the same expert slots. Verify the scratch runner against four blocks of the regular release and exclude this transfer path from throughput conclusions.

- 2026-12-27. Batch the nonlinear routing step across up to eight rows and retain individual selections, scalar normalization order and each model’s rounding. Check partial expert widths against independently padded references. On rows of at least 256 tokens, paired routing and packing medians were 1.85× on B1 and 1.93× on B2.
- 2026-12-27. Keep full logits when the caller requests them. For greedy Mistral, copy only the winning value and local index per tile. One 32768-column slice including host transfer took 34.7 µs vs 130.8 µs on B1 and 40.9 µs vs 147.2 µs on B2. All 52 blocks of the staged text-only test matched the original, including speculative checks.
- 2026-12-27. A scratch Mistral graph with only the eager experts mapped faulted on an unmapped page. Graph attention can select different experts. Repeat with all pages mapped, graph-specific warmup and per-layer expert trace verification on every rank. Keep this workload-specific experiment separate from resident 14-block timings. No changes to deployed services.

- 2026-12-27. Keep full HCCL counts and skip the extra sequence rows only in the W4A16 branch with one row per rank and matching TP/EP groups. Check compact expansion with an independent stable sort and ACLNN inverse positions. Median single-token graph latency at context 64 fell from 30.20 to 26.05 ms. Six and eight sequences were slower and need a follow-up comparison. The 528 timing groups include 8 replays each. Compare greedy choices and top-three log-probability bits separately before timing.
- 2026-12-27. Use the same SP size for the Qwen Image cache check. A four-rank comparison gave different bytes from an eight-rank run. Ten requests at SP8, including a width and height swap and same-length prompt changes, matched five fresh SP8 inputs exactly in both latents and PNGs.

- 2026-12-27. Use the INT64 expert counts of both W4A16 grouped matmuls to skip uninitialized capacity. Keep GLM's shared activation below 144 rows based on the 32 boundary measurements. Verify all 59 activation cases per chip against the operator actually used by the model.
- 2026-12-27. Compare the GLM direct and packed paths against ACLNN and an independent stable sort. The 480 dispatch cases including DeepSeek improved on both chips. The GLM fixture used an INT4 conversion of a local GLM-5.4-FP8 prefix with eight routed layers. No GLM-5.3 checkpoint or model-quality result is implied. A scratch DP2 graph stalled on all ranks after context 512, before the final two measurements. Retain this as an unresolved reliability observation and exclude the incomplete run from timing.
- 2026-12-27. Compare the real DeepSeek 40-layer graph over 880 groups. The one-token median at context 64 was 30.16 ms originally and 26.51 ms with dispatch and compact activation. Paired results at six and eight independent sequences were 0.992× and 0.968×. Test output restoration before fixing the final shape limits.

- 2026-12-27. Negotiate the minimum active RAM capacity before allocating virtual block IDs. Local recommendations differed by 6,912 C1 blocks between B1 hosts. Preserve HBM-only callers. An unknown worker contributes zero RAM capacity to an updated master. With an older master, the original local-capacity behavior remains, so uniform limits require updating the master and workers together.
- 2026-12-27. Check both directions of unequal capacities, zero from either node and a capped HBM plan across 64 rounds on B1. The transport used real TCP sockets with fixture reports. This does not measure cross-node inference.

- 2026-12-27. Reserve both B1 machines for the existing DeepSeek release per the user's instruction. Finish all remaining experiments on B2 and keep the B1 data from earlier rounds distinct.
- 2026-12-27. Use read-only GGUF views, including a pinned file descriptor for the metadata pass. Quantize supported rows on the assigned NPU with the original nearest-integer rule. Retain CPU conversion for unsupported layouts. Match the bytes entering NZ conversion for 149 TTS and 212 ASR matrices on each chip, including scales and orientation. Match 14 transcripts and nine WAVs per run. The B1 warm stream median rose from 500.1 to 511.3 ms. Report streaming and batch results separately.
- 2026-12-27. Bind image loader streams and conversion workspaces to the current device. Use a cancellable rank barrier to allow an early load failure to release peers. Compare the standard image model on both four-rank device sets and Turbo on SP4 and SP8. Require identical PNG and latent bytes for matching layouts. Exclude an interrupted B1 standard run from the timing pairs.

- 2026-12-27. An isolated B2 replay with the old synthetic block stride addressed C2 outside its 128-block pool at 40 sequences and faulted at 48. Discard that run. Give each replay row distinct nonzero blocks in each pool and require enough space before dispatch. Use 224 SWA blocks for the B2 runs. The 16 × 1200 case needs at least 161 including the reserved block.
- 2026-12-27. Reject short tables, negative and oversized IDs, invalid carry slots and inconsistent KV positions before broadcasting to workers. Treat zero as a valid retired or padding block. Preserve the C1 fallback for older callers and account for the negotiated RAM pool.

- 2026-12-27. Use 1,024-token prefill chunks in both GLM runners. An older direct harness changed chunk boundaries and exceeded the DP2 temporary arena. Exclude it from the comparison.
- 2026-12-27. Retain ACLNN expert restoration. Against the short expert path the two custom variants lost on 8 of 13 and 5 of 7 relevant shapes. Retain only 64-token contexts from these older trials.
- 2026-12-27. Run the 30-shape B2 sweep after replacing the unsafe synthetic block layout. Check greedy choices and top-three log probabilities before timing each configuration. Record vector, sparse and padding variants separately.

- 2026-12-27. Keep generic speech projections for unsupported shapes. Specialize the fixed code predictor dimensions and the 17-slot decode cache. Refill scales between long SwiGLU tiles and compare those widths with safe slices of the previous implementation.

- 2026-12-27. Encode the expert and slot as one exactly representable FP32 integer. Use nine masks for eight counts even when the packet has only three IDs. Cap DeepSeek and DSpark at 384 rows and GLM at 256 after shape sweeps. Keep the existing ACLNN route above the thresholds.
- 2026-12-27. Reuse the expert buffer only after its readers complete. Reserve both activation and GMM regions together across overlapped streams. Validate draft slot and graph row limits before sending commands to any worker.
- 2026-12-27. Stress GLM prefill above the normal chunk size separately, extending the profiling limit only for the older builds. Treat the large DeepSeek fallback separately because the graph changes left its 402 MiB peak unchanged.

- 2026-12-27. Share one MXFP4 weight bank across both projections and layouts. Use a stable counting sort for grouped dispatch. Reuse the gathered inputs for the output of the second grouped projection only after the first consumes them.
- 2026-12-27. Keep the Cube default. The previous GEMV test set an unused limit. Exercise the opt-in kernels explicitly for the TP8 shape and report their distinct rounding behavior. On the operator fixture, the Cube pair still won at one token.
- 2026-12-27. The opt-in dense graph changed the fourth token on the top-4 fixture in both earlier and updated builds. Guard both the short-context vector range and the transition to sparse selection. Stage replay inputs through pinned storage, initialize unused dense rows, and check captured allocation lifetimes.

- 2026-12-27. Use a single sparse attention kernel to gather keys and values from the same TopK indices. Direct 64-bit reads avoid a cast and a second launch. The private row kernel won all 48 measured cases at widths 256 and 1,536. Keep the shared fallback for shorter runs and other widths. Only split the last token’s scale pass when the full row is visible.

- 2026-12-27. Reuse the AllToAllV receive allocation, overlap shared experts and rebuild expert identifiers from gathered I32 counts on AIV. Retain the dispatch threshold. On the baseline, switching reduction order changed 18 of 54 greedy tokens in the adversarial route test. Each optimized route matched its own baseline.
- 2026-12-27. Pack each DSpark score and token ID into two words and gather once. The median matched-shape gain on the 24 draft cases per mode was 1.055× in TP8 and 1.041× in throughput mode.
- 2026-12-27. Keep rank-major BF16 logits when full scores are requested. Check widening across every BF16 pattern and compare the captured and eager results to stock. Paired replay medians were 1.056× in TP8 and 1.008× in DP2/TP4. Individual regressions remain in the CSVs.
- 2026-12-27. A fixture generator wrote FP16 scales for a loader that expects BF16. The earlier GLM prefix runs serve only as historical dispatch diagnostics. Repeat with BF16 scales. The corrected TP8 run matched across processes. Without ACL determinism, DP2 also varied between baseline runs, including one token at 64 layers. Keep those measurements out of aggregate results.

- 2026-12-27. Keep first-token latency and both orderings beside each aggregate HTTP rate. Exclude DP2 shared concurrency eight from paired conclusions because prefix hits differ.
- 2026-12-27. Use an experimental, quantized text copy to evaluate GLM-5.4. Its FP8 weights exceed the total HBM on one eight-card host. The original checkpoint and the deployed services stay unchanged.

- 2026-12-27. Use 64 MiB staging batches and double-buffered vector tiles after checking 20 cached input configurations and 168 kernel configurations. Use the original host loader for alternate shapes. Compare all four output tensors on every rank before accepting conversion times.

- 2026-12-27. Compare complete greedy token IDs and EOS behavior before timing. Keep the draft hit count separate from target bonuses, stopping tokens and emissions past the cap. Leave the text pilot isolated from the GLM-5.3 service because the cache layout, learned gate weights and loop count differ.

- 2026-12-27. Use the leading eight or twelve lanes in the final merge and preserve source run order. Block-stride the input rows at irregular expert counts. Use a reference that already reads full input tails, and exclude the single-trial 512-width sweep and all unpack operations from speed claims.

- 2026-12-27. The early GLM operator fixtures stored FP16 scales that the old fallback interpreted as BF16. Supersede those timings with properly typed BF16 input, including a four-process full-depth check. Keep the 78-layer operator fixture distinct from the 106-pass GLM-5.4 text pilot.
- 2026-12-27. The GLM TP4/DP2 stress case varied on two fresh baseline processes with deterministic ACL enabled. Isolate the first differing activation and compare collective schedules before considering this mode reproducible.

- 2026-12-27. The 40 scale tile checks passed. The FP16 and BF16 checks each matched 378,695,319,552 bytes across 76 layers. Median CPU to AIV ratios were 4.64× and 4.54×.
- 2026-12-27. Ran the GLM-5.4 command line on three chat questions. The BF16-scale sweep ran five greedy references and 100 graph generations. Three drafts matched 20/20 on BF16 scales and 24/26 on FP16 scales.

- 2026-12-27. The 748-case FP8 sweep selected a 16-bit intermediate and padded 1,024-byte transpose. The two model ELFs passed 340 independent checks. The four real-tensor comparisons matched all 1,292 projections and their scales. Some small index projections had higher device overhead.

- 2026-12-27. The W4A16 short expansion ignores out-of-range IDs for padding. The original packet path remains on known full slices. All 238 packet tests and 1,195,322,880 model scores matched. The test with both capture orders includes eleven empty-replica cases. All 65 combined DeepSeek library tests passed on aarch64.

- 2026-12-27. Keep one attention mode per GLM-5.4 verification group in the pilot. The comparison covered 306,662,400 logits and 200 generation runs, including direct controls. Continue to default to greedy and cap the optional draft length at three.

- 2026-12-27. Use 256 input columns per BF16 tile and preserve grouped and stacked output layouts. Keep host conversion outside the validated scale and slice constraints. All 61 tile probes matched.

- 2026-12-27. Reorder the GLM shared expert reduction on the throughput path. Across equal and unequal shapes the median paired ratio to the original order was 1.002×. Explicit synchronization cost 26% and 52% more time than the reordered variant. Keep the stress test limitations separate from the model results.

- 2026-12-28. Use device-side H3 text and weight conversion, overlap independent reads and writes and co-schedule audio and video decoding. Larger cached jobs took 37.50 and 24.87 seconds in the two builds. The audio leg alone was slower. Complete decode and output improved in every tested group.

- 2026-12-28. Keep the GLM-5.4 text pilot at direct generation by default. All draft-three results matched their own scale reference, but the two scale types agreed with each other on only 12 of 31 eager generations.

- 2026-12-28. Added a 16-row BF16 transpose directly into NZ and overlapped parallel pinned uploads in the shared loader. Checked the layout against NumPy on 42 shapes. Measured both the individual ranks and the slowest worker in each group.

- 2026-12-28. Compared interleaved rotation with ACLNN on contiguous BF16 heads. Kept the separate FP32 products, the original unrotated channels and the fallback for small or untested shapes.

- 2026-12-28. Preserved the FP32 vector division used by DynamicQuant across all 32,640 finite nonnegative BF16 maxima. Skip the reserved slot zero on direct decode writes. Compare all live and unused nonsink addresses plus a sentinel in the skipped slot.

- 2026-12-28. Reuse the 128-position visibility window in GLM-5.4's second pass. Nine pages cover one 1,024-token write plus the previous 127 positions. Keep the full reference and reject multi-request use because the test does not implement shared page lifetimes.
- 2026-12-28. Record AIV and Cube timings on B2 before changing dense W8A8 projection arithmetic. Test the original per-token and per-channel scales and retain the native operator for unverified shapes.

- 2026-12-28. Start profiling before AclGraph capture and select bounded replay windows. Post-capture traces lost operator names and counting both mixed records overstated duration. Preserve raw task totals for audit.

- 2026-12-28. Keep packed expert weights in 128-channel panels only when the mixed 910B2 consumer is available. Each stream borrows 9 MiB from its own workspace. The native path remains selectable before loading with OMINIX_W4_DISABLE=1. Check both whole-model timings separately.

- 2026-12-28. Keep native W8A8 projections after comparing TP8 and DP2 replays with unchanged weights. Both projection families passed 3,402,096 on-stream comparisons totaling 151,245,070,336 bytes across the two engines. Only GLM head products gained consistently in captured replays. Limit their selector to the measured BF16 layouts.
- 2026-12-28. Use separate query and KV projections. The combined path took less time alone but improved only two of nine GLM replays. The head ablation held the experimental W8 path fixed in both arms.

- 2026-12-28. Preserve the intermediate FP16 round and wait for the auxiliary stream before reading the shared result. All nine TP8 decode shapes improved. First prefill calls were mixed, with a median ratio of 0.989×. Use OMINIX_RESTORE_DISABLE to run the two original calls.

- 2026-12-28. Use a selected-ID mask and a population count for the compact one-token destination. The two-block schedule reduced the number of launches and left the unused suffix intact. A 16-expert slice was verified in isolation. The full model check used TP8 and 32 local experts.

- 2026-12-28. Check panel offsets against the original three-dimensional CPU layout. All 195 measured layers improved. Record the slowest rank of each layer separately from engine readiness.

- 2026-12-28. Use 1,024-row strips where the inner dimension is divisible by 1,024 and the activation tile remains in L1. Keep 768 for the 2,304 input. Each 256-row prefill tile uses shorter L1 pages and a single L0A slot. Explicit matrix and fixpipe ordering protects the accumulator. Discard the exploratory narrow output schedule that failed during an isolated test.
- 2026-12-28. Keep kernel, engine, and text loop ratios separate. A 78-layer GLM-5.4-derived checkpoint exercises the GLM engine, while the text pilot follows all 106 passes.

- 2026-12-28. Choose replication from the allocated row count and agree across all ranks before any capture. All eight workers need panel weights and deterministic HCCL AIV reductions with the default algorithm. DSV41_REPLICATED_DISABLE restores the original order. Six-row cases varied between runs, so five-draft verification keeps sequence parallelism.

- 2026-12-28. Retain all GLM sparse index columns. On two B2 attention banks even the subset through 512 positions showed 27 failures in 61 cases. The separate nine-page second-pass cache still passes the original 49 generation comparisons.

- 2026-12-28. Select 256-row FP16 vector operations and 1,024-row publication groups for all GLM capacities. At more than 768 allocated assignments use at most 128 tokens per job. Arm 5 won 208 of 224 paired trials against the initial panel and all 14 case medians. DeepSeek retains its BF16 schedule.

- 2026-12-28. Publish one index for all seven supported families and separate the GLM‑5.4 pilot from the compatible text fixture. Rerun the stored replay and media checks on the exported CSV files.

- 2026-12-28. Share the two native W8A8 controls across the three selective replacements in the 78-layer fixture. The full process order was 0, 3, 12, 1, 1, 12, 3, 0. Do not count a reference process more than once.

- 2026-12-28. Test a single mixed query projection and rotation against the separate kernels. Retain the latter. One-row TP8 latency increased from 22.186 to 22.695 ms with the mixed path. Earlier scratch reuse did not consistently help.

- 2026-12-28. DeepSeek column mHC and direct dispatch won all 608 and 576 isolated cases. W4 with replicated TP8 rows already captures most of the benefit. Enabling both extra paths changed 445 replay calls by a factor of 0.989. Column mHC alone reached 1.007 with inconsistent pair directions. The native-to-combined text comparison includes 445 replay, three capture and seven prefill calls, with no image inputs. A failed AIV name lookup now unloads that binary. A unit test checks each requested name against the linked vector ELF.

- 2026-12-28. All 572 quantized GLM residual tests matched the generic kernel. Verified the exact outputs of four fresh engines in each of TP8 and DP2. Keep the generic entry point for all other layouts and the opt-out path. Catch missing AIV symbols at build test time and release partially resolved GLM vector images.

- 2026-12-28. Checked the pre-collective path, KV allocation, AIV lookups, workspace and scratch allocation on one eight-device 910B2 machine. Mistral confirmed eight unloads for each partial registration case. The unmodified synthetic Mistral test matched all 1,118,208 logits across the compared graph replays. In-flight HCCL failures and distributed recovery are outside this check.

- 2026-12-28. Tested device selection, retry, partial symbol lookup and concurrent loaders with CPU mocks and separate B2 processes. All 128 device checks completed for Qwen Image, H3 and H3 decoder paths. Timings exclude weight loading and inference.

- 2026-12-28. The original FP16 and FP32 Euler paths changed suffix elements at 46 and 43 of 61 lengths, respectively. Verified the release images on B2 with 36 private and 155 shared paired checks plus 28 shared reference tests. The private median gains on 14 timed sizes were 0.30% and 0.93%. The main result is bounded writes.

- 2026-12-28. Two native versus default checks matched 22,624,000 logits, 175 greedy outputs and 525 draft IDs. All four process runs matched all 455 generated tokens. Replay accounted for 92.8% of the net time saved, with 431 faster steps out of 445.

- 2026-12-28. Use a bitmap for eligible GLM FP16 one-token mixed projections. Keep fixed panel schedules for prefill. Retain counts for DeepSeek.

- 2026-12-28. Check 7,717 vision lengths through the full and final query tiles. Retain padding only on K and the score matrix. Padding the value reduction changed 4,538 values at 416 lengths. With the logical reduction all 126,887,978,208 probabilities and 1,514,903,552 attention outputs matched.
- 2026-12-28. Keep image-only CPU preparation separate from encoder and full-service timing. The same inputs at the same cache state matched across four HTTP launches. A change in prefill boundaries or prefix state can change a greedy completion even without drafts. Retain the service configuration.

- 2026-12-28. The release workspace passed 121 tests on aarch64. The separate copy with pending local changes passed 157. The DeepSeek, GLM and Mistral operator programs completed. The synthetic 48-row QLI prep case still differs from the unfused reference at 31 integer outputs by one. The historical probe found the same counts. The deployed and optimized fused kernels match byte for byte.
- 2026-12-28. Across two control, candidate, candidate, control runs, all 455 generated IDs matched per process. The first prompt took 3599.5 and 3194.4 ms. The first two steps together cost an additional 77.0 ms on the optimized path. The next 63 saved 482.1 ms.
- 2026-12-28. The TP8 request comparison isolates the text and vision switches. It matched every response at the same input and cache state across eight launches for each draft setting, 784 requests in all. All 48 on-demand main-model graph captures began after the first content in their request.

- 2026-12-28. On 910B2, read normalized H3 audio weights directly from the checkpoint mapping. Iterate over eight rows while retaining the FP64 accumulation order in each row. All 2,970 timed tensor comparisons matched. The 22 stereo comparisons covered 21,120,000 bytes including warmups. All 120 media files matched the reference at their respective sizes. Treat the speedup as a loading improvement. The two-second whole-process mean was slightly higher with this change alone.

## 9. Parallelism playbook

Use separate hardware processes for independent measurements. Keep one writer for shared code and integrate only tested variants. Compare both chip families to the same baseline.

## 10. File index

- Shared C and Rust dispatch, Ascend C kernels, tests and generated artifacts are in the sibling repository `../ominix-aiv-kernels`. See `scripts/compare_aiv.sh` and `benchmarks/910b/` there.
- Native models call these through `*/src/cann`, `qwen_common/ascend_kernels`, `qwen_image21` and `minimax_h3`.
- Mistral history uses `mistral5-ascend/src/model.rs`, `src/cann/mod.rs`, `src/bin/kernel_smoke.rs`. The full fixture lives in `src/bin/e2e_smoke.rs`.
- Shared query preparation lives in `ascend_kernels/qli_q_prep.h`. Run `tests/compare_decoder_aiv.sh BASELINE DEVICE TRIALS` after sourcing CANN with NumPy installed. Raw paired timings are under `docs/benchmarks/910b/910b{1,2}`.
- Mistral private cases use `tests/compare_mistral_aiv.py` from the same decoder script. `tests/prepare_aiv_reference.py` builds isolated, synchronization-only reference sources for two unstable kernels.
- Speech measurements use `tests/compare_speech_aiv.py` and `tests/compare_tts_projection_aiv.py`. Per-host ASR, generation and streaming results are in `speech_model.csv`.
- For the additional decoder cases see `tests/compare_rope_aiv.py`, `tests/compare_pool_aiv.py` and `tests/compare_indices_aiv.py`. Timing files are `rope.csv`, `pool.csv` and `indices.csv`.
- Visual and speech headers and tests use `tests/compare_media_aiv.sh BASELINE DEVICE TRIALS`. The H3 CPU checks are `tests/compare_h3_{linear,weights,cache}.cpp`. Raw image and video timings and hashes are in `910b2/image_model.csv` and `910b2/h3_model.csv`.
- H3 sharded uploads use `minimax_h3/minimax_h3_e2e.cpp` and `qwen_common/qwen_cann_nz_ops.h`. The cold and cached runs are in `910b2/h3_replicated.csv`.
- H3 attention uses `tests/compare_h3_sol_aiv.py`. See `h3_sol.csv`, `h3_cpu_projection.csv` and `910b2/h3_final.csv` for final attention, CPU and whole-model results.
- Router and greedy tests use `ascend_kernels/router_topk.h`, `tests/compare_router_aiv.py`, `tests/compare_mistral_{aiv,logits}.py`. Results are in `router.csv`, `mistral*.csv`.
- Small expert tests run in `tests/compare_moe_dispatch_aiv.py`. See `deepseek_dispatch.csv`, `910b2/deepseek_dispatch_graph.csv` and `910b2/image_layout.csv` for this round.
- Both DeepSeek probes live in `deepseek-v41-ascend/src/bin/cann_smoke.rs`.
- Shared expansion and grouped activations live in `ascend_kernels/{moe_dispatch,routed_swiglu}.h`. See `moe_dispatch.csv`, `routed_swiglu.csv`, `glm_swiglu_boundary.csv`, `910b1/glm_fixture.csv` and `910b2/deepseek_activation_graph.csv`.
- DeepSeek negotiates HBM and active RAM in `deepseek-v41-ascend/src/{cluster,model}.rs`. Run `cargo test -p deepseek-v41-ascend --lib cluster::tests` for two- and four-node loopback and wire compatibility checks.
- Weight loading uses `qwen_common/qwen_{gguf_reader,speech_weights,cann_weight_loader}.h`, `qwen_common/ascend_kernels/weight_quant.h` and `qwen_image21/weight_load_barrier.h`. See `tests/check_weight_loaders.sh`, `tests/compare_weight_quant_aiv.py` and `{weight_quant,weight_upload,speech_load,image_load}.csv`.
- For address validation see `deepseek-v41-ascend/src/model.rs` and `src/bin/parity_check.rs`. Run `cargo test -p deepseek-v41-ascend --lib kv_address_tests` and `cargo test -p deepseek-v41-ascend --bin dsv41-parity-check replay_blocks`.
- Run `python3 docs/benchmarks/910b/check_replays.py` to validate `910b2/deepseek_{combine,vector}_graph.csv` and the two `glm_fixture.csv` files. The restoration microbenchmarks are in `moe_combine_experiment.csv`.
- Speech GEMV and code predictor. `qwen_common/ascend_kernels/{cp_gemv.h,qwen_aiv_kernels.cpp,qwen_aiv_runtime.cpp}`, `tests/compare_tts_gemv_aiv.py` and `docs/benchmarks/910b/910b2/{speech_decode,speech_final,tts_gemv,tts_projection_final}.csv`.
- `ascend_kernels/moe_dispatch.h`, `tests/compare_moe_dispatch_aiv.py` and `docs/benchmarks/910b/910b2/moe_vector.csv` cover the three K values.
- `deepseek-v41-ascend/src/{model,dspark}.rs`, `glm53-ascend/src/model.rs` and the two arena CSVs cover the expert scratch checks.
- `mistral5-ascend/src/{cache,cluster,model}.rs`, `src/bin/e2e_smoke.rs`, `tests/compare_mistral_mxfp4_aiv.py` and the Mistral B2 tables cover dequantization, projection, scratch storage and graph replay.
- `mistral5-ascend/src/{model.rs,cann/mod.rs}`, `mistral5-ascend/kernels/mistral5_aiv_kernels.cpp` and `tests/compare_mistral_cache_aiv.py` cover single-token attention. Timings are in `docs/benchmarks/910b/910b2/mistral_cache.csv`.
- `ascend_kernels/{lm_head.h,logits.rs}`, the two decoder engines and `deepseek-v41-ascend/src/dspark.rs` implement BF16 winner selection and compact collectives. See `tests/compare_{lm_head,markov,recv_metadata}_aiv.py` and `docs/benchmarks/910b/910b2/{deepseek_exchange,deepseek_threshold,deepseek_markov,head_check,head_replay}.csv`.
- `docs/benchmarks/910b/910b2/http-and-glm54.md` covers the eight fresh server runs, chat checks and the initial GLM-5.4 loop pilot.
- `ascend_kernels/expert_{loader.rs,pack.h}`, `tests/compare_expert_pack_aiv.py` and `docs/benchmarks/910b/910b2/expert_weights.md` cover group-32 MXFP4 and group-128 INT4 conversion.
- `docs/benchmarks/910b/910b2/{http-and-glm54.md,glm54_text.csv}` include the text boundary probes and speculative trials.
- `ascend_kernels/router_topk.h`, `tests/compare_router_aiv.py` and `docs/benchmarks/910b/910b2/router.md` cover the shortened final merge and width tests.
- `docs/benchmarks/910b/910b2/glm-engine.md` links the corrected fixture, per-process checks and 64 generation trials.
- `ascend_kernels/expert_loader.rs`, GLM kernel wrappers, `tests/compare_expert_pack_aiv.py` and `docs/benchmarks/910b/910b2/{expert_weights,glm54-draft}.md` cover GLM expert scale handling and text validation.
- `ascend_kernels/fp8_{weights.h,loader.rs}`, both FP8 loader integrations, `tests/compare_fp8_aiv.py` and `docs/benchmarks/910b/910b2/fp8_projections.md` cover FP8 conversion.
- `ascend_kernels/router_topk.h`, DeepSeek graph buffers, `tests/compare_live_aiv.py` and `docs/benchmarks/910b/910b2/live_padding.md` cover active packet counts.
- `docs/benchmarks/910b/910b2/glm54-draft.md` links the teacher-forced probe, per-region totals and matched-length comparison on both expert scale types.
- `deepseek-v41-ascend/kernels/fp8_bf16.h` performs BF16 conversion. `docs/benchmarks/910b/910b2/fp8_projections.md` links both the rank samples and paired maxima.
- `glm53-ascend/src/model.rs` sequences the expert reductions and TP gather. `docs/benchmarks/910b/910b2/glm-engine.md` links deterministic order, sender and receiver checks and the standalone burst test.
- `minimax_h3/h3_device_quant.h`, `h3_dit_upload.h`, `h3_text_encoder.h` and the decoder runtime implement H3 staging and computation. `docs/benchmarks/910b/910b2/h3.md` records the full comparison and host checks.
- The GLM-5.4 text pilot uses the shortened step in an isolated workspace. See `910b2/glm54-draft.md`, `glm54_clip.csv`, `glm54_clip_summary.csv` and `glm54_paired.csv` for the expanded validation.
- `docs/benchmarks/910b/910b2/bf16-vocabulary.md` links the rank data and stripe comparisons for DeepSeek and GLM.
- `docs/benchmarks/910b/910b2/decode-rotations.md` describes which DeepSeek projections use grouped rotation and how to repeat the comparisons.
- `deepseek-v41-ascend/kernels/compressor.h` and `tests/compare_compressor_aiv.py` implement and check the C1 and C2 cache write.
- `docs/benchmarks/910b/910b2/glm54_window/` contains the allocation audit, paired output digests, two attention checks and a standalone verifier.
- `docs/benchmarks/910b/910b2/profile/` records device-zero kernel, transfer, call-shape and interval summaries.
- `ascend_kernels/w4a16/`, `ascend_kernels/expert_loader.rs`, the two engine adapters and `tests/compare_w4a16_mixed.{py,sh}` implement and check count-based W4A16 projections. `docs/benchmarks/910b/910b2/routed_w4/` contains per-rank and isolated measurements.
- `ascend_kernels/{aicore.rs,build_aicore.rs,heads}`, the two engine build scripts and `tests/compare_head_bmm.{sh,py}`. See `docs/benchmarks/910b/910b2/projections/` for replay coverage, rejected W8 variants and switches.
- `glm53-ascend/kernels/glm53_aiv_kernels.cpp`, its launchers, `tests/compare_glm_restore_add.py` and `docs/benchmarks/910b/910b2/direct_glm/` cover restoring expert rows and adding the shared branch.
- `tests/compare_glm_dispatch_one.py` checks one-token selection and replication using the GLM vector image. The per-shape report and service-independent greedy timings are in `docs/benchmarks/910b/910b2/direct_glm/dispatch*.csv`.
- `docs/benchmarks/910b/910b2/expert_weights.md` and `routed_w4/panel_load.csv` record the direct panel conversion checks and timings.
- `docs/benchmarks/910b/910b2/routed_w4/{selected,all_route_summary}.csv` record rotating layer weights and the full DeepSeek route replay.
- `deepseek-v41-ascend/src/model.rs` selects fixed-address graph buffers for small TP8 buckets. `docs/benchmarks/910b/910b2/deepseek_tp8/` contains the collective and generation comparisons.
- `docs/benchmarks/910b/910b2/glm54_window/short_{indices,cases}.csv` records the rejected sparse-index experiment and exact controls.
- `docs/benchmarks/910b/910b2/routed_w4/check_prefill.py` verifies timing order, per-case summaries and the combined projection checks.
- `docs/benchmarks/910b/README.md` links measured inputs, limitations and instructions for recalculating paired results. `check_models.py` checks the media and Mistral evidence.
- `docs/benchmarks/910b/910b2/projections/check_selections.py` checks shared controls and recomputes the selective projection ratios.
- The query experiment is in `docs/benchmarks/910b/910b2/projections/query_*.csv`. The measurement package includes the isolated source transformation, build and validation checks.
- `docs/benchmarks/910b/910b2/deepseek_tp8/ablations/` contains separate operator, shape and token-level comparisons.
- `docs/benchmarks/910b/910b2/glm_residual/` includes the operator counts and per-engine digests.
- `ascend_kernels/worker_start.rs` and `ascend_kernels/device_init.rs` implement the shared cleanup. `docs/benchmarks/910b/910b2/startup/` records the process results.
- `tests/test_media_loaders.sh` checks the private loaders. `docs/benchmarks/910b/910b2/startup/media.csv` records synchronized eight-device registration.
- `tests/compare_euler.py` and `docs/benchmarks/910b/910b2/euler/` cover latent buffers, optional FP16 output and sentinel bytes.
- `docs/benchmarks/910b/910b2/deepseek_tp8/ablations/default_step.csv` compares the chosen text configuration against native grouped matmul.
- `docs/benchmarks/910b/910b2/routed_w4/bitmap/` contains the dispatcher tests, within-process and fresh-process comparisons, and a verifier for the adaptive schedule trials.
- The vision kernels, host launches and lifetime boundaries are in `deepseek-v41-ascend/{kernels/vision_aiv.h,src/cann/vision_aiv.rs,src/vision/blocks.rs}`. Use `tests/compare_deepseek_vision.py`, `tests/compare_vision_attention.py` and the offline checks in `docs/benchmarks/910b/910b2/deepseek_vision`.
- docs/benchmarks/910b/910b2/deepseek_tp8/recheck and deepseek_vision/requests.md record cumulative first-request costs, the four switch combinations and checks of all response identities.
- minimax_h3/h3_audio_weights.h converts the decoder's FP32 weight-normalized convolutions. tests/compare_h3_audio_weights.py and docs/benchmarks/910b/910b2/media/audio.md document the checks, costs and concurrent branch behavior.

## 11. Session boot checklist

1. Read this file and inspect the status of both repositories.
2. Check free device memory with `npu-smi info` and verify the baseline ELF hash.
3. Run `ominix_aiv_test_c` on a device with sufficient capacity and check the summary.
4. Continue the first open milestone using private test directories.
