# GLM-5.4 draft length on eight Ascend 910B2 cards

For strict greedy decoding, use direct verification without drafting. Three draft tokens gave the best aggregate rate among settings that matched all five prompts on the BF16-scale fixture. The FP16-scale run shows why this result cannot guarantee identical output on other inputs.

The [text pilot](http-and-glm54.md) runs the two learned gates and all 106 layer passes with TP8. It uses quantized expert weights with one scale per 128 values. In this document FP16 and BF16 refer to the input expert scales. The source is the [FP8 checkpoint](https://huggingface.co/zai-org/GLM-5.4-FP8/blob/main/config.json). None of these numbers measure the original FP8 model at its original precision, vision or a concurrent HTTP service.

## Interleaved tests with BF16 input scales

Each case starts with eager greedy generation, then one graph warmup per draft length, then three interleaved trials per length. In total there are 105 generations, each with 128 output tokens. There is no prefix reuse. [Individual records](glm54_sweep.csv) include token digests and the zero-based first mismatch. [Aggregates](glm54_sweep_summary.csv) include per-case timings. Match counts below include warmups and compare the entire output sequence and stop status. Each draft length repeated its own sequences exactly.

| Draft tokens | Exact graph runs | Warm decode tokens/s | Warm request tokens/s |
|---:|---:|---:|---:|
| 0 | 20 / 20 | 19.28 | 17.45 |
| 1 | 20 / 20 | 28.31 | 24.42 |
| 2 | 16 / 20 | 31.98 | 27.06 |
| 3 | 20 / 20 | 32.59 | 27.48 |
| 4 | 12 / 20 | 33.22 | 27.95 |

Decode divides the total 1,905 tokens after the first token by the sum of measured decode times. Request rate divides all 1,920 tokens by elapsed generation time including prefill and the first draft. These exclude model loading. Compared with graph decoding without drafts, three drafts improved those rates by 69.0% and 57.4%. The two-draft run diverged at index 22 of the 2,027-token prompt. Four drafts diverged at index 35 there and at index 34 of the 2,591-token prompt. Repetition alone would miss these differences.

## FP16 input scales

The [FP16 runs](glm54_text.csv) have the label `p54f`. Direct graph decoding matched eager in 26/26 tests. Three drafts matched in 24/26. Both failures began at output index 34 for the 2,027-token prompt, which crossed the sparse selection boundary. The five long-output cases ran at 19.26 tokens/s combined with direct graph decode, and 33.26 with three drafts, including the divergent case. Request rates were 17.44 and 27.92. These are single warm measurements on each case. The eight additional boundary probes used shorter budgets.

A separate command-line run used the model's chat template, real tokenization, the FP16-scale conversion and three drafts. It returned 42 for 17 + 25, 巴黎 for the capital of France and 12 for 144 divided by 12. It reached EOS on all three. These are command-line smoke tests. No comparison against an independently executed full-precision checkpoint has been made.

## Keeping a verification batch on one side of the sparse boundary

The pilot now shortens the verification step to end at `index_topk` when necessary. For example, with 2,046 tokens in cache, a batch of four can verify its first two rows. The next step begins with 2,048 tokens in cache. This keeps one graph call from selecting a single attention path for both sides of the transition. The pilot still defaults to zero drafts and accepts at most three.

The [teacher-forced test](glm54_teacher.csv) compares 1,980 rows of 154,880 logits each, using identical token histories and a single-query reference. It covers 44 starting positions on each of three prompts using BF16 input scales. Each verification group has one target token plus the proposed drafts. At widths two through four, all 1,168 rows wholly inside the dense or sparse region were exact. All 20 rows in mixed groups differed, including six changes to the greedy token. At width five, even groups on a single side differed on 85 of 305 dense rows and 334 of 335 sparse rows. Eight sparse rows changed the greedy token. Changing only later tokens left the first row unchanged in all 156 perturbation tests. See the [breakdown by width](glm54_teacher_summary.csv).

The [paired boundary runs](glm54_cross.csv) each use ten prompt lengths from 2,027 to 2,049, a 64-token budget, one eager reference and one direct graph check per prompt. Cells count complete graph outputs matching eager, including the stop status.

| Expert scale type | Direct | One draft | Two drafts | Three drafts | Four drafts |
|---|---:|---:|---:|---:|---:|
| BF16, original | 10 | 5 | 4 | 4 | 0 |
| BF16, shortened | same reference | 10 | 10 | 10 | 1 |
| FP16, original | 10 | 5 | 4 | 3 | 1 |
| FP16, shortened | same reference | 10 | 10 | 10 | 4 |

The boundary rule fixed all observed differences for one through three drafts on this set. Width five needs a separate investigation. These results apply to this single-sequence text pilot only.
