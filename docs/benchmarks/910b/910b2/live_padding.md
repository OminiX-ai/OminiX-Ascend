# DeepSeek routed expert work in padded batches

Captured graphs reserve a fixed number of input rows. When a request batch is smaller or the two replicas differ in size, some rows exist only to fill that reservation. On the W4A16 DeepSeek V4.1 Flash 1214 path the packet encoder now sends an out-of-range expert ID and zero weight for each inactive slot. The short AIV expansion ignores those slots. Collectives retain the original packet size and rank order. The device receives the number of active rows with the existing token ID upload.

The count applies only where the short expansion is available, with eight expert ranks. For one replica, slices that must be full use the original encoder. A replica in a two-replica group can be empty regardless of the graph's capacity. All of its slices must handle that case.

## 910B2 measurements

The [packet comparison](live_packets.csv) uses 238 cases, including copies with all, part or none of a slice active. The 89,026,560 output bytes agreed with the reference that applies the sentinel to the previous packet format. Equal counts add some work to packing. The intended savings come from the grouped expert multiplications downstream.

The [graph comparison](live_padding.csv) ran with all 40 target layers on eight devices. Each process captured both alternatives on the same weights. A reference comparison for every real row checked all 129,280 scores, greedy output and requested top log probabilities, including a repeat after a graph change. Across 129 test cases this covers 9,246 rows and 1,195,322,880 scores. All matched. The 1,290 [timed pairs](live_samples.csv) exclude full scores and verify the greedy tokens. Each member has a warmup and five timed calls. The first member alternates. The table reports the median across shapes of the median of ten paired ratios per shape.

| Run | Mode | Padding | Cases | Faster | Median ratio |
|---|---|---|---:|---:|---:|
| lv1p | TP8 | Present | 21 | 19 | 1.0295× |
| lv1p | TP8 | None | 17 | 9 | 1.0000× |
| lv1t | DP2 | Present | 26 | 25 | 1.0588× |
| lv1t | DP2 | None | 12 | 1 | 0.9908× |
| lv2p | TP8 | Present | 5 | 4 | 1.0409× |
| lv2p | TP8 | None | 16 | 7 | 0.9971× |
| lv2t | DP2 | Present | 19 | 17 | 1.0929× |
| lv2t | DP2 | None | 13 | 4 | 0.9894× |

The first run used counts on all eligible ranks. The second reversed graph capture order and used the per-slice rule described above. It added full batches and eleven tests with either the first or second replica empty. Nine of the eleven improved, with median 1.0397×. In the eight other padded DP2 tests, all eight improved, with median 1.1051×. Full DP2 batches were about 1% slower. The rows use different input mixes and cannot be averaged into a projected service speedup. A graph measurement excludes prefill, draft generation, queueing and token streaming.

The two processes for each run used `perf` (TP8) and `throughput` (DP2 with TP4 per replica), HCCL and ACL deterministic execution, a 2,048 MiB eager arena and disabled two-batch overlap. In the CSV, gap 99 means the first replica was idle and gap 100 means the second was idle. Other gaps reduce the second batch size down to a minimum of one. `tests/compare_live_aiv.py` takes the path to the DeepSeek AIV ELF and runs the independent packet checks.
