# Expert selection on 910B2

Each 32-lane sort attaches the original expert IDs. For 128, 256, 384 or 512 columns the last merge sees the leading eight candidates from each run, or twelve for top ten. Candidates outside a prefix already have enough better-ranked neighbors to exclude them from the result. Keeping the original run order preserves the handling of ties. Other widths use the vendor sort after rounding to a multiple of 32. Widths with fewer than three selections still use repeated reduction. A row-strided copy fills any missing lanes with zero logits and negative infinity bias.

These tests compare ordered IDs and bytes of the weights. Packed cases include the payload, metadata and alignment bytes. The [width check](router25_widths.csv) covers widths 1 through 512 with a varying selection count, once for DeepSeek and four input/output type combinations for GLM. Its 2,560 cases have one timing trial each and serve only as a correctness check.

* [DeepSeek and GLM](router25_all.csv) use the earlier selection code in `401851563` as the reference. The 444 cases include random, extreme, tied and packet tests. Exclude the 80 unpack cases from the selection timing. In this suite a label ending in `padded` uses an explicitly padded reference input.
* [Partial widths](router25_unaligned.csv) compare the same logical input directly on both sides. Use `tests/compare_router_aiv.py BASE NEW --group unaligned --trials 19`. Replace `unaligned` with `widths` and set `--trials 1` for the coverage test. Both arguments are directories containing model ELFs as built by `tests/compare_decoder_aiv.sh`. Older code before the input tail fix can drop the end of an expert row and cannot serve as a direct reference.
* [Mistral](router25_mistral.csv) uses `tests/compare_mistral_aiv.py` with `--group router`. The comparison build already had row padding, which is inactive for the model's fixed width of 512. Its final merge still processed the full 512 entries.

All comparisons matched. Values below are the medians of baseline time divided by candidate time, over the specified cases. Each case includes 19 trials. Small shapes have few active cores and dispatch overhead can dominate. These are standalone kernel measurements.

| Family and suite | At least 256 rows | Faster cases | Below 256 rows | Faster cases |
|---|---:|---:|---:|---:|
| DeepSeek mixed | 1.111× | 25/25 | 1.005× | 47/87 |
| GLM mixed | 1.063× | 30/30 | 1.002× | 119/222 |
| Mistral | 1.125× | 22/22 | 1.010× | 23/30 |
| DeepSeek partial widths | 1.873× | 11/12 | 1.120× | 28/36 |
| GLM partial widths | 1.634× | 48/48 | 1.111× | 117/144 |
