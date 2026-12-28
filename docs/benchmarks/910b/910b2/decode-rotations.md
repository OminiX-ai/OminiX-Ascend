# DeepSeek rotary updates on 910B2

## Interleaved rotation

The grouped kernel updates only the final 64 BF16 channels of each head. It reads 32 heads across one or more tokens at a time and reuses the FP32 cosine and sine tables. It uses separate FP32 multiplies and an add followed by one cast to BF16. The caller checks the format, strides, byte counts, rotation interval and shape before selecting this path.

The [first comparison](partial_rope.csv) covered 252 inputs. No bits changed relative to `aclnnInplacePartialRotaryMul` in either eager execution or a repeated graph. The test also checks that the unrotated prefix stays exactly equal to its input. Cases include signed zeros, very small normals, different paired trigonometric values and partial groups.

| Heads | Width | Selected tokens | Faster normal inputs | Median speedup |
|---:|---:|---:|---:|---:|
| 1 | 128 | 32–2,048 | 37/37 | 1.85× |
| 1 | 512 | 32–2,048 | 37/37 | 1.83× |
| 8 | 512 | 32–512 | 30/30 | 1.78× |
| 16 | 512 | 32–384 | 28/28 | 1.85× |
| 32 | 512 | 32–192 | 22/22 | 1.85× |

For each input the graph execution order alternated over 19 rounds. The ratio uses the median times per operation in each graph. The table uses pattern 0. The median ratio across the 154 selected normal inputs was 1.83×. Below 32 tokens the median was 1.01× with 18 slower cases among 60, so short inputs keep the original operator.

Run `tests/compare_partial_rope_aiv.py` with the updated DeepSeek AIV ELF, `--extended` and `--trials 19` to repeat the measurement. These are graph kernel timings.

## C1 and C2 decode writes

After the index projection consumes the unrotated 512-channel latent, one kernel rotates the last 64 channels of the latent and index, quantizes the 128-channel index, converts the scale to FP16 and stores all three results. It supports dense inputs from one to 2,048 rows. The index cache can have extra space for Active RAM. The HBM latent capacity limits every direct write. Prefill and the carry update are unchanged.

Positive destination slots must be disjoint. Slot zero is the pool's reserved sink for padding and incomplete pairs. The original scatters can change its contents. The new implementation skips that slot and checks the upper bound before writing.

The [100 comparisons](compressed_write.csv) cover 337,965,056 bytes of cache buffers across 26 input patterns. The test checks the candidate's untouched slot zero against a sentinel and compares the rest of each buffer bit for bit with the seven original operations. It checks both eager execution and captured graph replay. The exponent sweep covers all 32,640 finite nonnegative BF16 peak values with rotation disabled. Other cases exercise trigonometric tables, negative values, zero rows, slot permutations, null destinations and the last valid slot.

| All rows active | Original µs | Fused µs | Ratio |
|---:|---:|---:|---:|
| 1 | 29.68 | 10.67 | 2.78× |
| 16 | 46.27 | 10.64 | 4.35× |
| 32 | 68.44 | 10.87 | 6.30× |
| 192 | 104.94 | 10.99 | 9.55× |
| 2,048 | 153.48 | 86.40 | 1.78× |

All 40 timed comparisons improved over 21 alternating rounds. The median ratio over 20 shapes was 5.17× with all slots active and 6.31× with alternate slots zero. Run `tests/compare_compressor_aiv.py` with the DeepSeek AIV ELF and `--trials 21`.

With the two changes combined, a DeepSeek-V4.1-Flash-1214 replay on eight devices matched the original reference byte for byte. TP8 produced 1,289 rows and 666,574,684 bytes. DP2 with TP4 and two-batch overlap enabled produced 2,514 rows and 1,300,053,192 bytes. The streams include greedy IDs, full scores and selected top log probabilities. These checks establish output parity. End-to-end rates need separate measurement.
