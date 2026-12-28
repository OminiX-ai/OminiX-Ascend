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
