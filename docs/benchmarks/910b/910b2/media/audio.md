# MiniMax H3 audio decoder weight loading on 910B2

For normalized FP32 convolution weights, the loader reads from the model mapping and writes directly to the FP16 upload buffer. It avoids the large intermediate copies of the source and normalized tensors. Other weight formats retain their existing loader.

* The converter packs independent rows in blocks of eight. On AArch64, NEON double lanes accumulate adjacent rows while preserving the sequence of columns within each row. Single-row code handles the tail.
* Each input value is an FP32 number. Its square fits in FP64 without loss of precision. The scale still uses the existing square root, epsilon and cast. The final conversion retains truncation, saturation and signed zero. It does not round to nearest.
* OpenMP distributes sufficiently large tensors over up to eight workers. A single worker can run the entire conversion.

## Comparisons

| Scope | Reference | Optimized | Pairs faster |
|---|---:|---:|---:|
| Transform 135 tensors with one worker | 449.60 ms | 194.44 ms | 11/11 |
| Transform 135 tensors with up to eight workers | 436.91 ms | 39.67 ms | 11/11 |
| Load decoder on one device, short input | 622.34 ms | 190.21 ms | 10/10 |
| Load decoder on one device, long input | 540.65 ms | 132.17 ms | 10/10 |
| Load and synthesize, 93 latent positions | 658.20 ms | 226.08 ms | 10/10 |
| Load and synthesize, 207 latent positions | 602.69 ms | 194.05 ms | 10/10 |
| Audio branch during 768 × 448 generation | 1,104.35 ms | 711.75 ms | 6/6 |
| Audio branch during 1,344 × 768 generation | 1,721.75 ms | 1,171.85 ms | 6/6 |
| Whole process, 768 × 448 | 19.48 s | 19.24 s | 2/6 |
| Whole process, 1,344 × 768 | 25.235 s | 24.169 s | 4/6 |

Each cell is the median within one arm. The CPU comparison sums the times for all tensors before taking the median over iterations. The checkpoint uses 135 gain and direction pairs totaling 129,580,912 packed bytes. [All 2,970 timed tensor checks](audio/chosen/h3_audio_host.csv) passed. The standalone test also checks 143 synthetic shapes including misaligned inputs and 458,752 raw FP32 bit patterns against the existing half conversion.

The [single-device comparison](audio/chosen/h3_audio_branch.csv) loads real weights with the same runtime and identical synthetic latents. The first pair at each length warms up the runtime and is excluded from the timing summary. All 22 pairs matched on 21,120,000 bytes of stereo FP32 waveforms, including warmup. Once loaded, synthesis took about 36 and 62 ms for the two lengths with either implementation. The improvement comes from preparation.

The [24 complete processes](audio/chosen/h3_audio_processes.csv) include two denoising steps, cached text embeddings, a quantized weight cache, video decoding, file output and teardown. Each group of four runs reverses the order of the two adjacent comparisons. The audio preparation stage improved in all 12 pairs. Audio and video run concurrently. Synthesis sometimes took longer with the concurrent video branch. The small video's mean time rose from 19.271 to 19.939 s, even though its median fell slightly. The [paired comparison](audio/chosen/h3_audio_process_summary.csv) shows no consistent whole-process benefit from this one change. A separate [full release comparison](media330/video.csv) measures all changes together against 95c7817e0.

The timing print between the inner and outer audio timers accounted for up to 3.49 ms. The outer duration includes this interval. The [120 output files](audio/chosen/h3_audio_files.csv) match the reference at each size, including all WAV and MP4 files.

## Repeat

* Use `python3 tests/compare_h3_audio_weights.py PATH_TO_AUDIO_SAFETENSORS --threads 8 --trials 11` in the repository on a host with g++ and OpenMP. Repeat with one thread. The synthetic tail checks can also run without weights by building the test with a C++17 compiler and passing `--shapes`.
* From this directory run `python3 review.py` to check all saved records. The measurement archive includes `reproduction/media/build.sh` and `reproduction/media/run.sh` for the NPU comparison and instrumented process runs.
