# B2 device conversion of expert weights

The real-weight checks use the original CPU conversion and the device conversion on the same eight NPUs. Each layer runs both conversions. Even layers run the CPU version first and odd layers run the device version first. The clock starts after a barrier and stops after stream synchronization. Readback and byte comparison are outside the interval. The [layer table](expert_layers.csv) reports the slowest of eight ranks in each arm. Adding these maxima gives a cost for the measured conversions alone. Whole-engine readiness also includes other tensors, collective initialization and memory allocation.

The DeepSeek V4.1 Flash 1214 run includes 40 target layers and three DSpark layers. The GLM run uses a group-128 INT4 fixture made from GLM-5.4 text tensors with BF16 scales, including the separate draft layer. The tests compare both packed matrices and both scale tensors for every rank as byte arrays. They establish identity with the existing conversions. The quantization of the fixture itself can change the original model's output.

The DeepSeek kernel uses the same eight candidate quantizers, FP32 error accumulation order, tie selection and BF16 scale rounding as the host converter. The GLM kernel transposes packed INT4 and converts the BF16 scales using a precomputed table that applies the host FP16 rounding. The original CPU paths handle the other configured shapes and legacy formats.

To check the vector code independently on B2, run `tests/compare_decoder_aiv.sh` against a baseline source checkout. Its `expert_pack` group compares ordinary, extreme and patterned inputs with NumPy. [Tile measurements](expert_tiles.csv) and [copy measurements](expert_io.csv) record the tested alternatives. The copy comparison uses cached files and varies the input window size and source API.

| Model | Layers | Exact bytes | CPU sum (s) | Device sum (s) | Median speedup | Faster layers |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek and DSpark | 43 | 313,408,880,640 | 119.24 | 12.02 | 9.99× | 43 |
| GLM fixture and draft | 76 | 378,695,319,552 | 77.56 | 15.84 | 4.87× | 76 |

## Both GLM scale encodings

The original host fallback read every input scale as BF16. On an FP16 fixture this silently changed the magnitude. The corrected loader selects by the recorded dtype. It converts BF16 to FP16 by the existing lookup table, transposes FP16 unchanged and rejects inconsistent types within the same rank's bank. The CPU fallback checks the shape, byte count and alignment of every expert view.

[Independent tile checks](glm_scale_tiles.csv) contain 40 cases on 910B2, including eight FP16 cases. Cases cover nontrivial byte patterns, ordinary and extreme scales as well as packed weights. The [full comparison](glm_scale_layers.csv) uses the original host unpacker with explicit FP16 passthrough as the reference. It checks gate/up, down and both scale matrices on every rank of layers 3 through 78. In each comparison both paths receive exactly the same input. The two scale encodings can give different generated text.

| Expert scale input | Bytes matched | Sum of slowest CPU ranks (s) | Sum of slowest AIV ranks (s) | Median layer ratio | Faster layers |
|---|---:|---:|---:|---:|---:|
| FP16, sv35f | 378,695,319,552 | 73.98 | 16.18 | 4.64× | 76 / 76 |
| BF16, sv35b | 378,695,319,552 | 72.43 | 15.94 | 4.54× | 76 / 76 |

The timings exclude readback. See the [loop text checks](glm54-draft.md) for the effect of draft length within each scale format.

## Direct packing for the 128-channel panels

The mixed W4A16 consumer reads each group of 128 output channels as a contiguous matrix. Each device loader wrote its entire four-dimensional bank directly. The check recovered the original column order by comparing each 64-byte piece of packed weights and each 256-byte piece of scales with the CPU loader's three-dimensional result. All four tensors on all eight ranks matched for every layer.

| Bank | Layers | Exact bytes | CPU sum (s) | AIV sum (s) | Median layer ratio | Faster layers |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek with DSpark, pv117d | 43 | 313,408,880,640 | 116.65 | 10.37 | 11.14× | 43 |
| GLM FP16 scale input, pv117f | 76 | 378,695,319,552 | 74.72 | 16.10 | 4.86× | 76 |
| GLM BF16 scale input, pv117b | 76 | 378,695,319,552 | 72.80 | 15.10 | 4.77× | 76 |

Each [per-layer time](routed_w4/panel_load.csv) is the maximum of the eight ranks for one converter. The trials alternate which converter runs first. Timing ends after synchronizing the device and before reading back the results. The sums measure the conversion and transfer work in this experiment. Real model startup also includes other weights, collective initialization and overlapping work. Both GLM runs use the same GLM-5.4-derived fixture and include the separate draft layer.
