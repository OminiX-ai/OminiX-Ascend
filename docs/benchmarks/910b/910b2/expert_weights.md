# B2 device conversion of expert weights

The real-weight checks use the original CPU conversion and the device conversion on the same eight NPUs. Each layer runs both conversions. Even layers run the CPU version first and odd layers run the device version first. The clock starts after a barrier and stops after stream synchronization. Readback and byte comparison are outside the interval. The [layer table](expert_layers.csv) reports the slowest of eight ranks in each arm. Adding these maxima gives a cost for the measured conversions alone. Whole-engine readiness also includes other tensors, collective initialization and memory allocation.

The DeepSeek V4.1 Flash 1214 run includes 40 target layers and three DSpark layers. The GLM run uses a group-128 INT4 fixture made from GLM-5.4 text tensors with BF16 scales, including the separate draft layer. The tests compare both packed matrices and both scale tensors for every rank as byte arrays. They establish identity with the existing conversions. The quantization of the fixture itself can change the original model's output.

The DeepSeek kernel uses the same eight candidate quantizers, FP32 error accumulation order, tie selection and BF16 scale rounding as the host converter. The GLM kernel transposes packed INT4 and converts the BF16 scales using a precomputed table that applies the host FP16 rounding. The original CPU paths handle the other configured shapes and legacy formats.

To check the vector code independently on B2, run `tests/compare_decoder_aiv.sh` against a baseline source checkout. Its `expert_pack` group compares ordinary, extreme and patterned inputs with NumPy. [Tile measurements](expert_tiles.csv) and [copy measurements](expert_io.csv) record the tested alternatives. The copy comparison uses cached files and varies the input window size and source API.

| Model | Layers | Exact bytes | CPU sum (s) | Device sum (s) | Median speedup | Faster layers |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek and DSpark | 43 | 313,408,880,640 | 119.24 | 12.02 | 9.99× | 43 |
| GLM fixture and draft | 76 | 378,695,319,552 | 77.56 | 15.84 | 4.87× | 76 |
