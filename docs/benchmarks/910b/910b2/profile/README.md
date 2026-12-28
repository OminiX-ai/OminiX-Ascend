# TP8 decode tasks on device zero

These CANN 9.3 profiles are for locating expensive calls. Use unprofiled alternating trials to judge speed changes. Both engines used the experimental 128-column W4A16 layout and native ACLNN W8A8 projections. The data refer to one observed rank of an eight-device run. The GLM profile covers the 78-layer engine with converted weights and MTP. It excludes the separate 106-pass text experiment.

| Model | Windows | Graph steps per window | Compute calls after merging | Mixed pairs merged |
|---|---:|---:|---:|---:|
| DeepSeek-V4.1-Flash-1214 | 6 | 5 | 36,925 | 9,860 |
| GLM | 5 | 8 | 82,792 | 29,016 |

The first GLM window has one active sequence with 17 cached positions and one new position. Its [W8A8 shape table](gp120_w8.csv) accounts for 489 native INT8 projections per step. Their cumulative 11.57 ms made up 37.2% of the [summed compute time](gp120_kernels.csv), ahead of routed W4A16 projections at 18.3%. Overlapping work contributes to the sum more than once. The [union of compute intervals](gp120_windows.csv) covered 23.83 ms of the 24.74 ms profiled step. Neither measure predicts the time a replacement kernel can save.

DeepSeek's [first window](dp120_windows.csv) has one active sequence with 16 cached positions and one new position. In one [AllGather group](dp120_collectives.csv), a single call lasted 39.17 ms against a median of 7.62 microseconds. This is rank-local elapsed time, which includes peer waits and profiling effects. Treat this outlier separately from kernel execution time.

## Counting rules

Start profiling before the first graph capture. Select complete device intervals inside the marked replay windows. Pair an anonymous AI_CORE record with a unique overlapping named mixed task on the same stream and local task ID. Match context IDs when both are present. Replace the pair by its interval union. Retain timestamps for every replay when looking up names by global task ID. Use the start timestamp and global task ID together to identify the AIV collective.

The type files preserve raw events. Kernel files report summed time, time covered by at least one call of that type, and time when only that type was active. The computation includes communication kernels and excludes event waits. The W8 files include only calls with matching input and output dimensions and the expected physical NZ shape.

See `reproduction/tasks` in the measurement package for the profiler build, interval reduction and offline consistency checks. The analyzer accounted for every labeled W8 projection and AIV collective in the 11 windows.
