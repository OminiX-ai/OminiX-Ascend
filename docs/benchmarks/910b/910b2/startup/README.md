# Startup checks on one eight-device 910B2 host

Each row in startup.csv and mistral_startup.csv describes a fresh process.
A test-only build injects an error and requires that the coordinator
return it and shut down all local workers before exiting successfully.
The success run uses the same startup path without injecting an error.
The release executables do not expose a fault injection switch.

The tests use DeepSeek-V4.1-Flash-1214, a compatible 78-layer GLM text
fixture, and the four-block synthetic Mistral test. The lookup cases
exercise partial registration of shared and private AIV images. Repeated
workspace allocation failures also check device memory after cleanup.
Memory samples include unrelated device users.

The separate Mistral replay compares a release build with and without
the small GEMV path. All 1,118,208 FP32 logits agree in the single and
multi-token runs. None of these checks simulate interrupted HCCL operations,
remote node loss or a hardware reset.
