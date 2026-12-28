# GLM residual normalization, 910B2

The specialized 6,144-wide path covers the two quantized FP16 and BF16
layouts used at MoE boundaries. Other widths, data types and dense calls
retain the generic kernel. OMINIX_NORM_DISABLE=1 also forces the generic
version. The new entry point requires the B2 mixed W4 path.

All 572 isolated cases reproduced the earlier kernel's outputs over
4,051,635,328 bytes. The median operator speedup was 1.0416×. The engine
experiment changed only this normalization on a compatible local text
fixture with real quantized expert weights. The median replay ratios over
nine shapes were 1.00125× in 78-layer TP8 with MTP and 1.00147× in
64-layer DP2. The small differences are below normal process variation.
The four outputs per mode had matching SHA-256 digests. The test does
not establish model quality or the performance of the GLM-5.4 pilot.

Use tests/compare_glm_add_norm.py with the GLM vector ELF and its previous
build to repeat the isolated checks. See its help for controls.
