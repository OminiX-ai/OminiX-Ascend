//! `LMKDN` KV-Cache Delivery Network Profile & Hybrid State Metadata for Mistral 5 Flash
//! (`NemoChonk-Flash-422B-A24B-Preview`: 40 GDP recurrent layers + 12 DSA MQA/Indexer layers).

use lmkdn::{KvProfile, KvTensorRole, KvTensorSpec, TransferPolicy, WireDType};

pub const MISTRAL5_KDN_PROFILE_ID: &str = "mistral5-hybrid-gdp40-dsa12-v1";
pub const MISTRAL5_DSA_LAYERS: [u16; 12] = [5, 12, 19, 26, 33, 40, 47, 56, 63, 70, 77, 84];
pub const MISTRAL5_GDP_LAYER_COUNT: usize = 40;
/// Constant recurrent state size across all 40 GDP layers (independent of sequence length!):
/// `40 * (conv_state [3, 28160] BF16 + ssm_state [40, 64, 128] F32) = 59,179,008 bytes (~56.4 MiB)`.
pub const MISTRAL5_GDP_RECURRENT_BYTES: usize = 40 * (3 * 704 * 40 * 2 + 40 * 64 * 128 * 4);

/// Build the canonical TP-invariant `lmkdn::KvProfile` for Mistral 5 Flash.
/// Because DSA has `n_kv_heads = 1` (MQA) and GDP state is canonically ordered over all 40 heads,
/// chunks generated on Ascend 910B (`TP8/EP8` or `TP8/EP16`) are 100% TP-invariant and directly
/// consumable by Apple Silicon MLX (`TP4`) or another Ascend cluster via `LMKDN`!
pub fn mistral5_kv_profile() -> KvProfile {
    KvProfile {
        profile_id: MISTRAL5_KDN_PROFILE_ID.to_string(),
        block_tokens: 64,
        swa_window_tokens: 0,
        tp_invariant: true,
        tensors: vec![
            // 12 DSA layers: K [N, 256] + V [N, 256] = 512 BF16/tok -> MXFP4 Bitplane (3.765x)
            KvTensorSpec {
                role: KvTensorRole::DenseKv,
                layer_indices: MISTRAL5_DSA_LAYERS.to_vec(),
                seq_downsample: 1,
                row_dim: 512,
                native_dtype: WireDType::Bf16,
                preferred_wire_dtype: WireDType::MxFp4Gs32Bitplane,
                window_tokens: None,
            },
            // 12 DSA Lightning Indexer K [N, 128] BF16 -> MXFP4 lossless or Int2Asymmetric WAN (8.0x)
            KvTensorSpec {
                role: KvTensorRole::IndexerKey,
                layer_indices: MISTRAL5_DSA_LAYERS.to_vec(),
                seq_downsample: 1,
                row_dim: 128,
                native_dtype: WireDType::Bf16,
                preferred_wire_dtype: WireDType::MxFp4Gs32,
                window_tokens: None,
            },
        ],
    }
}

/// Estimate total wire transfer bytes (DSA KV + Indexer + constant 56.4 MiB GDP recurrent state).
pub fn estimate_hybrid_wire_bytes(seq_len: usize, policy: TransferPolicy) -> usize {
    let profile = mistral5_kv_profile();
    profile.estimate_wire_bytes(seq_len, policy) + MISTRAL5_GDP_RECURRENT_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mistral5_kdn_profile_wire_math() {
        let p = mistral5_kv_profile();
        assert_eq!(p.profile_id, MISTRAL5_KDN_PROFILE_ID);
        assert!(p.tp_invariant);
        let dsa_lossless_64k = p.estimate_wire_bytes(65_536, TransferPolicy::FullLossless);
        let dsa_wan_64k = p.estimate_wire_bytes(65_536, TransferPolicy::AsymmetricWan);
        // 65536 * 12 * ((512/32)*17 + (128/32)*12) = 65536 * 12 * (272 + 48) = 251,658,240 B (240 MiB!)
        assert_eq!(dsa_wan_64k, 65_536 * 12 * 320);
        assert!(dsa_wan_64k < dsa_lossless_64k);
        // Raw BF16 DSA 64K = 65536 * 12 * 640 * 2 = 1,006,632,960 B (960 MiB) -> 4.00x reduction!
        let total_wan = estimate_hybrid_wire_bytes(65_536, TransferPolicy::AsymmetricWan);
        assert_eq!(total_wan, dsa_wan_64k + MISTRAL5_GDP_RECURRENT_BYTES);
    }
}
