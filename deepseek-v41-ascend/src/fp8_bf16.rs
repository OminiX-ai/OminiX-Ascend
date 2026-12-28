//! Fused E4M3 / E8M0 decode, BF16 conversion and physical output layout.
use super::{
    e8m0_lut,
    fp8_loader::{self, Slice, Source},
    DType, DeviceCtx, StagingUploader, Tensor,
};
use crate::safetensors::{MmapShard, TensorMeta};
use anyhow::Result;

impl Source for MmapShard {
    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
    fn with_tensor<R>(
        &self,
        name: &str,
        f: impl FnOnce(&TensorMeta, &[u8]) -> Result<R>,
    ) -> Result<R> {
        let (meta, data) = self.get_bytes(name)?;
        f(meta, data)
    }
}

fn supported(n0: usize, n: usize, k0: usize, k: usize, group: usize) -> bool {
    n0 % 32 == 0
        && n != 0
        && n <= 32768
        && n % 32 == 0
        && k0 % 32 == 0
        && k != 0
        && k <= 16384
        && k % 256 == 0
        && (group == 0 || (group % 32 == 0 && n % group == 0))
}

pub(super) fn try_load(
    source: &impl Source,
    name: &str,
    rows: (usize, usize),
    cols: (usize, usize),
    group: usize,
    ctx: &DeviceCtx,
    st: &mut StagingUploader,
) -> Result<Option<Tensor>> {
    let Some(prefix) = name.strip_suffix(".weight") else {
        return Ok(None);
    };
    try_projections(source, &[prefix], rows, cols, group, ctx, st)
}

// Consecutive complete NZ tiles allow the three DSpark KV matrices
// or the two halves of gate/up to share one transfer and one launch.
pub(super) fn try_projections(
    source: &impl Source,
    prefixes: &[&str],
    rows: (usize, usize),
    cols: (usize, usize),
    group: usize,
    ctx: &DeviceCtx,
    st: &mut StagingUploader,
) -> Result<Option<Tensor>> {
    let (n_start, n) = rows;
    let (k_start, k) = cols;
    if prefixes.is_empty()
        || prefixes.len() > 3
        || !supported(n_start, n, k_start, k, group)
        || !source.contains(&format!("{}.scale", prefixes[0]))
    {
        return Ok(None);
    }
    let slice = Slice {
        prefixes,
        n_start,
        n,
        k_start,
        k,
    };
    let n = prefixes.len() * n;
    let Some(transfer) = slice.stage(source, st, Some(e8m0_lut()))? else {
        return Ok(None);
    };
    let out = if group == 0 {
        let Some(nz) = fp8_loader::output(ctx, n, k, DType::BF16)? else {
            return Ok(None);
        };
        nz
    } else {
        Tensor::empty(
            ctx.device_id,
            &[(n / group) as i64, k as i64, group as i64],
            DType::BF16,
        )?
    };
    transfer.enqueue(ctx, |dev, lut| {
        fp8_loader::launch(
            ctx,
            ctx.custom_aiv.fn_fp8_bf16,
            [
                dev,
                dev + (n * k) as u64,
                lut,
                out.buf.ptr as u64,
                n as u64,
                k as u64,
                group as u64,
            ],
        )
    })?;
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fp8_bf16_slice_requirements() {
        assert!(supported(0, 25600, 0, 6144, 0));
        assert!(supported(1024, 2048, 0, 4096, 1024));
        assert!(supported(0, 5120, 3072, 1024, 0));
        assert!(supported(0, 5120, 0, 15360, 0));
        assert!(!supported(16, 512, 0, 4096, 0));
        assert!(!supported(0, 511, 0, 4096, 0));
        assert!(!supported(0, 512, 0, 3968, 0));
        assert!(!supported(0, 512, 0, 4096, 192));
        assert!(!supported(0, 512, 0, 4096, 16));
    }
}
