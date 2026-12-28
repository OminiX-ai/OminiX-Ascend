//! Upload block-scaled FP8 rows, apply the decoder's per-output INT8 rule
//! and pack the transpose directly into the CANN INT8 matrix layout.
use super::{
    check_acl, check_aclnn, fp8_e4m3_lut, DType, DeviceBuf, DeviceCtx, SafeTensorsStore,
    StagingUploader, Tensor, W8A8Linear,
};
use crate::cann::ffi::{
    aclnnNpuFormatCastCalculateSizeAndFormat, aclrtLaunchKernelWithHostArgs, AclrtFuncHandle,
    ACL_FORMAT_FRACTAL_NZ,
};
use anyhow::{ensure, Result};
use rayon::prelude::*;
use std::{ffi::c_void, ptr};

pub(super) struct Slice<'a> {
    pub prefixes: &'a [&'a str],
    pub n_start: usize,
    pub n: usize,
    pub k_start: usize,
    pub k: usize,
}

fn supported(n: usize, k: usize) -> bool {
    n > 0 && n <= 65536 && n % 32 == 0 && k > 0 && k <= 6144 && k % 128 == 0
}

// Build the view from CANN's actual descriptor instead of assuming a
// layout for a different accelerator or generation of the toolkit.
pub(super) fn output(ctx: &DeviceCtx, n: usize, k: usize, dtype: DType) -> Result<Option<Tensor>> {
    let tile = if dtype == DType::I8 { 32 } else { 16 };
    let mut w = Tensor::empty(ctx.device_id, &[k as i64, n as i64], dtype)?;
    let mut ptr = ptr::null_mut();
    let mut len = 0;
    let mut format = ACL_FORMAT_FRACTAL_NZ;
    {
        let desc = w.to_acl()?;
        check_aclnn(
            unsafe {
                aclnnNpuFormatCastCalculateSizeAndFormat(
                    desc.0,
                    ACL_FORMAT_FRACTAL_NZ,
                    dtype.to_acl(),
                    &mut ptr,
                    &mut len,
                    &mut format,
                )
            },
            "FP8 target format",
        )?;
    }
    ensure!(!ptr.is_null(), "missing FP8 target layout");
    let shape = unsafe {
        let v = std::slice::from_raw_parts(ptr, len as usize).to_vec();
        libc::free(ptr.cast());
        v
    };
    if format != ACL_FORMAT_FRACTAL_NZ
        || shape != [(n / tile) as i64, (k / 16) as i64, 16, tile as i64]
    {
        return Ok(None);
    }
    w.storage_shape = shape;
    w.format = format;
    Ok(Some(w))
}

pub(super) fn launch<const N: usize>(
    ctx: &DeviceCtx,
    f: AclrtFuncHandle,
    mut args: [u64; N],
) -> Result<()> {
    check_acl(
        unsafe {
            aclrtLaunchKernelWithHostArgs(
                f,
                48,
                ctx.stream,
                ptr::null_mut(),
                args.as_mut_ptr().cast::<c_void>(),
                std::mem::size_of_val(&args),
                ptr::null_mut(),
                0,
            )
        },
        "aclrtLaunchKernelWithHostArgs(FP8 weight)",
    )
}

fn table(ctx: &DeviceCtx) -> Result<DeviceBuf> {
    let data = fp8_e4m3_lut();
    let buf = DeviceBuf::alloc(ctx.device_id, std::mem::size_of_val(data))?;
    buf.copy_from_host(data)?;
    Ok(buf)
}

// Some DeepSeek projections live next to a large memory-mapped embedding.
// Read through the existing shard when one is available.
pub(super) trait Source {
    fn contains(&self, name: &str) -> bool;
    fn with_tensor<R>(
        &self,
        name: &str,
        f: impl FnOnce(&crate::safetensors::TensorMeta, &[u8]) -> Result<R>,
    ) -> Result<R>;
}

impl Source for SafeTensorsStore {
    fn contains(&self, name: &str) -> bool {
        SafeTensorsStore::contains(self, name)
    }
    fn with_tensor<R>(
        &self,
        name: &str,
        f: impl FnOnce(&crate::safetensors::TensorMeta, &[u8]) -> Result<R>,
    ) -> Result<R> {
        SafeTensorsStore::with_tensor(self, name, f)
    }
}

/// Borrow the staging pair until its active slot has been submitted.
pub(super) struct Upload<'s> {
    st: &'s mut StagingUploader,
    len: usize,
    step: usize,
}
impl Upload<'_> {
    pub(super) fn enqueue(
        self,
        ctx: &DeviceCtx,
        run: impl FnOnce(u64, u64) -> Result<()>,
    ) -> Result<()> {
        let Self { st, len, .. } = self;
        if st.fp8_table.is_none() {
            st.fp8_table = Some(table(ctx)?);
        }
        let lut = st.fp8_table.as_ref().unwrap().ptr as u64;
        let slot = &mut st.slots[st.cur];
        let dev = slot.dev_buf.ptr as u64;
        let queued = (|| -> Result<()> {
            slot.dev_buf
                .copy_from_host_async(&slot.pin_buf.as_slice()[..len], ctx.stream)?;
            run(dev, lut)?;
            slot.mark_in_flight(ctx)
        })();
        if let Err(error) = queued {
            ctx.sync()?;
            return Err(error);
        }
        st.cur ^= 1;
        Ok(())
    }
}

impl Slice<'_> {
    pub(super) fn stage<'s>(
        &self,
        store: &impl Source,
        st: &'s mut StagingUploader,
        e8m0: Option<&[f32; 256]>,
    ) -> Result<Option<Upload<'s>>> {
        let Self {
            prefixes,
            n_start,
            n,
            k_start,
            k,
        } = *self;
        if prefixes.is_empty() || prefixes.len() > 3 {
            return Ok(None);
        }
        let (group, suffix, dtype) = if e8m0.is_some() {
            (32, "scale", "F8_E8M0")
        } else {
            (128, "weight_scale", "F32")
        };
        if k_start % group != 0 {
            return Ok(None);
        }
        let offset = n_start % group;
        let rows = (n + offset).div_ceil(group);
        let cols = k / group;
        let pitch = cols.next_multiple_of(8);
        let count = prefixes.len();
        let m = n * count;
        let bytes = m * k;
        let step = rows * pitch * 4;
        let len = bytes + step * count;
        // Includes DeepSeek's 25,600 x 6,144 Engram projection.
        if len > 160 * 1024 * 1024 {
            return Ok(None);
        }
        let slot = &mut st.slots[st.cur];
        slot.sync_if_needed()?;
        slot.ensure_pin(len)?;
        slot.ensure_dev(len)?;
        let input = &mut slot.pin_buf.as_mut_slice()[..len];
        let (weights, scales) = input.split_at_mut(bytes);
        for (i, prefix) in prefixes.iter().enumerate() {
            let w = format!("{prefix}.weight");
            let s = format!("{prefix}.{suffix}");
            if !store.contains(&s) {
                return Ok(None);
            }
            let Some((nr, nc)) = store.with_tensor(&w, |meta, x| {
                if meta.dtype != "F8_E4M3" || meta.shape.len() != 2 {
                    return Ok(None);
                }
                let (nr, nc) = (meta.shape[0], meta.shape[1]);
                ensure!(
                    n_start <= nr
                        && n <= nr - n_start
                        && k_start <= nc
                        && k <= nc - k_start
                        && nr.checked_mul(nc) == Some(x.len()),
                    "invalid FP8 slice {w}"
                );
                let dst = &mut weights[i * n * k..(i + 1) * n * k];
                if nc == k {
                    dst.copy_from_slice(&x[n_start * k..(n_start + n) * k]);
                } else {
                    dst.par_chunks_exact_mut(k)
                        .enumerate()
                        .for_each(|(j, row)| {
                            let start = (j + n_start) * nc + k_start;
                            row.copy_from_slice(&x[start..start + k]);
                        });
                }
                Ok(Some((nr, nc)))
            })?
            else {
                return Ok(None);
            };
            let dst = &mut scales[i * step..(i + 1) * step];
            dst.fill(0);
            if !store.with_tensor(&s, |meta, x| {
                if meta.dtype != dtype || meta.shape != [nr.div_ceil(group), nc.div_ceil(group)] {
                    return Ok(false);
                }
                let span = meta.shape[1];
                let unit = if e8m0.is_some() { 1 } else { 4 };
                ensure!(
                    meta.shape[0]
                        .checked_mul(span)
                        .and_then(|v| v.checked_mul(unit))
                        == Some(x.len()),
                    "invalid scales {s}"
                );
                for r in 0..rows {
                    let at = (r + n_start / group) * span + k_start / group;
                    for c in 0..cols {
                        let value = match e8m0 {
                            Some(lut) => lut[x[at + c] as usize],
                            None => f32::from_le_bytes(
                                x[4 * (at + c)..4 * (at + c + 1)].try_into().unwrap(),
                            ),
                        };
                        // Leave unusual scales and subnormal arithmetic to the host.
                        if value != 0.0 && !(1e-25..=1e25).contains(&value) {
                            return Ok(false);
                        }
                        let d = 4 * (r * pitch + c);
                        dst[d..d + 4].copy_from_slice(&value.to_le_bytes());
                    }
                }
                Ok(true)
            })? {
                return Ok(None);
            }
        }
        Ok(Some(Upload { st, len, step }))
    }

    pub fn try_load(
        &self,
        store: &SafeTensorsStore,
        ctx: &DeviceCtx,
        st: &mut StagingUploader,
        e8m0: Option<&[f32; 256]>,
    ) -> Result<Option<W8A8Linear>> {
        let Self {
            prefixes,
            n_start,
            n,
            k,
            ..
        } = *self;
        if prefixes.len() > 2 || !supported(n, k) {
            return Ok(None);
        }
        let Some(transfer) = self.stage(store, st, e8m0)? else {
            return Ok(None);
        };
        let group = if e8m0.is_some() { 32 } else { 128 };
        let offset = n_start % group;
        let m = prefixes.len() * n;
        let bytes = m * k;
        let step = transfer.step;
        let count = prefixes.len();
        let Some(weight_nz) = output(ctx, m, k, DType::I8)? else {
            return Ok(None);
        };
        let weight_scale = Tensor::empty(ctx.device_id, &[m as i64], DType::F32)?;
        transfer.enqueue(ctx, |dev, lut| {
            for i in 0..count {
                let start = dev + (i * n * k) as u64;
                let mul = dev + (bytes + i * step) as u64;
                let sc = weight_scale.buf.ptr as u64 + (4 * i * n) as u64;
                launch(
                    ctx,
                    ctx.custom_aiv.fn_fp8_to_i8,
                    [
                        start,
                        mul,
                        lut,
                        sc,
                        n as u64,
                        k as u64,
                        group as u64,
                        offset as u64,
                    ],
                )?;
            }
            launch(
                ctx,
                ctx.custom_aiv.fn_fp8_pack_nz,
                [dev, weight_nz.buf.ptr as u64, m as u64, k as u64],
            )?;
            Ok(())
        })?;
        Ok(Some(W8A8Linear {
            weight_nz,
            weight_scale,
        }))
    }
}

/// Copy a vocabulary stripe to an idle pinned slot. Split larger
/// copies across the existing Rayon pool shared by all local ranks.
pub(super) fn stage_bf16(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    const CHUNK: usize = 512 * 1024;
    if src.len() < 4 * 1024 * 1024 {
        dst.copy_from_slice(src);
    } else {
        dst.par_chunks_mut(CHUNK)
            .zip(src.par_chunks(CHUNK))
            .for_each(|(a, b)| a.copy_from_slice(b));
    }
}

/// Upload contiguous BF16 weights in whole NZ tiles. The head and the
/// markov head can be hundreds of MiB each. Never size an upload slot
/// for the whole matrix.
pub(super) fn transpose_bf16(
    ctx: &DeviceCtx,
    st: &mut StagingUploader,
    raw: &[u8],
    n: usize,
    k: usize,
) -> Result<Option<Tensor>> {
    if n == 0 || n % 16 != 0 || k == 0 || k % 16 != 0 || k > 16384 {
        return Ok(None);
    }
    ensure!(
        n.checked_mul(k * 2) == Some(raw.len()),
        "invalid BF16 projection"
    );
    let Some(out) = output(ctx, n, k, DType::BF16)? else {
        return Ok(None);
    };
    let rows = (32 * 1024 * 1024 / (k * 2)) & !15;
    for (i, part) in raw.chunks(rows * k * 2).enumerate() {
        let len = part.len();
        let tile_n = len / (k * 2);
        let slot = &mut st.slots[st.cur];
        slot.sync_if_needed()?;
        slot.ensure_pin(len)?;
        slot.ensure_dev(len)?;
        stage_bf16(&mut slot.pin_buf.as_mut_slice()[..len], part);
        let begin = out.buf.ptr as u64 + (i * rows * k * 2) as u64;
        let job = Upload { st, len, step: 0 };
        job.enqueue(ctx, |dev, _| {
            launch(
                ctx,
                ctx.custom_aiv.fn_bf16_pack_nz,
                [dev, begin, tile_n as u64, k as u64],
            )
        })?;
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn weight_tile_limits() {
        for (n, k) in [(32, 128), (576, 6144), (5120, 2304), (2048, 6144)] {
            assert!(supported(n, k));
        }
        for (n, k) in [
            (0, 128),
            (32, 0),
            (63, 128),
            (96, 641),
            (32, 6272),
            (65568, 128),
        ] {
            assert!(!supported(n, k));
        }
    }
}
