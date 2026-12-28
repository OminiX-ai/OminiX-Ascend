//! Load several experts into one pinned slot and convert on the rank's stream.
//! The input bytes, weights followed by scales, retain the checkpoint order.
//! Slots are shared with dense uploads. A slot is recycled after both the DMA
//! transfer and the vector kernels that consume the staging buffer complete.
use super::{check_acl, DType, DeviceBuf, DeviceCtx, StagingUploader, Tensor};
use crate::cann::ffi::{aclrtLaunchKernelWithHostArgs, AclrtFuncHandle};
use anyhow::{ensure, Result};
use rayon::prelude::*;
use std::{ffi::c_void, ptr};

pub(super) fn order() -> Vec<u32> {
    // Byte offsets of the first of four adjacent rows for each pair of columns.
    (0..1024).map(|i| (i / 16 + i % 16 * 4 * 64) * 2).collect()
}

pub(super) fn push_pairs(table: &mut Vec<u32>, values: impl Iterator<Item = u16>) {
    let mut values = values;
    while let Some(lo) = values.next() {
        let hi = values.next().unwrap();
        table.push(u32::from(lo) | (u32::from(hi) << 16));
    }
}

#[repr(C)]
struct Args {
    packed: *mut c_void,
    scales: *mut c_void,
    table: *mut c_void,
    weights_out: *mut c_void,
    scales_out: *mut c_void,
    matrices: i64,
    n: i64,
    k: i64,
}

impl Args {
    fn enqueue(&mut self, ctx: &DeviceCtx, function: AclrtFuncHandle) -> Result<()> {
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    function,
                    48,
                    ctx.stream,
                    ptr::null_mut(),
                    self as *mut Self as *mut c_void,
                    std::mem::size_of::<Self>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(expert weights)",
        )
    }
}

pub(super) struct Projection {
    pub count: usize,
    pub n: usize,
    pub k: usize,
    /// The group-128 format transposes 16-bit scales separately. The group-32
    /// format needs its E8M0 scales in the MXFP4 group conversion itself.
    pub scale_kernel: Option<AclrtFuncHandle>,
}

impl Projection {
    pub fn load<F>(
        &self,
        staging: &mut StagingUploader,
        ctx: &DeviceCtx,
        fill: F,
    ) -> Result<(Tensor, Tensor)>
    where
        F: Fn(usize, &mut [u8], &mut [u8]) -> Result<()> + Sync,
    {
        let Self {
            count,
            n,
            k,
            scale_kernel,
        } = *self;
        let (group, scale_bytes, dtype) = if scale_kernel.is_some() {
            (128, 2, DType::F16)
        } else {
            (32, 1, DType::BF16)
        };
        ensure!(
            count > 0 && n > 0 && k > 0 && n % 64 == 0 && k % 128 == 0,
            "unsupported expert shape {count}x{n}x{k}"
        );
        ensure!(
            scale_kernel.is_none() || k % 2048 == 0,
            "unaligned group-128 scale rows"
        );
        let packed_bytes = n * k / 2;
        let groups = n * (k / group);
        // Source rows already run along K. Treating each 128-channel
        // panel as a matrix gives the existing packers the right stride,
        // without a second copy or an extra launch. Weight and scale
        // tensors have rank four only when the mixed consumer was loaded.
        let width = ctx.w4a16_panel(dtype, count, k, n);
        let panels = n / width;
        let shape = |rows: usize, channels: usize| {
            if panels == 1 {
                vec![count as i64, rows as i64, channels as i64]
            } else {
                vec![count as i64, panels as i64, rows as i64, channels as i64]
            }
        };
        let weights = Tensor::empty(ctx.device_id, &shape(k, width / 8), DType::I32)?;
        let scales = Tensor::empty(ctx.device_id, &shape(k / group, width), dtype)?;
        let bytes = packed_bytes + groups * scale_bytes;
        let batch = ((64 * 1024 * 1024) / bytes).max(1);
        if staging.pack_table.is_none() {
            let table = super::expert_table();
            let buf = DeviceBuf::alloc(ctx.device_id, table.len() * 4)?;
            buf.copy_from_host(&table)?;
            staging.pack_table = Some(buf);
        }
        let table = staging.pack_table.as_ref().unwrap().ptr;
        let queued = (|| -> Result<()> {
            for start in (0..count).step_by(batch) {
                let size = (count - start).min(batch);
                let slot = &mut staging.slots[staging.cur];
                staging.cur ^= 1;
                slot.sync_if_needed()?;
                let len = size * bytes;
                slot.ensure_pin(len)?;
                slot.ensure_dev(len)?;
                let input = &mut slot.pin_buf.as_mut_slice()[..len];
                let (q, s) = input.split_at_mut(size * packed_bytes);
                q.par_chunks_exact_mut(packed_bytes)
                    .zip(s.par_chunks_exact_mut(groups * scale_bytes))
                    .enumerate()
                    .try_for_each(|(i, (w, sc))| fill(start + i, w, sc))?;
                let device = &slot.dev_buf;
                let mut args = Args {
                    packed: device.ptr,
                    // Output slices own disjoint experts and end at or before count.
                    scales: unsafe { device.ptr.byte_add(size * packed_bytes) },
                    table,
                    weights_out: unsafe { weights.buf.ptr.byte_add(start * packed_bytes) },
                    scales_out: unsafe { scales.buf.ptr.byte_add(start * groups * 2) },
                    matrices: (size * panels) as i64,
                    n: width as i64,
                    k: k as i64,
                };
                device.copy_from_host_async(input, ctx.stream)?;
                args.enqueue(ctx, ctx.custom_aiv.fn_expert_pack)?;
                if let Some(function) = scale_kernel {
                    args.enqueue(ctx, function)?;
                }
                slot.mark_in_flight(ctx)?;
            }
            Ok(())
        })();
        if let Err(error) = queued {
            // A later fill, copy or launch can fail while an earlier batch
            // still references this projection. Keep both outputs live here.
            ctx.sync()?;
            return Err(error);
        }
        Ok((weights, scales))
    }
}
