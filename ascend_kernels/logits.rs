//! Host conversion for logits already rounded to BF16 by the LM head.

/// Match the dav-c220-vec BF16 -> FP32 Cast instruction. The bit shift is
/// exact for finite values and infinities. AIV maps all NaNs to one value.
#[inline]
pub(super) fn widen(bits: u16) -> f32 {
    f32::from_bits(if bits & 0x7fff > 0x7f80 {
        0x7fff_ffff
    } else {
        (bits as u32) << 16
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn matches_device_widening_for_all_bit_patterns() {
        for bits in 0..=u16::MAX {
            let x = f32::from_bits((bits as u32) << 16);
            let expected = if x.is_nan() { 0x7fff_ffff } else { x.to_bits() };
            assert_eq!(super::widen(bits).to_bits(), expected, "{bits:#06x}");
        }
    }
}
