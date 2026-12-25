import numpy as np

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)

def e8m0_to_f32(s_u8):
    u32 = np.where(s_u8 == 0, np.uint32(0x00400000), s_u8.astype(np.uint32) << np.uint32(23))
    return u32.view(np.float32)

def golden(w_u8, scale_u8):
    N, Kb = w_u8.shape
    K = Kb * 2
    lo = E2M1[w_u8 & 0x0F]
    hi = E2M1[(w_u8 >> 4) & 0x0F]
    vals = np.empty((N, K), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    sc = np.repeat(e8m0_to_f32(scale_u8), 32, axis=1)
    return vals * sc

if __name__ == "__main__":
    w = np.full((64, 48), 0x35, dtype=np.uint8)
    s = np.full((64, 3), 125, dtype=np.uint8)
    out = golden(w, s)
    assert out.shape == (64, 96)
    print("MxFp4DequantBf16 golden OK:", out.shape, out[0, :4])
