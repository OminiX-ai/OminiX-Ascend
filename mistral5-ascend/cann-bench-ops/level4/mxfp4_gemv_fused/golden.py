import numpy as np

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float64)

def golden(x, w_u8, scale_u8, alpha=None, out_prev=None, mode=0, param=16.0):
    N, Kb = w_u8.shape
    w = np.empty((N, Kb * 2), dtype=np.float64)
    w[:, 0::2] = E2M1[w_u8 & 0x0F]
    w[:, 1::2] = E2M1[(w_u8 >> 4) & 0x0F]
    u32 = np.where(scale_u8 == 0, np.uint32(0x00400000), scale_u8.astype(np.uint32) << np.uint32(23))
    w *= np.repeat(u32.view(np.float32).astype(np.float64), 32, axis=1)
    y = x.astype(np.float64) @ w.T
    if mode == 1:
        y = np.maximum(param * np.tanh(y / param), 0.0) ** 2
    elif mode == 2:
        y = out_prev.astype(np.float64) + alpha[:, None].astype(np.float64) * y
    return y.astype(np.float32)

if __name__ == "__main__":
    y = golden(np.ones((2, 64), np.float32)*0.1, np.full((32, 32), 0x22, np.uint8), np.full((32, 2), 127, np.uint8), mode=1)
    assert y.shape == (2, 32)
    print("MxFp4GemvFused golden OK:", y.shape)
