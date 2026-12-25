import numpy as np

def golden(x, clamp_scale=16.0):
    xf = x.astype(np.float64)
    return (np.maximum(clamp_scale * np.tanh(xf / clamp_scale), 0.0) ** 2).astype(np.float32)

if __name__ == "__main__":
    y = golden(np.array([-5.0, 0.0, 8.0, 320.0], np.float32))
    assert y[0] == 0.0 and y[1] == 0.0 and np.isclose(y[3], 256.0)
    print("ClampedRelu2 golden OK")
