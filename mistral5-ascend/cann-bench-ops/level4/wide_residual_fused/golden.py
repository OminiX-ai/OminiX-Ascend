import numpy as np

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)

def rms_norm(x, w, eps=1e-5):
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * inv * w

def golden(streams, u, extra, w_logit, r_logit, rl1, g1, rl2=None, g2=None, max_forget=0.1, eps=1e-5):
    s = streams.astype(np.float64).copy()
    if u is not None:
        upd = u.astype(np.float64) + (extra.astype(np.float64) if extra is not None else 0.0)
        ww = softmax(w_logit.astype(np.float64))
        ret = 1.0 - max_forget / (1.0 + np.exp(-r_logit.astype(np.float64)))
        for i in range(3):
            s[:, i, :] = ret[i] * s[:, i, :] + ww[i] * upd
    r1 = softmax(rl1.astype(np.float64))
    h1 = sum(r1[i] * s[:, i, :] for i in range(3))
    o1 = rms_norm(h1, g1.astype(np.float64), eps)
    o2 = None
    if rl2 is not None and g2 is not None:
        r2 = softmax(rl2.astype(np.float64))
        h2 = sum(r2[i] * s[:, i, :] for i in range(3))
        o2 = rms_norm(h2, g2.astype(np.float64), eps)
    return s.astype(np.float32), o1.astype(np.float32), (o2.astype(np.float32) if o2 is not None else None)

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    s, o1, o2 = golden(rng.normal(0, 1, (2, 3, 64)), rng.normal(0, 1, (2, 64)), rng.normal(0, 1, (2, 64)),
                       np.zeros(3), np.zeros(3), np.zeros(3), np.ones(64), np.zeros(3), np.ones(64))
    assert s.shape == (2, 3, 64) and o1.shape == (2, 64) and o2.shape == (2, 64)
    print("WideResidualFused golden OK")
