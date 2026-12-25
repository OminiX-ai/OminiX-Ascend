import numpy as np

def golden(q, keys, w, p0=0):
    T = q.shape[0]
    N = keys.shape[0]
    dots = np.einsum("thd,nd->thn", q.astype(np.float64), keys.astype(np.float64))
    relu = np.maximum(dots, 0.0)
    sc = np.einsum("thn,th->tn", relu, w.astype(np.float64) * (1.0 / 32.0))
    for t in range(T):
        sc[t, p0 + t + 1:] = -np.inf
    return sc.astype(np.float32)

if __name__ == "__main__":
    rng = np.random.default_rng(2)
    s = golden(rng.normal(0, 0.3, (2, 8, 128)), rng.normal(0, 0.3, (16, 128)), rng.normal(0, 0.3, (2, 8)), p0=14)
    assert np.isneginf(s[0, 15]) and np.isfinite(s[1, 15])
    print("DsaLightningIndexerScores golden OK")
