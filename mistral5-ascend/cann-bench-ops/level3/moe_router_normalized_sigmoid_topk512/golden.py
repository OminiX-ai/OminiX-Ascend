import numpy as np

def golden(logits, biases, bias_on_logits=True, routed_scale=3.16):
    l = logits.astype(np.float64)
    b = biases.astype(np.float64)
    scores = 1.0 / (1.0 + np.exp(-l))
    keys = (l + b) if bias_on_logits else (scores + b)
    ids = np.argsort(-keys, axis=-1)[:, :10].astype(np.int32)
    sel = np.take_along_axis(scores, ids, axis=-1)
    w = (routed_scale * sel / np.sum(sel, axis=-1, keepdims=True)).astype(np.float32)
    return ids, w

if __name__ == "__main__":
    rng = np.random.default_rng(3)
    ids, w = golden(rng.normal(0, 1, (4, 512)), rng.normal(0, 0.1, (512,)))
    assert ids.shape == (4, 10) and np.allclose(w.sum(-1), 3.16, atol=1e-5)
    print("MoeRouterNormalizedSigmoidTopK512 golden OK")
