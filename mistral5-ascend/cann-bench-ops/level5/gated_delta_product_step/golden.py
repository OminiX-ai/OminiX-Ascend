import numpy as np

def golden(conv_qkv, qkv_gate_db, a_log, dt_bias, init_state, save_snaps=False, lower_bound=-20.0, q_scale=128.0**-0.5):
    T = conv_qkv.shape[0]
    H = a_log.shape[0]
    S = init_state.astype(np.float64).copy()
    out = np.zeros((T, H, 64), dtype=np.float64)
    snaps = np.zeros((T, H, 64, 128), dtype=np.float64) if save_snaps else None

    for t in range(T):
        q_all = conv_qkv[t, :128*H].astype(np.float64).reshape(H, 128)
        k_all = conv_qkv[t, 128*H:512*H].astype(np.float64).reshape(H, 3, 128)
        v_all = conv_qkv[t, 512*H:704*H].astype(np.float64).reshape(H, 3, 64)
        dec_raw = qkv_gate_db[t, 768*H:769*H].astype(np.float64)
        beta_raw = qkv_gate_db[t, 769*H:772*H].astype(np.float64).reshape(H, 3)

        for h in range(H):
            x = dec_raw[h] + float(dt_bias[h])
            sp = np.log1p(np.exp(x)) if x < 20.0 else x
            g = max(-np.exp(float(a_log[h])) * sp, lower_bound)
            S[h] *= np.exp(g)
            for j in range(3):
                k = k_all[h, j]
                k = k / np.sqrt(np.dot(k, k) + 1e-6)
                beta = 2.0 / (1.0 + np.exp(-beta_raw[h, j]))
                delta = v_all[h, j] - S[h] @ k
                S[h] += beta * np.outer(delta, k)
            q = q_all[h]
            q = q / np.sqrt(np.dot(q, q) + 1e-6)
            out[t, h] = q_scale * (S[h] @ q)
        if save_snaps:
            snaps[t] = S
    return out.astype(np.float32), (snaps if save_snaps else S).astype(np.float32)

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    H, T = 5, 4
    y, st = golden(
        rng.normal(0, 0.2, (T, 704*H)).astype(np.float32),
        rng.normal(0, 0.2, (T, 772*H)).astype(np.float32),
        rng.normal(0, 0.5, (H,)).astype(np.float32),
        rng.normal(0, 0.5, (H,)).astype(np.float32),
        np.zeros((H, 64, 128), dtype=np.float32),
        save_snaps=True,
    )
    assert y.shape == (T, H, 64) and st.shape == (T, H, 64, 128)
    print("GatedDeltaProductStep golden OK:", y.shape, st.shape)
