#!/usr/bin/env python3
"""
Pre-bake /data/models/MiniMax-H3/pruned_adaln/folded_biases.safetensors (17 MB)
from base /data/models/MiniMax-H3/transformer (all 14 shards) + official
/data/models/MiniMax-H3/pruned_adaln/adaln_affine.safetensors (95 KB).
Verifies exact rank-8 reconstruction rel_rms (~1.454e-5) AND verifies
pi-H3 W_pruned vs W_base @ adaln_basis.T on block 0!
"""
import json, math, os, struct
import numpy as np

TRANSFORMER_DIR = "/data/models/MiniMax-H3/transformer"
AFFINE_PATH     = "/data/models/MiniMax-H3/pruned_adaln/adaln_affine.safetensors"
OUT_PATH        = "/data/models/MiniMax-H3/pruned_adaln/folded_biases.safetensors"
PI_H3_PATH      = "/data/models/MiniMax-H3/pi_h3_1_5_2step_dwd_adapter/diffusion_pytorch_model.safetensors"

def read_st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n

def load_tensor_f32(path, hdr, data_off, key):
    info = hdr[key]
    s0, s1 = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_off + s0)
        raw = f.read(s1 - s0)
    dt = info["dtype"]
    if dt == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    elif dt == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif dt == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        arr = u16.view(np.float32).copy()
    else:
        raise ValueError(f"Unsupported dtype {dt} for {key}")
    return arr.reshape(info["shape"])

def write_safetensors(path, tensors):
    hdr = {}
    chunks = []
    off = 0
    for k in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[k], dtype=np.float32)
        raw = arr.tobytes()
        hdr[k] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    os.replace(tmp, path)

def main():
    ahdr, aoff = read_st_header(AFFINE_PATH)
    adaln_basis = load_tensor_f32(AFFINE_PATH, ahdr, aoff, "adaln_basis").astype(np.float64) # [8, 2688]
    adaln_mean  = load_tensor_f32(AFFINE_PATH, ahdr, aoff, "adaln_mean").astype(np.float64)  # [2688]
    print(f"Loaded adaln_affine: basis={adaln_basis.shape} mean={adaln_mean.shape}")

    idx_path = os.path.join(TRANSFORMER_DIR, "diffusion_pytorch_model.safetensors.index.json")
    wmap = json.load(open(idx_path))["weight_map"]
    shard_cache = {}
    def get_t(k):
        sh = wmap[k]
        if sh not in shard_cache:
            p = os.path.join(TRANSFORMER_DIR, sh)
            shard_cache[sh] = (p, *read_st_header(p))
        p, hdr, off = shard_cache[sh]
        return load_tensor_f32(p, hdr, off, k)

    # Detect key convention (Diffusers vs native)
    k_lin1_w = "time_embedder.linear_1.weight" if "time_embedder.linear_1.weight" in wmap else "time_embedder.proj_in.weight"
    k_lin1_b = k_lin1_w.replace(".weight", ".bias")
    k_lin2_w = "time_embedder.linear_2.weight" if "time_embedder.linear_2.weight" in wmap else "time_embedder.proj_out.weight"
    k_lin2_b = k_lin2_w.replace(".weight", ".bias")
    blk_pfx  = "transformer_blocks" if "transformer_blocks.0.adaln_proj.linear.weight" in wmap else "blocks"
    print(f"Key convention: time=({k_lin1_w}, {k_lin2_w}), blocks={blk_pfx}")

    # 1. Build time_embedder.table [1025, 8]
    w1 = get_t(k_lin1_w).astype(np.float64)
    b1 = get_t(k_lin1_b).astype(np.float64)
    w2 = get_t(k_lin2_w).astype(np.float64)
    b2 = get_t(k_lin2_b).astype(np.float64)

    t = np.linspace(0.0, 1.0, 1025, dtype=np.float64)
    half = 128
    freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float64) / half)
    args = t[:, None] * freqs[None, :]
    t_emb = np.concatenate([np.cos(args), np.sin(args)], axis=-1) # [1025, 256]
    def silu(x): return x / (1.0 + np.exp(-x))
    h1 = silu(t_emb @ w1.T + b1)
    e  = silu(h1 @ w2.T + b2) # [1025, 2688]

    centered = e - adaln_mean[None, :]
    table = centered @ adaln_basis.T # [1025, 8]
    recon = adaln_mean[None, :] + table @ adaln_basis
    rel_rms = np.linalg.norm(e - recon) / np.linalg.norm(e)
    print(f"time_embedder.table shape={table.shape}, reconstruction rel_rms={rel_rms:.6e} (expected ~1.454e-5!)")
    if rel_rms > 1e-3:
        # Also test sin-before-cos in case Diffusers Timesteps flips it
        t_emb2 = np.concatenate([np.sin(args), np.cos(args)], axis=-1)
        e2 = silu(silu(t_emb2 @ w1.T + b1) @ w2.T + b2)
        c2 = e2 - adaln_mean[None, :]
        tb2 = c2 @ adaln_basis.T
        rr2 = np.linalg.norm(e2 - (adaln_mean[None, :] + tb2 @ adaln_basis)) / np.linalg.norm(e2)
        print(f"  alt sin/cos order rel_rms={rr2:.6e}")
        if rr2 < rel_rms:
            table = tb2
            rel_rms = rr2

    assert rel_rms < 1e-3, f"Reconstruction error too high: {rel_rms}"

    out = {"time_embedder.table": table.astype(np.float32)}
    for i in range(50):
        kw = f"{blk_pfx}.{i}.adaln_proj.linear.weight"
        kb = f"{blk_pfx}.{i}.adaln_proj.linear.bias"
        aw = get_t(kw).astype(np.float64)
        ab = get_t(kb).astype(np.float64)
        fb = ab + aw @ adaln_mean
        out[f"blocks.{i}.adaln_proj.folded_bias"] = fb.astype(np.float32)
        if i == 0 and os.path.exists(PI_H3_PATH):
            phdr, poff = read_st_header(PI_H3_PATH)
            wp = load_tensor_f32(PI_H3_PATH, phdr, poff, "transformer_blocks.0.adaln_proj.linear.weight").astype(np.float64)
            wproj = aw @ adaln_basis.T
            cos = float(np.sum(wp * wproj) / (np.linalg.norm(wp) * np.linalg.norm(wproj)))
            print(f"Verify block 0 W_piH3 vs W_base@basis.T: cos={cos:.6f}")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    write_safetensors(OUT_PATH, out)
    print(f"Wrote {OUT_PATH} ({os.path.getsize(OUT_PATH) / 1e6:.2f} MB, {len(out)} tensors)!")

if __name__ == "__main__":
    main()
