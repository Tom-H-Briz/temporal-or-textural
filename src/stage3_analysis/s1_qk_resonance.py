"""01/12/26: weights-only QK resonance (He et al. 2024 Eq 8; umt_qk_resonance's projection and per-head z vs 200k random
pairs) of each backbone's L5 s1_10 arm vs its mass-matched control, in block 6 (reads the L5 SAE). Per head: self z (a
latent's query seeking its own key: "same position" for a position-locked latent), within-set z, and the dictionary
latents whose query seeks a set member above the random-pair 99.9th percentile of |z|, with their PE spectrum segment.
Usage: MODEL=vm|umt|tf uv run python src/stage3_analysis/s1_qk_resonance.py -> outputs/analysis/s1_qk_resonance/{m}_*.csv
TimeSformer (MODEL=tf): divided space-time attention, so ATTN=temporal|spatial (default temporal) picks which of
block 6's two attention modules the QK projections are read from; its qkv key bias is nonzero but
left out (softmax-invariant, see umt_qk_resonance.project); the query bias enters the default pull."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/stage3_analysis"))
import umt_qk_resonance as qkr
M = os.environ.get("MODEL", "vm")
ATTN = os.environ.get("ATTN", "temporal")                    # tf only: temporal | spatial (tf attention is factorised)
assert M in ("vm", "umt", "tf") and (ATTN in ("temporal", "spatial")) and (M == "tf" or ATTN == "temporal")
CFG = {"sae_layer": 5, "attn_block": 6, "n_heads": 12, "n_null": 200_000, "seed": 0, "pct": 99.9, "arms": ("s1_10", "s1_10_ctrl"),
       "sae_path": ROOT / {"vm": "outputs/sae/sae_vmae_ssv2_k64_x8_l5_job7ep_best.pt",
                           "umt": "outputs/sae/sae_umt_ssv2_k64_x8_l5_job7ep_best.pt",
                           "tf": "outputs/sae/sae_tf_k64_x8_l5_job5_best.pt"}[M],   # tf: job label = layer, no ssv2 infix
       "sets": ROOT / f"src/stage3_analysis/{M}_clock_downstream_sets.json", "spec": ROOT / "outputs/analysis/pe_spectrum/spectrum.parquet",
       "hf_checkpoint": "MCG-NJU/videomae-base-finetuned-ssv2", "hf_repo": "OpenGVLab/UMT",
       "hf_file": "multi_modality/ret_ssv2_tpl_b16_25m.pth", "tf_checkpoint": "facebook/timesformer-base-finetuned-ssv2",
       "out": ROOT / "outputs/analysis/s1_qk_resonance"}


def load_block_tf(cfg):
    """Block attn_block's temporal or spatial attention (ATTN): LayerNorm (gamma, beta), W_Q, W_K from the fused qkv,
    and the q / k biases (both nonzero for TimeSformer, unlike VM / UMT). Temporal attention has no CLS; CLS never
    enters this weights-only method anyway (the resonance matrix is over feature pairs, not tokens)."""
    from transformers import TimesformerForVideoClassification
    b = TimesformerForVideoClassification.from_pretrained(cfg["tf_checkpoint"]).timesformer.encoder.layer[cfg["attn_block"]]
    a = (b.temporal_attention if ATTN == "temporal" else b.attention).attention
    ln = b.temporal_layernorm if ATTN == "temporal" else b.layernorm_before
    assert a.qkv.bias is not None
    W = a.qkv.weight.detach().float(); D = W.shape[1]
    f = lambda t: t.detach().float()
    assert a.qkv.weight.shape == (3 * D, D) and D % cfg["n_heads"] == 0   # fused qkv (768 -> 3*768), heads divide D
    return {"gamma": f(ln.weight), "beta": f(ln.bias), "Wq": W[:D], "Wk": W[D:2 * D],
            "bq": f(a.qkv.bias[:D]), "bk": f(a.qkv.bias[D:2 * D])}


def z_matrix(cfg):
    """zh(h) -> (F, F) z-scored S^h[f, g] = q_f . k_g (one head at a time: all heads at once is ~1.8 GB), plus the
    per-head random-pair |z| threshold."""
    blk = __import__("vm_qk_resonance").load_block(cfg) if M == "vm" else (load_block_tf(cfg) if M == "tf" else qkr.load_block(cfg))
    q, k, _ = qkr.project(cfg, qkr.load_decoder(cfg), blk)
    mu, sd = qkr.null_stats(cfg, q, k)
    zh = lambda h: ((q[:, h] @ k[:, h].T - mu[h]) / sd[h]).numpy()
    g = torch.Generator().manual_seed(cfg["seed"] + 1); n = len(q)
    i, j = torch.randint(n, (cfg["n_null"],), generator=g), torch.randint(n, (cfg["n_null"],), generator=g)
    zr = ((q[i] * k[j]).sum(-1) - mu) / sd                                       # (n_null, H) random pairs
    return zh, np.percentile(zr.abs().numpy(), cfg["pct"], axis=0)               # (H,) random-pair |z| cut


def set_rows(z, thr, name, fs, seg):
    """Per head: median / max self z, median within-set z (off-diagonal), and the dictionary latents seeking the set
    (query f, key in set, z > thr) - count, and share of those seekers in s1 / s1+s2 / s5 / outside C75."""
    rows, fs = [], np.asarray(fs)
    for h in range(len(thr)):
        Z = z(h); self_z = Z[fs, fs]; sub = Z[np.ix_(fs, fs)]; off = sub[~np.eye(len(fs), dtype=bool)]
        seek = np.where((Z[:, fs] > thr[h]).any(1))[0]; seek = seek[~np.isin(seek, fs)]
        sg = pd.Series(seg.reindex(seek).fillna("none").values)
        rows.append(dict(arm=name, head=h, n=len(fs), self_med=np.median(self_z), self_max=self_z.max(),
                         within_med=np.median(off), n_seekers=len(seek), seek_s1=(sg == "s1").mean() if len(sg) else np.nan,
                         seek_s12=sg.isin(["s1", "s2"]).mean() if len(sg) else np.nan,
                         seek_s5=(sg == "s5").mean() if len(sg) else np.nan, seek_noC75=(sg == "none").mean() if len(sg) else np.nan))
    return rows


def main(cfg):
    sets = json.load(open(cfg["sets"]))["5"]
    seg = pd.read_parquet(cfg["spec"]).query("model == @M and L == 5").set_index("latent").seg
    z, thr = z_matrix(cfg)
    t = pd.DataFrame([r for a in cfg["arms"] for r in set_rows(z, thr, a, sets[a], seg)])
    tag = M if M != "tf" else f"{M}_{ATTN}"                      # tf: temporal / spatial runs must not collide
    cfg["out"].mkdir(parents=True, exist_ok=True); t.to_csv(cfg["out"] / f"{tag}_by_head.csv", index=False)
    print(f"{tag}: random-pair {cfg['pct']}th pct |z| per head {np.round(thr, 1).tolist()}")
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main(CFG)
