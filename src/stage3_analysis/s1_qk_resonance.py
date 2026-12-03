"""01/12/26: weights-only QK resonance (He et al. 2024 Eq 8; umt_qk_resonance's projection and per-head z vs 200k random
pairs) of each backbone's L5 s1_10 arm vs its mass-matched control, in block 6 (reads the L5 SAE). Per head: self z (a
latent's query seeking its own key: "same position" for a position-locked latent), within-set z, and the dictionary
latents whose query seeks a set member above the random-pair 99.9th percentile of |z|, with their PE spectrum segment.
Usage: MODEL=vm|umt uv run python src/stage3_analysis/s1_qk_resonance.py -> outputs/analysis/s1_qk_resonance/{m}_*.csv"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/stage3_analysis"))
import umt_qk_resonance as qkr
M = os.environ.get("MODEL", "vm")
CFG = {"sae_layer": 5, "attn_block": 6, "n_heads": 12, "n_null": 200_000, "seed": 0, "pct": 99.9, "arms": ("s1_10", "s1_10_ctrl"),
       "sae_path": ROOT / f"outputs/sae/sae_{'vmae' if M == 'vm' else 'umt'}_ssv2_k64_x8_l5_job7ep_best.pt",
       "sets": ROOT / f"src/stage3_analysis/{M}_clock_downstream_sets.json", "spec": ROOT / "outputs/analysis/pe_spectrum/spectrum.parquet",
       "hf_checkpoint": "MCG-NJU/videomae-base-finetuned-ssv2", "hf_repo": "OpenGVLab/UMT",
       "hf_file": "multi_modality/ret_ssv2_tpl_b16_25m.pth", "out": ROOT / "outputs/analysis/s1_qk_resonance"}


def z_matrix(cfg):
    """zh(h) -> (F, F) z-scored S^h[f, g] = q_f . k_g (one head at a time: all heads at once is ~1.8 GB), plus the
    per-head random-pair |z| threshold."""
    blk = __import__("vm_qk_resonance").load_block(cfg) if M == "vm" else qkr.load_block(cfg)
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
    cfg["out"].mkdir(parents=True, exist_ok=True); t.to_csv(cfg["out"] / f"{M}_by_head.csv", index=False)
    print(f"{M}: random-pair {cfg['pct']}th pct |z| per head {np.round(thr, 1).tolist()}")
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main(CFG)
