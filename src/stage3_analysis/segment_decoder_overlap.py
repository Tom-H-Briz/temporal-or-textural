"""11/12/26: are mid-spectrum (s2-s4) latents split-off pieces of s1 timing latents? Per model x layer, for every C75
latent: its largest decoder cosine with any s1 latent (s1 latents: with any OTHER s1 latent). Reference: the same
statistic against each other segment (all five are equal-sized, so set size is matched). Splitting predicts
s2-s4 latents sit closer to s1 than to s5, and closer to s1 than s5 latents do. CPU, local, weights only.
Usage: uv run python src/stage3_analysis/segment_decoder_overlap.py"""
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[2]
CFG = {"spectrum": ROOT / "outputs/analysis/pe_spectrum/spectrum.parquet",
       "ckpt": {"umt": "sae_umt_ssv2_k64_x8_l{L}_job7ep_best.pt", "vm": "sae_vmae_ssv2_k64_x8_l{L}_job7ep_best.pt",
                "tf": "sae_tf_k64_x8_l{L}_job{L}_best.pt"},
       "sae_dir": ROOT / "outputs/sae", "segs": ("s1", "s2", "s3", "s4", "s5"),
       "out": ROOT / "outputs/analysis/segment_decoder_overlap"}


def unit_dictionary(m, L, cfg):
    """(n_latents, d) decoder rows, unit length."""
    sd = torch.load(cfg["sae_dir"] / cfg["ckpt"][m].format(L=L), map_location="cpu", weights_only=True)
    W = sd["sae_state_dict"]["dictionary._weights"].float()
    return torch.nn.functional.normalize(W, dim=1).numpy()


def max_cos_to(D, rows, ref):
    """For each latent in rows: largest cosine with any latent in ref, itself excluded."""
    C = D[rows] @ D[ref].T
    C[np.asarray(rows)[:, None] == np.asarray(ref)[None, :]] = -np.inf
    return C.max(1)


def layer_rows(m, L, sp, cfg):
    """Per C75 latent: largest decoder cosine with each segment (segments are equal-sized, so matched)."""
    D, g = unit_dictionary(m, L, cfg), sp[(sp.model == m) & (sp.L == L)]
    rows = g.latent.to_numpy()
    out = pd.DataFrame({"model": m, "L": L, "latent": rows, "seg": g.seg.to_numpy(), "ap": g.ap.to_numpy()})
    for seg in cfg["segs"]:
        out[f"to_{seg}"] = max_cos_to(D, rows, g[g.seg == seg].latent.to_numpy())
    return out


def main(cfg):
    cfg["out"].mkdir(exist_ok=True)
    sp = pd.read_parquet(cfg["spectrum"])
    d = pd.concat([layer_rows(m, L, sp, cfg) for m in cfg["ckpt"] for L in (5, 7, 9)])
    d.to_parquet(cfg["out"] / "per_latent.parquet", index=False)
    cols = [f"to_{s}" for s in cfg["segs"]]
    med = d.groupby(["model", "L", "seg"])[cols].median().round(3)
    med.to_csv(cfg["out"] / "median_max_cos.csv"); print("median over latents of max decoder cos\n", med.to_string())


if __name__ == "__main__":
    main(CFG)
