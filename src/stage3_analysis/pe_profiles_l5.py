"""04/12/26: L5 clip-mean position profiles, real vs PE frozen at each latent's worst position (the spectrum's size),
for #4775's non-spike PE inputs and spikes (VM) beside UMT / TF PE-sensitive (s1) latents. Findings 261204 §6.
Profiles / real clip mean, all 696 clips.  Out: outputs/analysis/timing_arms/pe_profiles_L5.{npz,png}.
Usage: uv run python src/stage3_analysis/pe_profiles_l5.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "stage3_analysis")]
from pe_spectrum import load_cond, CFG as SPEC

A = ROOT / "outputs/analysis"
CFG = dict(spectrum=A / "pe_spectrum/spectrum.parquet", out=A / "timing_arms/pe_profiles_L5", r_floor=1e-3,
           vm_fixed=[1552, 702, 4339, 3486, 5004, 917], umt_fixed=[3453, 5872], n_top=6,
           colors=dict(R="#257de0", F="#f47230"),
           rows=[("VideoMAE: #4775's non-spike PE inputs (+ #2319)", "vm", [1552, 702, 4339, 3486, 2319]),
                 ("VideoMAE: position-locked spikes in #4775's inputs", "vm", [5004, 917]),
                 ("UMT: PE-sensitive (s1) — clock ramps + top AP", "umt", [3453, 5872, 531, 5216, 5736, 5422]),
                 ("TimeSformer: PE-sensitive (s1), top AP", "tf", [4472, 2213, 2265, 4631, 5096, 437])])


def picks():
    """{model: latents}: VM = #4775's PE inputs + top-AP s1; UMT = clock ramps #3453 / #5872 + top-AP s1; TF = top-AP s1."""
    S = pd.read_parquet(CFG["spectrum"]).query("L == 5 and seg == 's1'")
    top = lambda m, n, skip: S[(S.model == m) & ~S.latent.isin(skip)].nlargest(n, "ap").latent.tolist()
    return {"vm": CFG["vm_fixed"] + top("vm", CFG["n_top"], CFG["vm_fixed"]),
            "umt": CFG["umt_fixed"] + top("umt", CFG["n_top"], CFG["umt_fixed"]), "tf": top("tf", CFG["n_top"] + 2, [])}


def profiles(m, lat):
    """(positions, latents) real and worst-k frozen clip-mean profiles, both / the real clip mean."""
    ids, R, base = load_cond(m, 5, None); Rp = R[:, :, lat].mean(0); del R
    best, Fp = np.zeros(len(lat)), np.zeros_like(Rp)
    for k in range(SPEC["n_k"][m]):
        i, F, lay = load_cond(m, 5, k); f = F[[i.index(c) for c in ids if c in i]][:, :, lat].mean(0); del F
        w = np.abs(np.log2(np.clip(f.sum(0) / Rp.sum(0), CFG["r_floor"], None)) - np.log2(lay / base))
        upd = w > best; best[upd] = w[upd]; Fp[:, upd] = f[:, upd]
    mu = Rp.mean(0)
    return Rp / mu, Fp / mu


def panel(a, x, r, fz, name, ymax):
    """One latent: real and frozen profile, shared y within its row."""
    for y, k, lab in ((r, "R", "real"), (fz, "F", "PE frozen (worst position)")):
        a.plot(x, y, color=CFG["colors"][k], lw=2, marker="o", ms=3, label=lab)
    a.set_ylim(0, ymax); a.set_xticks(x[::2] if len(x) > 8 else x)
    a.text(0.03, 0.92, f"#{name}", transform=a.transAxes, fontsize=10)
    a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=8, colors="#555"); a.grid(axis="y", color="#eee")


def plot(z):
    """Small multiples: one row per CFG row, up to 6 latents each."""
    fig, ax = plt.subplots(len(CFG["rows"]), 6, figsize=(16, 10.5), constrained_layout=True)
    for i, (title, m, lats) in enumerate(CFG["rows"]):
        L = list(z[f"{m}_lat"]); R, F = z[f"{m}_R"], z[f"{m}_F"]
        ymax = max(R[:, L.index(l)].max() for l in lats) * 1.1
        ax[i, 0].set_title(title, loc="left", fontsize=11, pad=18, color="#222")
        for c in range(6):
            if c >= len(lats):
                ax[i, c].axis("off"); continue
            j = L.index(lats[c]); panel(ax[i, c], np.arange(len(R)), R[:, j], F[:, j], lats[c], ymax)
    ax[0, 0].set_ylabel("activation / real clip mean"); ax[-1, 0].set_xlabel("position (VM tubelet / UMT, TF frame)")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper right", frameon=False, ncol=2)
    fig.savefig(CFG["out"].with_suffix(".png"), dpi=110)


def main():
    out = {m: (lat, *profiles(m, lat)) for m, lat in picks().items()}
    z = {f"{m}_{k}": np.asarray(v) for m, t in out.items() for k, v in zip(("lat", "R", "F"), t)}
    CFG["out"].parent.mkdir(parents=True, exist_ok=True); np.savez(CFG["out"].with_suffix(".npz"), **z)
    plot(z); print(f"wrote {CFG['out']}.npz / .png")


if __name__ == "__main__":
    main()
