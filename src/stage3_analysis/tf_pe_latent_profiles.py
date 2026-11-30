"""30/11/26: frame profiles of TF's PE-dominant latents (24/11 order-sensitive set = time_all, plus the s1_10 arm), to
name their shapes (ramp = monotonic only; else step / comb / hump / end-state ...). Data: tf_layer_pe_characterise
L{L}.npz, 696 clips, activation summed over all tokens (ordinary + massive, as the spectrum), clip mean per frame.
Conditions: R real, Rev reversed, C shuffled, blank_full (blank video, full PE = what the PE alone drives).
Table: existing measures only (r with frame index, CV, r(R, Rev) profile); shapes are read off the plot.
Usage: uv run python src/stage3_analysis/tf_pe_latent_profiles.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "outputs/analysis"
CFG = {"npz": A / "tf_layer_pe_characterise/L{L}.npz", "sets": A / "tf_spectrum_ablation/sets_L{L}.csv",
       "frozen": A / "frozen_pe_real/latents_tf_L{L}.csv", "spectrum": A / "pe_spectrum/spectrum.parquet",
       "layers": (5, 7, 9), "conds": {"R": "k", "Rev": "tab:red", "C": "0.6", "blank_full": "tab:blue"},
       "out": A / "tf_pe_latent_profiles"}


def latents(L, cfg):
    """time_all (24/11 order-sensitive) + s1_10 arm, with set membership, 24/11 class, AP and spectrum segment."""
    s = pd.read_csv(str(cfg["sets"]).format(L=L))
    fz = pd.read_csv(str(cfg["frozen"]).format(L=L)).set_index("latent")
    sp = pd.read_parquet(cfg["spectrum"]).query("model == 'tf' and L == @L").set_index("latent")
    ids = sorted(set(s[s.arm.isin(["time_all", "s1_10"])].feature))
    sets = lambda f: "+".join(a for a in ("time_all", "s1_10") if f in set(s[s.arm == a].feature))
    return pd.DataFrame(dict(L=L, latent=ids, sets=[sets(f) for f in ids], cls=fz.cls.reindex(ids).values,
                             ap=sp.ap.reindex(ids).round(2).values, seg=sp.seg.reindex(ids).values))


def profiles(L, ids, cfg):
    """cond -> (n latents, 8 frames) clip-mean profile over all tokens (ordinary + massive)."""
    z = np.load(str(cfg["npz"]).format(L=L))
    return {c: (z[c][:, :, ids].astype("float64") + z[f"{c}_massive"][:, :, ids]).mean(0).T for c in cfg["conds"]}


def measures(tab, P):
    """Existing per-profile measures: r(R profile, frame), CV of R profile (ddof 1), r(R, Rev) profiles, mean R level."""
    r = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
    f = np.arange(P["R"].shape[1])
    return tab.assign(ramp_r=[r(p, f) for p in P["R"]], cv=P["R"].std(1, ddof=1) / P["R"].mean(1),
                      r_R_Rev=[r(p, q) for p, q in zip(P["R"], P["Rev"])], R_mean=P["R"].mean(1)).round(2)


def plot(tab, P, L, cfg):
    """One panel per latent, every condition divided by the R profile's mean (shape, not size)."""
    n = len(tab); cols = 6; fig, ax = plt.subplots(-(-n // cols), cols, figsize=(3 * cols, 2.4 * -(-n // cols)), squeeze=False)
    for i, row in enumerate(tab.itertuples()):
        a = ax.flat[i]
        for c, col in cfg["conds"].items():
            a.plot(P[c][i] / P["R"][i].mean(), color=col, ls="--" if c == "blank_full" else "-", label=c)
        a.set_title(f"#{row.latent} {row.cls} {row.seg} AP {row.ap}", fontsize=8); a.tick_params(labelsize=6)
    for a in list(ax.flat)[n:]: a.axis("off")
    ax.flat[0].legend(fontsize=6); fig.suptitle(f"TF L{L}: PE-dominant latents, frame profile / R mean"); fig.tight_layout()
    fig.savefig(cfg["out"] / f"profiles_L{L}.png", dpi=110); plt.close(fig)


def main(cfg):
    cfg["out"].mkdir(parents=True, exist_ok=True); out = []
    for L in cfg["layers"]:
        tab = latents(L, cfg); P = profiles(L, tab.latent.to_list(), cfg)
        tab = measures(tab, P); plot(tab, P, L, cfg)
        for c in cfg["conds"]:                                # raw profile values kept for reading shapes
            tab[f"{c}_prof"] = [" ".join(f"{v:.3g}" for v in p) for p in P[c]]
        out.append(tab)
    tab = pd.concat(out, ignore_index=True); tab.to_csv(cfg["out"] / "profiles.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    print(tab.drop(columns=[c for c in tab if c.endswith("_prof") and c != "R_prof"]).to_string(index=False))


if __name__ == "__main__":
    main(CFG)
