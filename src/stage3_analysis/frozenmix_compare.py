"""14/12/26: frozen-k spectrum vs the frozen-mix spectrum (interaction alone frozen at k; pe_spectrum.py TAG=frozenmix),
UMT + VM. Per frozen-k segment: median size / mag_lost under each; per layer: rho between the two, and s1 / s1 10% arm
overlap if the spectrum were built from frozen mix. Out: outputs/analysis/pe_spectrum/frozenmix_compare_{seg,layer}.csv.
Usage: uv run python src/stage3_analysis/frozenmix_compare.py"""
from pathlib import Path
import pandas as pd
from umt_spectrum_arms import pick

D = Path(__file__).resolve().parents[2] / "outputs/analysis/pe_spectrum"
CFG = {"frozen": D / "spectrum.parquet", "mix": D / "spectrum_frozenmix.parquet", "x": 0.10, "out": D / "frozenmix_compare_{}.csv"}


def arm(g, seg):
    """s1 10% AP arm, picked exactly as umt_spectrum_arms.py does."""
    return set(pick(g[seg == "s1"].sort_values("ap", ascending=False), g.ap.sum(), CFG["x"]).latent)


def main():
    F, M = pd.read_parquet(CFG["frozen"]), pd.read_parquet(CFG["mix"])
    J = F.merge(M[["model", "L", "latent", "size", "mag_lost", "seg"]], on=["model", "L", "latent"], suffixes=("", "_mix"))
    seg, lay = [], []
    for (m, L), g in J.groupby(["model", "L"], sort=False):
        seg += [dict(model=m, L=L, seg=s, n=len(h), size=h["size"].median(), size_mix=h.size_mix.median(),
                     mag_lost=h.mag_lost.median(), mag_lost_mix=h.mag_lost_mix.median()) for s, h in g.groupby("seg")]
        b1, x1, a0, a1 = set(g.latent[g.seg == "s1"]), set(g.latent[g.seg_mix == "s1"]), arm(g, g.seg), arm(g, g.seg_mix)
        lay.append(dict(model=m, L=L, n=len(g), rho_size=g["size"].corr(g.size_mix, "spearman"),
                        rho_mag_lost=g.mag_lost.corr(g.mag_lost_mix, "spearman"), s1_kept=len(b1 & x1) / len(b1),
                        seg_same=(g.seg == g.seg_mix).mean(), arm_kept=f"{len(a0 & a1)}/{len(a0)}", arm_n_mix=len(a1)))
    for name, t in (("seg", seg), ("layer", lay)):
        t = pd.DataFrame(t).round(3); t.to_csv(str(CFG["out"]).format(name), index=False); print(t.to_string(index=False))


if __name__ == "__main__":
    main()
