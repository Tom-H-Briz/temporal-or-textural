"""14/12/26: is the PE sensitivity (spectrum 'size') of s5 latents above noise? Per model x layer, C75 latents:
size on all clips (must reproduce spectrum.parquet), on two random clip halves, and a real-vs-real null
(R half vs R half, same max over n_k random splits; unpaired, so it overstates noise). CPU, local.
Out: outputs/analysis/pe_spectrum/split_half_{latents,summary}.csv
Usage: uv run python src/stage3_analysis/pe_spectrum_split_half.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path[:0] = [str(Path(__file__).resolve().parent)]
from pe_spectrum import CFG as SPEC, load_cond

A = Path(__file__).resolve().parents[2] / "outputs/analysis"
CFG = {"models": ("umt", "vm"), "layers": (5, 7, 9), "seed": 0, "floor": 1e-3, "out": A / "pe_spectrum"}


def cond(m, L, k, lat):
    """Clip ids, (clips, frames, lat) activations, per-clip layer mass and firing-latent count (for the layer shift)."""
    ids, x, _ = load_cond(m, L, k); t = x.sum(1)
    return ids, x[:, :, lat].sum(1), t.sum(1), (t > 0).sum(1)


def load_layer(m, L, lat):
    """[R, frozen_0 .. frozen_{n-1}], each (totals, mass, fire) on the clips common to all (as in sweep_layer)."""
    runs = [cond(m, L, k, lat) for k in [None] + list(range(SPEC["n_k"][m]))]
    com = sorted(set(runs[0][0]).intersection(*[set(r[0]) for r in runs[1:]]))
    return [tuple(a[[r[0].index(c) for c in com]] for a in r[1:]) for r in runs]


def ratio(a, b, ha, hb):
    """|log2 clip-mean b / a| per latent, after the layer's mass-per-firing-latent shift (b over a)."""
    shift = (b[1][hb].sum() / b[2][hb].sum()) / (a[1][ha].sum() / a[2][ha].sum())
    with np.errstate(all="ignore"):
        r = np.clip(b[0][hb].mean(0) / a[0][ha].mean(0), CFG["floor"], None)
        return np.abs(np.log2(r) - np.log2(shift))


def size(runs, h):
    """Spectrum size on clip subset h: worst k of the real -> frozen_k ratio."""
    return np.nanmax([ratio(runs[0], F, h, h) for F in runs[1:]], 0)


def layer_table(m, L, S):
    """Per C75 latent: size on all clips, on halves A / B, and the real-vs-real null (max over n_k random splits)."""
    g = S.query("model == @m and L == @L"); runs = load_layer(m, L, g.latent.to_numpy())
    rng = np.random.default_rng(CFG["seed"]); n = len(runs[0][0]); p = rng.permutation(n); A_, B_ = p[: n // 2], p[n // 2:]
    nulls = []
    for _ in range(SPEC["n_k"][m]):
        q = rng.permutation(n); nulls.append(ratio(runs[0], runs[0], q[: n // 2], q[n // 2:]))
    return g[["model", "L", "latent", "seg", "size"]].assign(
        size_all=size(runs, np.arange(n)), size_a=size(runs, A_), size_b=size(runs, B_), null=np.nanmax(nulls, 0))


def summarise(d):
    """Per segment: median size, half-to-half |a - b|, null; % of latents above their own null in both halves."""
    d = d.assign(diff=(d.size_a - d.size_b).abs(), above=(d.size_a > d.null) & (d.size_b > d.null))
    return d.groupby(["model", "L", "seg"]).agg(size=("size_all", "median"), half_diff=("diff", "median"),
                                                 null=("null", "median"), pct_above=("above", "mean")).reset_index()


def main():
    S = pd.read_parquet(CFG["out"] / "spectrum.parquet")
    d = pd.concat([layer_table(m, L, S) for m in CFG["models"] for L in CFG["layers"]])
    print("max |size_all - spectrum size|:", float((d.size_all - d["size"]).abs().max()))
    d.to_csv(CFG["out"] / "split_half_latents.csv", index=False)
    s = summarise(d); s.to_csv(CFG["out"] / "split_half_summary.csv", index=False); print(s.round(2).to_string())


if __name__ == "__main__":
    main()
