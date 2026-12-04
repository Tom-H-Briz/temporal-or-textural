"""04/12/26: VM tubelet-sensitivity spectrum = Duplicate size, mirroring the PE spectrum's size term and 20% segments.
Per clip, one Duplicate direction drawn at random (dup0: frame 2k copied onto 2k+1, dup1: the reverse; fixed seed, same
draw at every layer). Size = |shift-adjusted log2| of C75 clip-mean totals, Duplicate vs R (24/11 R files, as the 27/11
dup files), on VM R-correct clips (03/12 tubelet-clock top-1, n 543). Segments t1 (most tubelet-sensitive) .. t5 by count.
Check: the mean-of-both-directions size must equal vm_tubelet_clock/latents.csv 'dup'. CPU, existing files only.
Out: outputs/analysis/pe_spectrum/dup_spectrum.parquet.   Usage: uv run python src/stage3_analysis/dup_spectrum.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "stage3_analysis")]
from vm_tubelet_clock import clip_stats, sizes
from pe_spectrum import load_cond

A = ROOT / "outputs/analysis"
CFG = dict(layers=(5, 7, 9), seed=0, n_seg=5, r_floor=1e-3, tol=1e-6, pe_dir=A / "vm_layer_pe_characterise",
           gate=A / "vm_tubelet_clock/L5.npz", clips=A / "vm_layer_pe_characterise/clips.csv",
           spectrum=A / "pe_spectrum/spectrum.parquet", check=A / "vm_tubelet_clock/latents.csv",
           out=A / "pe_spectrum/dup_spectrum.parquet")


def gate():
    """R-correct clip rows (the 03/12 tubelet-clock run's VM top-1 == label)."""
    cls = pd.read_csv(CFG["clips"]).class_id.values
    z = np.load(CFG["gate"])
    return set(z["row"][z["top1_R"] == cls[z["row"]]].tolist())


def load_dup(L):
    """(clip rows, dup0, dup1) as (clips, 8, F) float32, all tokens (ordinary + massive), from the 27/11 run."""
    d, d5 = np.load(CFG["pe_dir"] / f"dup_L{L}.npz"), np.load(CFG["pe_dir"] / "dup_L5.npz")
    rows = list(d5["row_R_dup0"])
    assert rows == list(d5["row_R_dup1"]), "dup0 / dup1 clip rows differ"
    x = {c: d[f"R_{c}"].astype(np.float32) + d[f"R_{c}_massive"].astype(np.float32) for c in ("dup0", "dup1")}
    return rows, x["dup0"], x["dup1"]


def layer(L, keep, draw):
    """Per C75 latent: Duplicate size with the per-clip random direction, and the mean-of-both size (for the check)."""
    S = pd.read_parquet(CFG["spectrum"]).query("model == 'vm' and L == @L").reset_index(drop=True)
    lat = S.latent.values
    rr, R, _ = load_cond("vm", L, None)
    rd, d0, d1 = load_dup(L)
    com = sorted(keep.intersection(rr, rd)); ir, idx = [list(rr).index(c) for c in com], [rd.index(c) for c in com]
    d0, d1 = d0[idx], d1[idx]
    rand = np.where(draw[com][:, None, None] == 0, d0, d1)
    w = np.ones((1, len(com)))
    sz = lambda x: np.abs(sizes(clip_stats(x, lat), clip_stats(R[ir], lat), w, CFG["r_floor"]))[0]
    print(f"L{L}: {len(lat)} C75 latents, {len(com)} clips, dup0 drawn for {int((draw[com] == 0).sum())}", flush=True)
    return pd.DataFrame(dict(L=L, latent=lat, ap=S.ap, dup_size=sz(rand), dup_size_both=(sz(d0) + sz(d1)) / 2,
                             pe_size=S["size"], pe_seg=S.seg, n_clips=len(com)))


def segment(T):
    """t1 (most tubelet-sensitive) .. t5: five 20% bands of the within-layer dup_size percentile, as rank_seg cuts."""
    p = T.groupby("L").dup_size.rank(pct=True)
    T["dup_pct"], T["dup_seg"] = p, ""
    for s in range(CFG["n_seg"]):
        T.loc[(p > 1 - (s + 1) / CFG["n_seg"]) & (p <= 1 - s / CFG["n_seg"]), "dup_seg"] = f"t{s + 1}"
    return T


def check(T):
    """Mean-of-both-directions size must equal the 03/12 run's 'dup' column (same clips, same formula)."""
    ref = pd.read_csv(CFG["check"]).set_index(["L", "latent"]).dup
    d = np.abs(T.set_index(["L", "latent"]).dup_size_both - ref.loc[T.set_index(["L", "latent"]).index])
    print(f"check vs latents.csv 'dup': max|diff| {d.max():.2e}", flush=True)
    return d.max() < CFG["tol"]


def main():
    keep = gate()
    draw = np.random.default_rng(CFG["seed"]).integers(0, 2, len(pd.read_csv(CFG["clips"])))   # 0 = dup0, 1 = dup1
    T = segment(pd.concat([layer(L, keep, draw) for L in CFG["layers"]], ignore_index=True))
    if not check(T):
        sys.exit(f"CHECK FAILED — not writing {CFG['out']}")
    for L, g in T.groupby("L"):
        rho = g[["dup_size", "dup_size_both"]].corr("spearman").iloc[0, 1]
        print(f"L{L}: Spearman random vs mean-of-both {rho:.3f}; segments {g.dup_seg.value_counts().sort_index().to_dict()}")
    T.to_parquet(CFG["out"])
    print(f"wrote {CFG['out']} ({len(T)} rows)")


if __name__ == "__main__":
    main()
