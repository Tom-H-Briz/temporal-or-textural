"""03/12/26: random-k test of the PE sensitivity spectrum (outside suggestion 02/12). Full sweep = worst k over every
frozen-at-k run; here each clip independently gets ONE random k, size / mag_lost come from that single mixed run,
then rank_seg as in pe_spectrum.py. 20 draws per backbone x layer, same 696 clips, C75 latents from spectrum.parquet.
Out: outputs/analysis/pe_spectrum/random_k_draws.csv (one row per draw) + random_k_summary.csv. CPU.
Usage: uv run python src/stage3_analysis/pe_spectrum_random_k.py"""
import contextlib
import io
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "stage3_analysis")]
from pe_spectrum import CFG as SCFG, load_cond, frame_cv, rank_seg
from frozen_pe_real_analyse import rows

CFG = {"models": ("umt", "vm", "tf"), "layers": (5, 7, 9), "n_draws": 20, "seed": 0, "tol": 1e-5,
       "out": ROOT / "outputs/analysis/pe_spectrum"}


def load_ids(m, L, k):
    """Clip ids of the real (k None) or a frozen-k run; npz members load lazily so activations stay on disk."""
    d = Path(str(SCFG["sweep_dir"]).format(m))
    pre, key = ("", "R") if k is None else (f"frozen{k or ''}_", f"R_frozen{k or ''}")
    z, z5 = np.load(d / f"{pre}L{L}.npz"), np.load(d / f"{pre}L5.npz")
    return list(rows(z, z5, key))


def plan_draws(m, L, seed):
    """Common clips across real + frozen runs, their id lists, and per-draw random-k assignments."""
    ids = load_ids(m, L, None)
    fids = [load_ids(m, L, k) for k in range(SCFG["n_k"][m])]
    com = sorted(set(ids).intersection(*map(set, fids)))
    rng = np.random.default_rng(seed)
    kcs = [rng.integers(len(fids), size=len(com)) for _ in range(CFG["n_draws"])]
    return ids, fids, com, kcs


def ratio_size(Ft, Rt, infl):
    """|log2 frozen/real| clip-mean totals after the layer shift (pe_spectrum.py math)."""
    with np.errstate(all="ignore"):
        r = np.clip(Ft / Rt, SCFG["r_floor"], None)
        return np.abs(np.log2(r) - np.log2(infl))


def prof_cv(p):
    """Frame CV of an already clip-mean profile (frame_cv's second half)."""
    return p.std(0) / p.mean(0)


def full_sweep(Rt, c0, Ft, fcv, lay, base):
    """Worst k over the whole sweep: size = max |log2|, mag_lost = real CV - min frozen CV."""
    W = [ratio_size(Ft[k], Rt, lay[k] / base) for k in range(len(Ft))]
    return np.nanmax(W, 0), c0 - np.nanmin(fcv, 0)


def stream_runs(m, L, lat, fids, com, kcs):
    """One pass over the frozen runs: real run picked, full-sweep stats, per (k, clip) totals, per-draw mixed accumulators."""
    pick = lambda arr, r: arr[[r.index(c) for c in com]]
    Ri, R, base = load_cond(m, L, None)
    Rs = pick(R[:, :, lat], list(Ri))
    Rt = Rs.sum(1).mean(0); c0 = frame_cv(Rs)
    acc = [dict(p=np.zeros((R.shape[1], len(lat)), np.float32), t=np.zeros(len(lat), np.float32), n=0)
           for _ in kcs]
    del R
    Ft, fcv, lay, T, N = [], [], [], [], []
    for k, f in enumerate(fids):
        i, F, l = load_cond(m, L, k); t = F.sum(1)
        T.append(pick(t.sum(1), list(i))); N.append(pick((t > 0).sum(1), list(i)))
        F = pick(F[:, :, lat], f)
        Ft.append(F.sum(1).mean(0)); fcv.append(frame_cv(F)); lay.append(l)
        for a, kc in zip(acc, kcs):
            sel = F[kc == k]
            if sel.shape[0]:
                a["n"] += sel.shape[0]; a["p"] += sel.sum(0); a["t"] += sel.sum(1).sum(0)
        del F, t
    return Rs, Rt, c0, np.array(Ft), np.array(fcv), np.array(lay), np.array(T), np.array(N), base, acc


def random_draw(Rt, c0, a, T, N, kc, base):
    """One draw: size / mag_lost from the streamed mixed run, layer shift from the same mixed run."""
    c = np.arange(len(kc))
    infl = (T[kc, c].sum() / N[kc, c].sum()) / base
    return ratio_size(a["t"] / a["n"], Rt, infl), c0 - prof_cv(a["p"] / a["n"])


def segs(g, size, mag):
    """rank_seg on one layer, quiet; returns pct and seg arrays."""
    d = g[["model", "L", "latent", "ap"]].assign(size=size, mag_lost=mag)
    with contextlib.redirect_stdout(io.StringIO()):
        s = rank_seg(d)
    return s.pct.values, s.seg.values


def compare(ref, size, mag, pct, seg):
    """Random-k vs full sweep: Spearman of each term, segment agreement, s1 kept, AP share per segment."""
    ap = ref.ap.values; out = {f"rho_{a}": spearmanr(ref[a].values, b)[0]
                               for a, b in (("size", size), ("mag_lost", mag), ("pct", pct))}
    out["seg_same"] = float((ref.seg.values == seg).mean())
    out["seg_off2plus"] = float((np.abs(ref.seg.str[1].astype(int).values - pd.Series(seg).str[1].astype(int).values) >= 2).mean())
    out["s1_kept"] = float((seg[ref.seg.values == "s1"] == "s1").mean())
    for s in ("s1", "s5"):
        out[f"ap_{s}_full"], out[f"ap_{s}_rand"] = ap[ref.seg.values == s].sum() / ap.sum(), ap[seg == s].sum() / ap.sum()
    return out


def run_layer(ref, m, L, seed):
    """Check the full sweep reproduces spectrum.parquet, then n_draws random-k draws vs it."""
    ids, fids, com, kcs = plan_draws(m, L, seed)
    Rs, Rt, c0, Ft, fcv, lay, T, N, base, acc = stream_runs(m, L, ref.latent.values, fids, com, kcs)
    size, mag = full_sweep(Rt, c0, Ft, fcv, lay, base); pct, seg = segs(ref, size, mag)
    d = max(np.nanmax(np.abs(size - ref["size"].values)), np.nanmax(np.abs(mag - ref.mag_lost.values)))
    print(f"{m} L{L}: clips {Rs.shape[0]} k {len(Ft)} full-sweep max|diff| {d:.2e} seg mismatches "
          f"{int((seg != ref.seg.values).sum())}", flush=True)
    if d > CFG["tol"] or (seg != ref.seg.values).any():
        sys.exit(f"STOP: full sweep does not reproduce spectrum.parquet for {m} L{L}")
    recs = []
    for i, kc in enumerate(kcs):
        s, g = random_draw(Rt, c0, acc[i], T, N, kc, base)
        recs.append(dict(model=m, L=L, draw=i, n_clips=Rs.shape[0], **compare(ref, s, g, *segs(ref, s, g))))
    return recs


def main():
    S = pd.read_parquet(SCFG["out"]); rows = []
    for j, m in enumerate(CFG["models"]):
        for L in CFG["layers"]:
            ref = S[(S.model == m) & (S.L == L)].reset_index(drop=True)
            rows += run_layer(ref, m, L, CFG["seed"] + 100 * j + L)
    D = pd.DataFrame(rows); D.to_csv(CFG["out"] / "random_k_draws.csv", index=False)
    num = D.drop(columns=["draw", "n_clips"]).groupby(["model", "L"], sort=False)
    summ = num.agg(["mean", "min", "max"]); summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(CFG["out"] / "random_k_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.precision", 3):
        print(num.mean())
        print(num.min()[["rho_pct", "seg_same", "s1_kept"]])


if __name__ == "__main__":
    main()
