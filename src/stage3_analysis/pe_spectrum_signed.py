"""01/12/26: signed PE sensitivity = pe_spectrum.sweep_layer's worst-k value with its sign kept (+ = rises when frozen).
Stops if |signed| != size on file. Usage: uv run python src/stage3_analysis/pe_spectrum_signed.py"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src/stage3_analysis"); import pe_spectrum as P
S, out = pd.read_parquet(P.CFG["out"]), []
for (m, L), g in S.groupby(["model", "L"], sort=False):
    lat = g.latent.values; ids, R, base = P.load_cond(m, L, None); Rs = R[:, :, lat]; del R
    runs = [(i, F[:, :, lat].sum(1), lay / base) for i, F, lay in (P.load_cond(m, L, k) for k in range(P.CFG["n_k"][m]))]
    com = sorted(set(ids).intersection(*[set(r[0]) for r in runs]))
    pick = lambda a, r: a[[r.index(c) for c in com]]; Rt = pick(Rs, ids).sum(1).mean(0)
    with np.errstate(all="ignore"):
        W = np.stack([np.log2(np.clip(pick(F, i).mean(0) / Rt, P.CFG["r_floor"], None)) - np.log2(s) for i, F, s in runs])
    kk = np.nanargmax(np.abs(W), 0); sg = W[kk, np.arange(len(lat))]
    err = np.nanmax(np.abs(np.abs(sg) - g["size"].values)); print(f"{m} L{L} max|abs(signed) - size| {err:.2e}", flush=True)
    if err > P.CFG["tol"]:
        sys.exit(f"STOP: {m} L{L} signed does not reproduce size")
    out.append(g.assign(signed_pe_sensitivity=sg, worst_k=kk))
dst = P.CFG["out"].with_name("spectrum_signed.parquet"); pd.concat(out).to_parquet(dst); print("wrote", dst)
