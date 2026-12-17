"""26/11/26: spectrum-segment ablation arms -> the positional driver's sets format (feature, arm), one file per layer.
Arms s1..s5 (20% of C75 latents each by time-sensitivity pct, s1 = most) x 5% / 10% of the layer's AP mass, latents by
AP within segment. 27/11: reads the formal spectrum (pe_spectrum/spectrum.parquet, seg + ap columns) instead of the
exploratory pe_groups_251126/arms_mass.csv; the per-layer picking moved here from arms_mass.py. Smoke copies too.
Usage: MODEL=umt uv run python src/stage3_analysis/umt_spectrum_arms.py"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CFG = {"model": os.environ.get("MODEL", "umt"),
       "xs": tuple(float(x) for x in os.environ.get("XS", "0.05,0.10").split(",")),   # 11/12: XS=0.15 for the 15% arms
       "spectrum": ROOT / "outputs/analysis/pe_spectrum/spectrum.parquet",
       "out": ROOT / os.environ.get("OUT", "outputs/analysis/{m}_spectrum_ablation"),   # 11/12: own dir, keeps the 5/10% sets
       "order_sens": ROOT / "outputs/analysis/frozen_pe_real/latents_tf_L{L}.csv",   # frame lock lost under frozen PE
       "rank": os.environ.get("RANK", "both"),   # 14/12: RANK=shape -> segments on mag_lost alone (shape-only heatmap)
       # 14/12: RANK=orderlost -> segments on order_full - order_frozen (frozen_pe_real), UMT / VM only
       # 14/12 COUNT=1: fixed-k sweep, no AP-mass matching (use with OUT=outputs/analysis/{m}_spectrum_ablation_count).
       "count": os.environ.get("COUNT", "0") == "1",
       "ks": tuple(int(k) for k in os.environ.get("KS", "5,10,20").split(",")), "seed": 0,
       # 17/12 MASSRAND=1 (with COUNT=1): only the mass-matched random control arms, N_DRAWS per k (user 17/12)
       "massrand": os.environ.get("MASSRAND", "0") == "1", "n_draws": int(os.environ.get("N_DRAWS", "5"))}


def shape_segs(g):
    """Five 20% segments on the mag_lost percentile alone, same cut rule as pe_spectrum.rank_seg."""
    p = g.mag_lost.rank(pct=True)
    return pd.cut(p, [0, .2, .4, .6, .8, 1], labels=["s5", "s4", "s3", "s2", "s1"]).astype(str)


def orderlost_segs(S, model):
    """14/12 RANK=orderlost: segments on order lost under the frozen time PE (order_full - order_frozen, frozen_pe_real).
    C75 latents with no order value (frozen_pe_real kept latents active on >=50% of clips) are dropped (user 14/12),
    so the random null in COUNT=1 also draws from this reduced pool."""
    out = []
    for L, g in S.groupby("L"):
        o = pd.read_csv(str(CFG["order_sens"]).replace("_tf_", f"_{model}_").format(L=L)).set_index("latent")
        ol = (o.order_full - o.order_frozen).reindex(g.latent.values)
        g = g.assign(order_lost=ol.values).dropna(subset=["order_lost"])
        out.append(g.assign(seg=shape_segs(g.rename(columns={"mag_lost": "_m", "order_lost": "mag_lost"}))))
    return pd.concat(out)


def pick(h, tot, x):
    """Latents by AP descending until the arm holds x of the layer's AP (arms_mass.py); empty = segment too light."""
    c = h.ap.cumsum().values / tot
    n = int(np.searchsorted(c, x) + 1) if c[-1] >= x else None
    return h.head(n) if n else h.iloc[:0]


def count_rows(g):
    """14/12 COUNT=1: for each k in KS (same everywhere), every segment gives its top-k by AP (AP = ranking only)
    as s{n}_k{k}, plus one random k-set from all C75 latents (rand_k{k}) as the subspace-size null."""
    rng = np.random.default_rng(CFG["seed"])
    rows = []
    for k in CFG["ks"]:
        for s in ("s1", "s2", "s3", "s4", "s5"):
            h = g[g.seg == s].sort_values("ap", ascending=False).head(k)
            rows += [dict(feature=int(f), arm=f"{s}_k{k}") for f in h.latent]
        rows += [dict(feature=int(f), arm=f"rand_k{k}") for f in rng.choice(g.latent.values, k, replace=False)]
    return rows


def massrand_rows(g):
    """17/12 MASSRAND=1: per k, N_DRAWS random latent sets from s2-s5 whose AP is closest to the s1_k arm's AP.
    Shuffle the pool, add latents in that order, stop at whichever count lands nearest the s1 total. Size is free."""
    rng = np.random.default_rng(CFG["seed"])
    pool, rows = g[g.seg != "s1"], []
    for k in CFG["ks"]:
        target = g[g.seg == "s1"].sort_values("ap", ascending=False).head(k).ap.sum()
        for d in range(CFG["n_draws"]):
            h = pool.iloc[rng.permutation(len(pool))]
            c = h.ap.cumsum().values
            n = min(int(np.searchsorted(c, target)) + 1, len(c))   # first count reaching the target
            if n > 1 and target - c[n - 2] < c[n - 1] - target:
                n -= 1                                              # one fewer is closer
            rows += [dict(feature=int(f), arm=f"mr_k{k}_d{d}") for f in h.latent.values[:n]]
    return rows


def main(model, xs):
    S = pd.read_parquet(CFG["spectrum"]).query("model == @model")
    if CFG["rank"] == "shape":
        S = S.assign(seg=S.groupby("L", group_keys=False).apply(shape_segs))
    if CFG["rank"] == "orderlost":
        S = orderlost_segs(S, model)
    out = Path(str(CFG["out"]).format(m=model)); out.mkdir(parents=True, exist_ok=True)
    for L, g in S.groupby("L"):
        rows = massrand_rows(g) if CFG["massrand"] else count_rows(g) if CFG["count"] else []
        for s in ("s1", "s2", "s3", "s4", "s5"):
            h = g[g.seg == s].sort_values("ap", ascending=False)
            for x in () if CFG["count"] else xs:
                rows += [dict(feature=int(f), arm=f"{s}_{round(x * 100)}") for f in pick(h, g.ap.sum(), x).latent]
        if model == "tf" and not CFG["count"]:                       # 27/11 user: TF all-time-sensitive arm = 24/11 order-sensitive latents
            o = pd.read_csv(str(CFG["order_sens"]).format(L=L))
            rows += [dict(feature=int(f), arm="time_all") for f in o.latent[o.order_sensitive.astype(bool)]]
        t = pd.DataFrame(rows)
        for name in (f"sets_L{L}.csv", f"sets_L{L}_smoke.csv"):
            t.to_csv(out / name, index=False)
        print(f"L{L}:", t.groupby("arm", sort=False).size().to_dict())


if __name__ == "__main__":
    main(CFG["model"], CFG["xs"])
