"""11/12/26 paper figure candidate (replaces the thirds table). Spectrum heatmap: rho(shuffle logit drop, segment removal damage) at 10%, rows = backbone x layer, cols = s1..s5."""
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr
A = "outputs/analysis"; S = f"{A}/shuffle_logit_order_use"
CFG = {"runs": [("umt", "", "UMT"), ("vm", "_dup", "VM + Dup"), ("tf", "", "TF")], "layers": (5, 7, 9),
       "segs": ["s1", "s2", "s3", "s4", "s5"], "n_boot": 2000, "low_ap": False,   # low-AP s1 control column (parked 11/12)
       "var": os.environ.get("VARIANT", ""),   # 14/12: VARIANT=_shape -> shape-only spectrum runs, own csv / png
       "arm": os.environ.get("ARM", "_10"),   # 14/12: VARIANT=_count ARM=_k10 -> fixed-k arms (one k per figure)
       # + a 'rand' column (one random C75 k-set, the subspace-size null); csv / png named seg_heatmap_count_k10
       "cmap": LinearSegmentedColormap.from_list("div", ["#1c6fd1", "#c9dff7", "#f4f4f4", "#f8c9c4", "#d6331f"])}
MODELS = os.environ.get("MODELS", "umt vm tf").split()   # 14/12: MODELS="umt vm" for the order-lost runs
VM_PLAIN = os.environ.get("VM_PLAIN") == "1"   # 15/12: plain VM (R, no Dup) rows for the appendix; files tagged _vmplain
if VM_PLAIN: CFG["runs"] = [("vm", "", "VM")]
K = CFG["arm"].startswith("_k")                   # fixed-k sweep run
TAG = CFG["var"] + (CFG["arm"] if K else "") + ("_vmplain" if VM_PLAIN else "")


def cell(x, y, rng):
    n = len(x); bs = [spearmanr(x[i], y[i])[0] for i in (rng.integers(0, n, n) for _ in range(CFG["n_boot"]))]
    lo, hi = np.percentile(bs, [2.5, 97.5]); return spearmanr(x, y)[0], lo, hi


def mr_rows(m, dup, L, s, run):
    """17/12: mass-matched random control (umt_spectrum_arms MASSRAND=1, 5 draws from s2-s5, AP matched to s1 at this k).
    Own run dir (*_massrand_L*). One row per draw (seg mr_d0..) + 'mr' = median rho over draws, no CI. [] until synced."""
    f = f"{A}/{m}_spectrum_ablation_meanproj{dup}{CFG['var']}_massrand_L{L}/gate_base/summary_by_class.csv"
    if not os.path.exists(f): return []
    t, out = pd.read_csv(f), []
    for arm in sorted(a for a in t.arm.unique() if a.startswith(f"mr{CFG['arm']}_d")):
        g = t[t.arm == arm].set_index("class_id")
        rho, lo, hi = cell(s[g.index].to_numpy(), -g.d_logit.to_numpy(), np.random.default_rng(0))
        out.append(dict(run=run, seg=arm.split("_")[-1].replace("d", "mr_d"), rho=rho, lo=lo, hi=hi))
    if out: out.append(dict(run=run, seg="mr", rho=np.median([r["rho"] for r in out]), lo=np.nan, hi=np.nan))
    return out


rows = []
for m, dup, name in [r for r in CFG["runs"] if r[0] in MODELS]:
    s = pd.read_csv(f"{A}/shuffle_logit_order_use/{m}_shuffle_by_class.csv").set_index("class_id").shuffle_logit_drop
    for L in CFG["layers"]:
        t = pd.read_csv(f"{A}/{m}_spectrum_ablation_meanproj{dup}{CFG['var']}_L{L}/gate_base/summary_by_class.csv")
        segs = CFG["segs"] + (["rand"] if K else [])
        for seg in segs:
            g = t[t.arm == f"{seg}{CFG['arm']}"].set_index("class_id")
            rho, lo, hi = cell(s[g.index].to_numpy(), -g.d_logit.to_numpy(), np.random.default_rng(0))
            rows.append(dict(run=f"{name} L{L}", seg=seg, rho=rho, lo=lo, hi=hi))
        if K: rows += mr_rows(m, dup, L, s, f"{name} L{L}")
        if not CFG["low_ap"]: continue
        u = pd.read_csv(f"{A}/{m}_spectrum_ablation_meanproj{dup}_s1lo_L{L}/gate_base/summary_by_class.csv")   # low-AP s1 control
        g = u[u.arm == "s1lo_10"].set_index("class_id")
        rho, lo, hi = cell(s[g.index].to_numpy(), -g.d_logit.to_numpy(), np.random.default_rng(0)) if len(g) else (np.nan,) * 3
        rows.append(dict(run=f"{name} L{L}", seg="s1lo", rho=rho, lo=lo, hi=hi))
d = pd.DataFrame(rows).round(2); d.to_csv(f"{S}/seg_heatmap{TAG}.csv", index=False)

COLS = ["s1", "s1lo", "s2", "s3", "s4", "s5"] if CFG["low_ap"] else CFG["segs"] + (["rand", "mr"] if K else [])
R = d.pivot(index="run", columns="seg", values="rho").reindex(index=d.run.unique(), columns=COLS)   # 17/12: mr n/a until synced
sig = (d.lo > 0) | (d.hi < 0); SG = d.assign(sig=sig).pivot(index="run", columns="seg", values="sig").reindex(index=R.index, columns=COLS).fillna(False)
fig, ax = plt.subplots(figsize=(7.2 if CFG["low_ap"] or K else 6.2, 5.6))
cm = CFG["cmap"].copy(); cm.set_bad("#e6e6e6")
ax.imshow(np.ma.masked_invalid(R.to_numpy(float)), cmap=cm, vmin=-0.8, vmax=0.8, aspect="auto")
for i in range(R.shape[0]):
    for j in range(R.shape[1]):
        if np.isnan(R.iat[i, j]): ax.text(j, i, "n/a", ha="center", va="center", fontsize=9, color="#808080"); continue
        ax.text(j, i, f"{R.iat[i, j]:+.2f}", ha="center", va="center", fontsize=10,
                fontweight="bold" if SG.iat[i, j] else "normal", color="#1a1a1a" if SG.iat[i, j] else "#808080")
for y in (2.5, 5.5)[:len(MODELS) - 1]: ax.axhline(y, color="white", lw=4)
if CFG["low_ap"]: ax.axvline(1.5, color="white", lw=6)
ax.set_xticks(range(len(COLS)), (["s1\ntop AP", "s1\nlow AP\n(control)"] if CFG["low_ap"] else ["s1\nmost PE-\nsensitive"]) + ["s2", "s3", "s4", "s5\nleast"] + (["random\nC75", "mass-\nmatched\n(median)"] if K else [])); ax.set_yticks(range(len(R)), R.index)
ax.tick_params(length=0); ax.xaxis.tick_top()
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_xlabel("ρ, segment removal damage vs shuffle damage (35 classes, " + (f"top {CFG['arm'][2:]} by AP" if K else "10% AP") + ")\nbold = 95% CI excludes 0; red follows order use, blue reverses it", fontsize=9)
fig.tight_layout(); fig.savefig(f"{S}/seg_heatmap{TAG}.png", dpi=160)
