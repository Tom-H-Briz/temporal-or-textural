"""14/12/26 simplified main-text heatmap: rho(s1 removal damage, shuffle logit drop) at k = 5/10/20, plus one cell for
the median rho of the s2-s5 controls (12 cells: 4 segments x 3 k) and one for the random arm (3 single draws).
Reads seg_heatmap_count_k{k}.csv (no recompute). UMT + VM (+Dup); TF is out of the spectrum.
Out: outputs/analysis/shuffle_logit_order_use/seg_heatmap_simple.{csv,png}"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
S = "outputs/analysis/shuffle_logit_order_use"
CFG = {"ks": (5, 10, 20), "ctrl": ["s2", "s3", "s4", "s5"], "out": f"{S}/seg_heatmap_simple",
       "cmap": LinearSegmentedColormap.from_list("div", ["#1c6fd1", "#c9dff7", "#f4f4f4", "#f8c9c4", "#d6331f"])}


def table():
    """One row per (run, column): rho and a note. s1 cells keep their CI flag; pooled cells count significant cells."""
    d = pd.concat([pd.read_csv(f"{S}/seg_heatmap_count_k{k}.csv").assign(k=k) for k in CFG["ks"]])
    d = d[~d.run.str.startswith("TF")].assign(pos=lambda x: x.lo > 0, neg=lambda x: x.hi < 0)
    out = [dict(run=r, col=f"k = {k}", rho=x.rho, sig=x.pos or x.neg, note="")
           for (r, k), x in d[d.seg == "s1"].set_index(["run", "k"]).iterrows()]
    for name, segs in (("s2–s5", CFG["ctrl"]), ("random", ["rand"])):
        for r, g in d[d.seg.isin(segs)].groupby("run", sort=False):
            out.append(dict(run=r, col=name, rho=g.rho.median(), sig=False, note=f"{g.pos.sum()}+ {g.neg.sum()}− / {len(g)}"))
    return pd.DataFrame(out)


def plot(t):
    """Rows = model x layer; cols = s1 at each k | s2-s5 median | random median; bold = s1 cell CI excludes 0."""
    cols = [f"k = {k}" for k in CFG["ks"]] + ["s2–s5", "random"]; runs = list(dict.fromkeys(t.run))
    g = t.set_index(["run", "col"]); fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.imshow([[g.rho[(r, c)] for c in cols] for r in runs], cmap=CFG["cmap"], vmin=-0.8, vmax=0.8, aspect="auto")
    for i, r in enumerate(runs):
        for j, c in enumerate(cols):
            x = g.loc[(r, c)]; y = i - (0.1 if x.note else 0)
            ax.text(j, y, f"{x.rho:+.2f}", ha="center", va="center", fontsize=10.5, fontweight="bold" if x.sig else "normal",
                    color="#1a1a1a" if x.sig or x.note else "#808080")
            if x.note: ax.text(j, i + 0.27, x.note, ha="center", va="center", fontsize=6.5, color="#808080")
    ax.axvline(2.5, color="white", lw=6); ax.axhline(2.5, color="white", lw=4)
    ax.set_xticks(range(5), cols); ax.set_yticks(range(len(runs)), runs)
    ax.tick_params(length=0); ax.xaxis.tick_top(); [s.set_visible(False) for s in ax.spines.values()]
    for x, s in ((1, "s1, most PE-sensitive"), (3.5, "controls (median)")):
        ax.text(x, -0.95, s, ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xlabel("ρ, removal damage vs shuffle damage (35 classes, top k by AP)\n"
                  "bold = 95% CI excludes 0; note = cells with CI > 0 (+) / < 0 (−) of those pooled", fontsize=9)
    return fig, ax


def main():
    t = table(); t.round(2).to_csv(f"{CFG['out']}.csv", index=False)
    fig, _ = plot(t); fig.tight_layout(); fig.savefig(f"{CFG['out']}.png", dpi=160)


if __name__ == "__main__":
    main()
