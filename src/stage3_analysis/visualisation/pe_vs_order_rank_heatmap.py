"""14/12/26 paper figure: does PE sensitivity find order-relevant latents better than ranking on order directly?
s1 rho (per-class removal damage vs shuffle logit drop) under the PE-sensitivity ranking vs the order-lost ranking,
k = 5/10/20, UMT + VM (+Dup). Reads the existing heatmap csvs; cell note = % of s1 latents the two arms share.
Out: outputs/analysis/shuffle_logit_order_use/pe_vs_order_rank_heatmap.{csv,png}"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
A = "outputs/analysis"; S = f"{A}/shuffle_logit_order_use"
CFG = {"ks": (5, 10, 20), "ranks": {"PE sensitivity": "", "order lost": "_orderlost"},
       "sets": {"UMT": "umt", "VM + Dup": "vm"}, "layers": (5, 7, 9),
       "cmap": LinearSegmentedColormap.from_list("div", ["#1c6fd1", "#c9dff7", "#f4f4f4", "#f8c9c4", "#d6331f"])}


def rho_table():
    """One row per (run, rank, k): s1 rho and its CI, read from the seg_heatmap_count csvs."""
    out = [pd.read_csv(f"{S}/seg_heatmap_count{tag}_k{k}.csv").query("seg == 's1' and not run.str.startswith('TF')")
           .assign(rank=r, k=k) for r, tag in CFG["ranks"].items() for k in CFG["ks"]]
    d = pd.concat(out)
    return d.assign(sig=(d.lo > 0) | (d.hi < 0))


def shared(m, L, k):
    """% of the k s1 latents the PE-sensitivity arm and the order-lost arm have in common."""
    a, b = (set(pd.read_csv(f"{A}/{m}_spectrum_ablation_count{t}/sets_L{L}.csv").query("arm == @arm").feature)
            for t, arm in (("", f"s1_k{k}"), ("_orderlost", f"s1_k{k}")))
    return 100 * len(a & b) / k


def add_shared(d):
    """Attach the shared % to every row (same value for both ranks)."""
    m = d.run.str.split(" L").str[0].map(CFG["sets"]); L = d.run.str.split(" L").str[1].astype(int)
    return d.assign(shared=[shared(*x) for x in zip(m, L, d.k)])


def plot(d):
    """Rows = model x layer; columns = k under each ranking; bold = CI excludes 0; order-lost cells note shared %."""
    cols = [(r, k) for r in CFG["ranks"] for k in CFG["ks"]]; runs = list(dict.fromkeys(d.run))
    g = d.set_index(["run", "rank", "k"])
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.imshow([[g.rho[(u, r, k)] for r, k in cols] for u in runs], cmap=CFG["cmap"], vmin=-0.8, vmax=0.8, aspect="auto")
    for i, u in enumerate(runs):
        for j, (r, k) in enumerate(cols):
            x = g.loc[(u, r, k)]; c = "#1a1a1a" if x.sig else "#808080"
            ax.text(j, i - (0.1 if j > 2 else 0), f"{x.rho:+.2f}", ha="center", va="center", fontsize=10,
                    fontweight="bold" if x.sig else "normal", color=c)
            if j > 2: ax.text(j, i + 0.27, f"{x.shared:.0f}% shared", ha="center", va="center", fontsize=6.5, color="#808080")
    ax.axvline(2.5, color="white", lw=6); ax.axhline(2.5, color="white", lw=4)
    ax.set_xticks(range(6), [f"k = {k}" for _, k in cols]); ax.set_yticks(range(len(runs)), runs)
    ax.tick_params(length=0); ax.xaxis.tick_top(); [s.set_visible(False) for s in ax.spines.values()]
    for x, t in ((1, "s1 by PE sensitivity"), (4, "s1 by order lost")):
        ax.text(x, -0.95, t, ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xlabel("ρ, s1 removal damage vs shuffle damage (35 classes, top k by AP)\n"
                  "bold = 95% CI excludes 0; red follows order use, blue reverses it", fontsize=9)
    return fig, ax


def main():
    d = add_shared(rho_table()); d.round(2).to_csv(f"{S}/pe_vs_order_rank_heatmap.csv", index=False)
    print(d.groupby("rank").sig.sum().to_string())
    fig, _ = plot(d); fig.tight_layout(); fig.savefig(f"{S}/pe_vs_order_rank_heatmap.png", dpi=160)


if __name__ == "__main__":
    main()
