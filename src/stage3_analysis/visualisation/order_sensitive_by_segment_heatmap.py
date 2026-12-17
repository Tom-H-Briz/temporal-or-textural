"""14/12/26 paper figure: does PE sensitivity find the order-sensitive latents? Cell = % of a layer's order-sensitive
C75 latents (order index > 0.5, Rev with full PE; frozen_pe_real) that fall in each spectrum segment. Chance = 20%.
Out: outputs/analysis/pe_spectrum/order_sensitive_by_segment.{csv,png}"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
A = "outputs/analysis"
CFG = {"models": {"umt": "UMT", "vm": "VM"}, "layers": (5, 7, 9), "segs": ["s1", "s2", "s3", "s4", "s5"],
       "chance": 20, "out": f"{A}/pe_spectrum/order_sensitive_by_segment",
       "cmap": LinearSegmentedColormap.from_list("div", ["#f7f7f7", "#f8c9c4", "#ec8a7c", "#d6331f"])}


def seg_table(m, L):
    """Per segment: C75 latents, how many have an order index, order-sensitive count, % of the layer's order-sensitive."""
    S = pd.read_parquet(f"{A}/pe_spectrum/spectrum.parquet").query("model == @m and L == @L")
    o = pd.read_csv(f"{A}/frozen_pe_real/latents_{m}_L{L}.csv")[["latent", "order_full", "order_sensitive"]]
    g = S.merge(o, on="latent", how="left").groupby("seg").agg(
        n=("latent", "size"), has_order=("order_full", "count"), n_os=("order_sensitive", "sum"),
        ap=("ap", "sum")).loc[CFG["segs"]]   # ap = class-mean |AP| summed over 174 classes (pe_spectrum.py)
    return g.assign(pct=100 * g.n_os / g.n_os.sum(), ap_pct=100 * g.ap / g.ap.sum(),
                    run=f"{CFG['models'][m]} L{L}").reset_index()


def panel(ax, d, col, note, title):
    """One heatmap: rows = model x layer, cols = s1..s5, cell = d[col] (%), same colour scale in both panels."""
    runs = list(dict.fromkeys(d.run)); g = d.set_index(["run", "seg"])
    ax.imshow([[g[col][(u, s)] for s in CFG["segs"]] for u in runs], cmap=CFG["cmap"], vmin=0, vmax=80, aspect="auto")
    for i, u in enumerate(runs):
        for j, s in enumerate(CFG["segs"]):
            x = g.loc[(u, s)]
            ax.text(j, i - (0.1 if note else 0), f"{x[col]:.0f}%", ha="center", va="center", fontsize=10.5, color="#1a1a1a")
            if note: ax.text(j, i + 0.27, note(x), ha="center", va="center", fontsize=6.5,
                             color="#3a3a3a" if x[col] > 50 else "#808080")   # grey is unreadable on the darkest reds
    ax.axhline(2.5, color="white", lw=4); ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
    ax.set_xticks(range(5), ["s1\nmost PE-\nsensitive", "s2", "s3", "s4", "s5\nleast"])
    ax.tick_params(length=0); ax.xaxis.tick_top(); [s.set_visible(False) for s in ax.spines.values()]


def plot(d):
    """Left: order-sensitive share; right: AP mass share. Chance / equal share = 20% in both."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    panel(a, d, "pct", lambda x: f"{x.n_os:.0f} / {x.has_order:.0f}", "Order-sensitive latents")
    panel(b, d, "ap_pct", None, "Decision-relevant (AP) mass")
    runs = list(dict.fromkeys(d.run)); a.set_yticks(range(len(runs)), [f"{u}  (n = {d[d.run == u].n_os.sum():.0f})" for u in runs])
    a.set_xlabel("% of the layer's order-sensitive C75 latents\nnote: order-sensitive / latents with an order index", fontsize=9)
    b.set_xlabel("% of the layer's C75 AP mass\n(class-mean |AP| summed over 174 classes)", fontsize=9)
    return fig, (a, b)


def main():
    d = pd.concat([seg_table(m, L) for m in CFG["models"] for L in CFG["layers"]])
    d.round(1).to_csv(f"{CFG['out']}.csv", index=False)
    fig, _ = plot(d); fig.tight_layout(); fig.savefig(f"{CFG['out']}.png", dpi=160)


if __name__ == "__main__":
    main()
