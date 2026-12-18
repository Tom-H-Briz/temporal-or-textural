"""15/12/26: what each verb feature is built from. One stacked bar per target (UMT #4250, VM #4775): Shapley share of
the effect of removing its top-20 L5 inputs, by group (share_top20 in timing_arms_v3/shapley.csv), with arrows into
the target. Usage: uv run python src/stage3_analysis/visualisation/input_composition_bars.py"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "outputs/analysis"
CFG = {"src": A / f"timing_arms_{os.environ.get('V', 'v3')}/shapley.csv",
       "attr": A / "pe_spectrum/vn_segment_share.csv",   # 15/12: cup from top-20 attribution shares (tab:vn), no Shapley run
       "targets": [("umt", 4250, "UMT L9 #4250\n\"down\"", "shapley"), ("umt", 6011, "UMT L9 #6011\n\"cup\"", "attr"),
                   ("vm", 4775, "VideoMAE L9 #4775\n\"up\"", "shapley")],
       "measure": {"shapley": "Shapley share of removing all 20", "attr": "attribution share of the 20"},
       "seg_groups": {"pe": ["s1"], "mix": ["s2", "s3", "s4"], "con": ["s5"]},
       "groups": [  # bottom to top: (part, label, colour, hatch)
           ("con", "content", "#008a17", ".."), ("tub", "tubelet", "#f2a600", "\\\\"),
           ("mix", "mixed", "#257de0", "//"), ("pe", "PE", "#ec4647", ""),
           ("spk", "PE, position-\nlocked", "#ec4647", "xx")],
       "out": A / f"timing_arms_{os.environ.get('V', 'v3')}/input_composition_bars"}


def shares(model, target):
    """{part: share_top20 (%)} for one target, no controls; parses the "x [lo, hi]" strings."""
    s = pd.read_csv(CFG["src"]).query("model == @model and target == @target and not ctrl").dropna(subset=["share_top20"])
    return {r.part: float(r.share_top20.split()[0]) for r in s.itertuples() if ":" not in r.part}


def attr_shares(target):
    """{group: % of top-20 positive attribution} from the segment shares (PE = s1, mixed = s2-s4, content = s5)."""
    d = pd.read_csv(CFG["attr"]); d = d[d.unit.str.endswith(f"_{target}")]
    seg = d.drop_duplicates("segment").set_index("segment").value
    return {g: float(seg[ss].sum()) for g, ss in CFG["seg_groups"].items()}


def mix_colour(sh):
    """Box colour = share-weighted average (RGB) of the group colours that feed it."""
    col = {p: np.array(to_rgb(c)) for p, _, c, _ in CFG["groups"]}
    w = np.array([sh[p] for p in sh]); return tuple((w[:, None] * np.stack([col[p] for p in sh])).sum(0) / w.sum())


def plot_target(ax, model, target, name, kind):
    """Stacked bar of group shares, an arrow from each segment into the target box."""
    sh, y = (shares(model, target) if kind == "shapley" else attr_shares(target)), 0.0
    for part, label, col, hatch in CFG["groups"]:
        if part not in sh:
            continue
        h = sh[part]
        ax.bar(0, h, bottom=y, width=0.8, color=col, hatch=hatch, edgecolor="white", lw=1.5)
        if model == "vm" and part == "pe":
            label = "PE, cross-clip"
        ax.text(-0.5, y + h / 2, f"{label}\n{h:.0f}%", ha="right", va="center", fontsize=14, linespacing=1.1)
        ax.add_patch(FancyArrowPatch((0.45, y + h / 2), (1.45, y + h / 2), arrowstyle="-|>", mutation_scale=14, color=col, lw=2.5))
        y += h
    ax.add_patch(Rectangle((1.5, 0), 1.4, y, fc=mix_colour(sh), ec="none"))
    ax.text(2.2, y / 2, name, ha="center", va="center", fontsize=15, rotation=90, color="white", weight="bold")
    ax.text(0, -9, CFG["measure"][kind], ha="center", va="top", fontsize=12, color="#555555")


def main():
    plt.rcParams["hatch.color"] = "white"
    fig, axs = plt.subplots(1, 3, figsize=(9.5, 4.6))
    for ax, (model, target, name, kind) in zip(axs, CFG["targets"]):
        plot_target(ax, model, target, name, kind)
        ax.set_xlim(-2.6, 3.0); ax.set_ylim(-15, 102); ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{CFG['out']}.png", dpi=200); fig.savefig(f"{CFG['out']}.pdf"); plt.close(fig)
    print(f"-> {CFG['out']}.png / .pdf")


if __name__ == "__main__":
    main()
