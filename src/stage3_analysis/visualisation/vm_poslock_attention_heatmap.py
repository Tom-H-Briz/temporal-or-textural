"""09/12/26: VM block-6 attention, tubelet x tubelet (8 x 8), before / after removing the position-locked latents (L5,
mean projection) and their mass-matched control. Rows = time heads (6 same tubelet, 1 next, 2 previous). Cell (i, j) =
share of tubelet i's queries' attention that lands on tubelet j (rows sum to 1; uniform = 1/8). Mean over the SL-35
routing clips. Usage: [ARM=r_spk_10] uv run python src/stage3_analysis/visualisation/vm_poslock_attention_heatmap.py"""
import os
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "outputs/analysis/vm_routing_sl35_L5_meanproj"
ARM = os.environ.get("ARM", "r_spk_10")                    # r_spk_10 = all 10 position-locked latents; r_spk_5 = 6
CFG = dict(run=RUN, heads={6: "Same tubelet", 1: "Next tubelet", 2: "Previous tubelet"},
           arms={"batch_base": "Unedited", ARM: "Position-locked removed", ARM + "_ctrl": "Control removed"},
           ramp=["#ffffff", "#fde0cc", "#f9a473", "#f47230", "#c4501a", "#7a2e0c"],   # one-hue orange, light -> dark
           out=RUN / "figures" / f"poslock_attention_{ARM}.png")


def mean_maps(cfg):
    """(n_arms, 12 heads, 8, 8) mean attention over finished clips, arms in cfg order (looked up by name in arms.csv)."""
    rows = pd.read_csv(cfg["run"] / "arms.csv").set_index("arm")["row"]
    a, done = np.load(cfg["run"] / "attn_R.npy", mmap_mode="r"), np.load(cfg["run"] / "done_R.npy")
    return np.stack([np.asarray(a[done, rows[k]]).astype(np.float32).mean(0) for k in cfg["arms"]]), int(done.sum())


def plot(cfg, M, n):
    """3 heads x 3 arms grid of 8 x 8 maps, one shared 0-1 colour scale."""
    cmap, H, A = LinearSegmentedColormap.from_list("seq", cfg["ramp"]), list(cfg["heads"].items()), list(cfg["arms"].values())
    fig, ax = plt.subplots(len(H), len(A), figsize=(8.4, 8.6), constrained_layout=True)
    for r, (h, hname) in enumerate(H):
        for c, aname in enumerate(A):
            im = ax[r, c].imshow(M[c, h], cmap=cmap, vmin=0, vmax=1)
            ax[r, c].set_xticks(range(8)); ax[r, c].set_yticks(range(8)); ax[r, c].tick_params(labelsize=7, length=0)
            ax[r, c].set_title(aname if r == 0 else "", fontsize=10)
            ax[r, c].set_ylabel(f"Head {h} ({hname.lower()})\nQuery tubelet" if c == 0 else "", fontsize=9)
            ax[r, c].set_xlabel("Key tubelet" if r == len(H) - 1 else "", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.6, label="Share of the query tubelet's attention (uniform = 0.125)")
    cfg["out"].parent.mkdir(exist_ok=True); fig.savefig(cfg["out"], dpi=200)        # title -> LaTeX caption
    print(cfg["out"], f"({n} clips)")


if __name__ == "__main__":
    plot(CFG, *mean_maps(CFG))
