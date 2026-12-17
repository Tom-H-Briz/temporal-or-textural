"""15/12/26: before/after frame profiles of six example latents, real PE vs time PE frozen at the latent's worst k
(spectrum size rule: max |log2 frozen/real| clip total after the layer shift; pe_spectrum.py). One small figure each.
Usage: uv run python src/stage3_analysis/visualisation/frozen_pe_profiles.py"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src" / "stage3_analysis")]
import pe_spectrum as P

CFG = {"picks": [  # (model, layer, latent, label, colour)
    ("vm", 5, 3938, "position-locked", "#257de0"), ("vm", 5, 2319, "smooth hump", "#f47230"), ("vm", 9, 471, "smooth rise", "#6a4ce2"),
    ("umt", 5, 5872, "shape", "#00b894"), ("umt", 9, 3436, "magnitude", "#f2a600"),
    ("tf", 5, 2698, "rising ramp", "#ee7fac"), ("tf", 9, 5385, "rising ramp", "#008a17")],
    "names": {"vm": "VideoMAE", "umt": "UMT", "tf": "TimeSformer"},
    "k_fixed": {3938: 4, 5872: 11},   # 15/12 user: own tubelet (spreads) / last frame (flattens), not the size-rule k
    "styles": ("-", "--", ":"), "markers": ("o", "s", "^"),
    "out": ROOT / "outputs/analysis/pe_spectrum/frozen_profiles"}


def profiles(m, L, lats):
    """Real (frames, n) and frozen (k, frames, n) clip-mean profiles on common clips; frozen divided by layer shift."""
    ids, R, base = P.load_cond(m, L, None); R = R[:, :, lats]
    runs = [(i, f[:, :, lats], lay) for i, f, lay in (P.load_cond(m, L, k) for k in range(P.CFG["n_k"][m]))]
    com = sorted(set(ids).intersection(*[set(r[0]) for r in runs]))
    pick = lambda a, r: a[[r.index(c) for c in com]]
    F = np.stack([pick(f, i).mean(0) / (lay / base) for i, f, lay in runs])
    return pick(R, ids).mean(0), F


def worst_k(r, f):
    """Spectrum size rule: k with the largest |log2 frozen/real| clip total."""
    with np.errstate(divide="ignore"):
        w = np.abs(np.log2(np.clip(f.sum(1) / r.sum(), P.CFG["r_floor"], None)))
    return int(np.argmax(w)), f.sum(1) / r.sum()


def plot_row(axl, axr, m, rows):
    """One backbone: real PE left, frozen PE right; each feature / its own real-PE peak, so both panels share y."""
    for j, (L, lat, label, col, r, f, k, ratio) in enumerate(rows):
        x, top, st = np.arange(len(r)), r.max(), dict(color=col, lw=2, ls=CFG["styles"][j], marker=CFG["markers"][j], ms=4)
        axl.plot(x, r / top, label=f"L{L} #{lat} ({label})", **st)
        axr.plot(x, f / top, mfc="white", label=f"L{L} #{lat}: frozen at k={k} (total ×{ratio:.2f})", **st)
    for ax, t in ((axl, "real PE"), (axr, "time PE frozen")):
        ax.set_title(f"{CFG['names'][m]}, {t}", fontsize=9); ax.set_xticks(x); ax.tick_params(labelsize=7)
        ax.set_xlabel("tubelet" if m == "vm" else "frame", fontsize=8); ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    axl.set_ylabel("activation / real-PE peak", fontsize=8)


def main():
    CFG["out"].mkdir(parents=True, exist_ok=True)
    rows = {m: [] for m in CFG["names"]}
    for m, L in dict.fromkeys((m, L) for m, L, *_ in CFG["picks"]):
        sel = [p for p in CFG["picks"] if p[:2] == (m, L)]
        R, F = profiles(m, L, [p[2] for p in sel])
        for j, (_, _, lat, label, col) in enumerate(sel):
            kw, ratio = worst_k(R[:, j], F[:, :, j]); k = CFG["k_fixed"].get(lat, kw)
            rows[m].append((L, lat, label, col, R[:, j], F[k, :, j], k, ratio[k]))
            print(f"{m} L{L} #{lat}: k={k} (size-rule k={kw}), frozen/real total x{ratio[k]:.2f}", flush=True)
    fig, axs = plt.subplots(3, 2, figsize=(7.5, 10), sharey="row")
    for (axl, axr), m in zip(axs, ("vm", "umt", "tf")):
        plot_row(axl, axr, m, rows[m])
    fig.tight_layout(h_pad=1.5)
    out = CFG["out"] / "frozen_pe_profiles_grid"
    fig.savefig(f"{out}.png", dpi=200); fig.savefig(f"{out}.pdf"); plt.close(fig)
    print(f"-> {out}.png / .pdf")


if __name__ == "__main__":
    main()
