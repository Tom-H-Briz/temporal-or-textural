"""09/12/26: s1 position profiles, VM vs UMT, L5. Share of each latent's total activation at each clip position,
mean over correctly classified SL-35 clips (raw stream). Selection rule: s1 10% arm, split into position-locked
(max share >= LOCK) and other; top N by AP from each. Appendix figure: every locked latent in the arm.
Usage: uv run python src/stage3_analysis/visualisation/s1_position_profiles.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "outputs/analysis"
CFG = {"L": 5, "arm": "s1_10", "lock": 0.95, "n_per_group": {"vm": 3, "umt": 5}, "out": A / "s1_position_profiles",
       "size_main": (6.5, 2.5), "size_app": (3.3, 2.2),
       "colors": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6b4fbb"]}


def shares(model):
    """Latent x position share of activation, mean over correct clips; latents in AP order (sets file order)."""
    s = pd.read_csv(A / f"{model}_spectrum_ablation/sets_L{CFG['L']}.csv")
    f = s[s.arm == CFG["arm"]].feature.values
    lg = pd.read_parquet(A / f"{model}_spectrum_ablation_meanproj_L{CFG['L']}/per_clip_logits.parquet",
                         columns=["clip_id", "base_correct"]).drop_duplicates("clip_id")
    ok = set(lg.clip_id[lg.base_correct.astype(bool)].astype(int))
    c = pd.read_csv(A / f"{model}_layer_pe_characterise_sl35/clips.csv")
    R = np.load(A / f"{model}_layer_pe_characterise_sl35/L{CFG['L']}.npz")["R"]
    p = R[c.clip_id.isin(ok).values][:, :, f].astype(np.float32).mean(0).T
    print(f"{model}: {c.clip_id.isin(ok).sum()} correct clips, {len(f)} latents")
    return f, p / p.sum(1, keepdims=True)


def pick(model, sh):
    """Top N by AP among locked and among the rest (f is already AP-ordered)."""
    locked = sh.max(1) >= CFG["lock"]
    n = CFG["n_per_group"][model]
    return np.where(locked)[0][:n], np.where(~locked)[0][:n], locked


def panel(ax, f, sh, idx, locked, title, xlabel):
    """Shape-preserving curve per latent (PCHIP: no overshoot); locked = solid + light fill, other = dashed."""
    x = np.arange(sh.shape[1]); xs = np.linspace(0, x[-1], 200)
    for k, i in enumerate(idx):
        v = sh[i] / sh[i].max()                       # scaled to own peak: shape only
        c, y = CFG["colors"][k], PchipInterpolator(x, v)(xs)
        ax.plot(xs, y, "-" if locked[i] else "--", color=c, lw=1.3)
        ax.plot(x, v, "o", color=c, ms=2)
        if locked[i]:
            ax.fill_between(xs, y, color=c, alpha=0.15, lw=0)
    ax.set(title=title, xlabel=xlabel, xticks=x[::2] if len(x) > 8 else x, xlim=(-0.7, x[-1] + 0.7), ylim=(0, 1.05))
    ax.grid(axis="y", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, stem):
    """PDF for the paper (vector), PNG for viewing."""
    fig.savefig(f"{stem}.pdf"); fig.savefig(f"{stem}.png", dpi=300)


def main():
    out = CFG["out"]; out.mkdir(parents=True, exist_ok=True)
    D = {m: shares(m) for m in ("vm", "umt")}
    fig, axs = plt.subplots(1, 2, figsize=CFG["size_main"], sharey=True)
    for ax, m, xl in zip(axs, ("vm", "umt"), ("Tubelet (2 frames)", "Frame")):
        f, sh = D[m]; a, b, lk = pick(m, sh)
        panel(ax, f, sh, np.r_[a, b], lk, f"{m.upper()} L{CFG['L']} s1", xl)
        print(m, "plotted:", f[np.r_[a, b]], "| locked in arm:", f[lk])
    axs[0].set_ylabel("Activation / latent's own peak")
    key = [plt.Line2D([], [], color="#555", ls=s) for s in ("-", "--")]
    fig.legend(key, ["position-locked", "other"], loc="upper center", frameon=False, ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, out / "s1_profiles_main")
    f, sh = D["vm"]; lk = sh.max(1) >= CFG["lock"]
    fig, ax = plt.subplots(figsize=CFG["size_app"])
    panel(ax, f, sh, np.where(lk)[0], lk, f"VM L{CFG['L']} s1, position-locked", "Tubelet")
    ax.set_ylabel("Activation / latent's own peak")
    fig.tight_layout(); save(fig, out / "s1_profiles_vm_locked_all")
    rows = [dict(model=m, latent=int(l), locked=bool(s.max() >= CFG["lock"]), **{f"p{j}": v for j, v in enumerate(s)})
            for m, (f, sh) in D.items() for l, s in zip(f, sh)]
    pd.DataFrame(rows).to_csv(out / "s1_profiles.csv", index=False)


if __name__ == "__main__":
    main()
