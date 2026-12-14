"""14/12/26: readout of tf_highnorm_tokens.py. Per layer: token classes by norm / clip median (ordinary < 3x, middle 3-10x,
high >= 10x), whether high tokens stay high under the frozen time table, token time sensitivity = worst k of
|log2 (z total frozen_k / z total real)| (the spectrum's size, per token), and per arm the share of its latents' activation
on high-norm tokens. Out: outputs/analysis/tf_highnorm_tokens/{classes,latent_share}.csv + time_sens_hist.png
Usage: uv run python src/stage3_analysis/tf_highnorm_tokens_analyse.py"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CFG = {"dir": ROOT / "outputs/analysis/tf_highnorm_tokens", "layers": (5, 7, 9), "cuts": (3.0, 10.0), "eps": 1e-3,
       "frozen": [f"frozen{k}" for k in range(8)], "names": ("ordinary", "middle", "high")}


def token_class(norm, cfg):
    """(clips, 1568) norms -> 0 ordinary / 1 middle / 2 high by ratio to each clip's median norm."""
    r = norm / np.median(norm, axis=1, keepdims=True)
    return (r >= cfg["cuts"][0]).astype(int) + (r >= cfg["cuts"][1]).astype(int)


def time_sens(z, cfg):
    """(clips, 1568) worst-k |log2 frozen/real| of each token's total SAE activation (rows aligned across tables)."""
    real = z["zsum_full"] + cfg["eps"]
    for t in cfg["frozen"]:
        assert (z[f"row_{t}"] == z["row_full"]).all(), f"clip order differs in {t}"
    return np.max([np.abs(np.log2((z[f"zsum_{t}"] + cfg["eps"]) / real)) for t in cfg["frozen"]], axis=0)


def class_rows(z, L, cfg):
    """Per class: tokens per clip, median / p90 time sensitivity, and (high only) share still high under every freeze."""
    c, ts = token_class(z["norm_full"], cfg), time_sens(z, cfg)
    stay = np.mean([token_class(z[f"norm_{t}"], cfg) == 2 for t in cfg["frozen"]], axis=0)   # share of freezes still high
    rows = []
    for i, name in enumerate(cfg["names"]):
        m = c == i
        rows.append(dict(L=L, cls=name, per_clip=m.sum(1).mean(), ts_median=np.median(ts[m]), ts_p90=np.percentile(ts[m], 90),
                         still_high=stay[m].mean() if i == 2 else np.nan))
    return rows, c, ts


def latent_share(z, c, L):
    """Per kept latent: share of its total activation (normal time table, all clips) on high / middle tokens."""
    zk = z["zk_full"].astype(np.float32)                             # (clips, 1568, n)
    tot = zk.sum((0, 1))
    d = pd.DataFrame(dict(L=L, latent=z["latents"], arms=z["arms"], total=tot,
                          share_high=(zk * (c == 2)[..., None]).sum((0, 1)) / np.maximum(tot, 1e-9),
                          share_middle=(zk * (c == 1)[..., None]).sum((0, 1)) / np.maximum(tot, 1e-9)))
    return d


def arm_summary(lat):
    """Median share on high tokens per arm (a latent counts in every arm it belongs to)."""
    e = lat.assign(arm=lat.arms.str.split(";")).explode("arm")
    return e.groupby(["L", "arm"]).agg(n=("latent", "size"), share_high=("share_high", "median"),
                                       share_middle=("share_middle", "median")).round(3).reset_index()


def main(cfg):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows, lats = [], []
    fig, ax = plt.subplots(1, len(cfg["layers"]), figsize=(13, 3.4), squeeze=False)
    for a, L in zip(ax[0], cfg["layers"]):
        z = np.load(cfg["dir"] / f"L{L}.npz")
        r, c, ts = class_rows(z, L, cfg)
        rows += r; lats.append(latent_share(z, c, L))
        for i, name in enumerate(cfg["names"]):
            a.hist(ts[c == i], bins=np.linspace(0, 6, 61), density=True, histtype="step", lw=1.5, label=name)
        a.set_title(f"TF L{L}: token time sensitivity"); a.set_xlabel("worst-k |log2 frozen/real|"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(cfg["dir"] / "time_sens_hist.png", dpi=120)
    lat = pd.concat(lats); pd.DataFrame(rows).round(3).to_csv(cfg["dir"] / "classes.csv", index=False)
    lat.to_csv(cfg["dir"] / "latent_share.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False), "\n"); print(arm_summary(lat).to_string(index=False))


if __name__ == "__main__":
    main(CFG)
