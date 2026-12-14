"""30/11/26: VM two clocks (PE spikes / spectrum arms vs in-tubelet motion) in logit terms, next to the 27/11 top-1
table (outputs/analysis/spectrum_meanproj_readout/vm_dup_interaction.py). Same clips: VM raw-correct on R.
Per clip, vs the unedited R pass: d true-class logit and d margin (true minus best other), for dup alone
(Dup0 / Dup1 averaged), arm alone (R input) and both (dup + arm). Logits add, so the no-interaction
prediction is d_dup + d_arm; interaction = d_both - (d_dup + d_arm). Clip -> class mean -> mean over the
35 classes; class bootstrap CI (2,000, seed 0) on the interaction, and on its temporal - static difference.
Usage: uv run python src/stage3_analysis/vm_dup_logit_interaction.py"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "outputs/analysis"
V = os.environ.get("V", "")   # 14/12: V=_rerun -> true mean-projection runs (the 27/11 plain-VM run was subtraction)
CFG = {"normal": A / f"vm_spectrum_ablation_meanproj{V}_L{{L}}/per_clip_logits.parquet",
       "dup": A / f"vm_spectrum_ablation_meanproj_dup{V}_L{{L}}/per_clip_logits.parquet",
       "layers": (5, 7, 9), "n_boot": 2000, "seed": 0,
       "out": A / f"spectrum_meanproj_readout/vm_dup_logit_interaction{V}.csv"}


def clip_measures(path):
    """per_clip_logits -> one row per clip x condition x arm with true logit and margin (true - best other)."""
    d = pd.read_parquet(path)
    lg, y = d.filter(like="lg_").to_numpy("float32").copy(), d.class_id.to_numpy()   # copy: writable
    true = lg[np.arange(len(y)), y]
    lg[np.arange(len(y)), y] = -np.inf
    keep = ["clip_id", "class_id", "sl_label", "condition", "arm", "base_correct"]
    return d[keep].assign(logit=true, margin=true - lg.max(1))


def deltas(n, u, arm, value):
    """Per clip (indexed by clip_id): d_dup, d_arm, d_both vs the unedited R pass; dup rows averaged over Dup0 / Dup1."""
    r0 = n[n.arm == "baseline"].set_index("clip_id")[value]
    pick = lambda d, a: d[d.arm == a].groupby("clip_id")[value].mean()
    out = pd.DataFrame(dict(d_dup=pick(u, "baseline") - r0, d_arm=pick(n, arm) - r0, d_both=pick(u, arm) - r0))
    return out.assign(interaction=out.d_both - out.d_dup - out.d_arm)


def summarise(per_clip, clip_class, class_label, rng, cfg):
    """Clip -> class means -> mean over classes, CI on interaction and on its temporal - static gap."""
    cls = per_clip.groupby(clip_class.reindex(per_clip.index).to_numpy()).mean()
    t = (class_label.reindex(cls.index) == "temporal").to_numpy(); v = cls.interaction.to_numpy()
    B = rng.integers(0, len(v), (cfg["n_boot"], len(v)))
    gap = [v[b][t[b]].mean() - v[b][~t[b]].mean() for b in B]
    row = cls.mean().to_dict()
    row["inter_lo"], row["inter_hi"] = np.percentile(v[B].mean(1), [2.5, 97.5])
    row["inter_temporal"], row["inter_static"] = v[t].mean(), v[~t].mean()
    row["gap_ts"], (row["gap_lo"], row["gap_hi"]) = v[t].mean() - v[~t].mean(), np.percentile(gap, [2.5, 97.5])
    return row


def main(cfg):
    rng, rows = np.random.default_rng(cfg["seed"]), []
    for L in cfg["layers"]:
        n, u = clip_measures(str(cfg["normal"]).format(L=L)), clip_measures(str(cfg["dup"]).format(L=L))
        keep = set(n[(n.arm == "baseline") & (n.base_correct == 1)].clip_id)      # VM raw-correct on R (as top-1)
        n, u = n[n.clip_id.isin(keep)], u[u.clip_id.isin(keep)]
        meta = n[n.arm == "baseline"].set_index("clip_id")
        class_label = meta.drop_duplicates("class_id").set_index("class_id").sl_label
        for value in ("logit", "margin"):
            base = meta[value].groupby(meta.class_id).mean().mean()
            for arm in [a for a in n.arm.unique() if a not in ("baseline", "batch_base")]:
                r = summarise(deltas(n, u, arm, value), meta.class_id, class_label, rng, cfg)
                rows.append(dict(L=L, measure=value, arm=arm, n_clips=len(keep), R_value=base, **r))
    tab = pd.DataFrame(rows); tab.to_csv(cfg["out"], index=False)
    pd.set_option("display.width", 250)
    print(tab.round(2).to_string(index=False))


if __name__ == "__main__":
    main(CFG)
