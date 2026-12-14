"""14/12/26: TF timing set vs the rest (tf_timing_vs_rest_arms.py), raw-stream mean projection, gate_base.
Per layer x arm: order-use rho (per-class removal damage -d_logit vs shuffle logit drop, as seg_order_use_heatmap.py)
and mean damage over the 35 classes, each with a 2,000 class-bootstrap 95% CI (seed 0).
Out: outputs/analysis/shuffle_logit_order_use/tf_timing_vs_rest.csv
Usage: uv run python src/stage3_analysis/tf_timing_vs_rest_readout.py"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

A = "outputs/analysis"
CFG = {"runs": A + "/tf_spectrum_ablation_meanproj_timing_L{L}/gate_base/summary_by_class.csv",
       "shuffle": A + "/shuffle_logit_order_use/tf_shuffle_by_class.csv", "layers": (5, 7, 9),
       "arms": ("time_all", "ctrl_ap"), "n_boot": 2000, "seed": 0,
       "out": A + "/shuffle_logit_order_use/tf_timing_vs_rest.csv"}


def boot(x, y, rng, n):
    """rho(x, y) and mean(y), each with a class-bootstrap 95% CI."""
    idx = rng.integers(0, len(x), (n, len(x)))
    rb = [spearmanr(x[i], y[i])[0] for i in idx]
    return (spearmanr(x, y)[0], *np.percentile(rb, [2.5, 97.5]), y.mean(), *np.percentile(y[idx].mean(1), [2.5, 97.5]))


def main(cfg):
    s = pd.read_csv(cfg["shuffle"]).set_index("class_id").shuffle_logit_drop
    rows = []
    for L in cfg["layers"]:
        t = pd.read_csv(cfg["runs"].format(L=L))
        for arm in cfg["arms"]:
            g = t[t.arm == arm].set_index("class_id")
            r = boot(s[g.index].to_numpy(), -g.d_logit.to_numpy(), np.random.default_rng(cfg["seed"]), cfg["n_boot"])
            rows.append(dict(L=L, arm=arm, n_classes=len(g), **dict(zip(["rho", "rho_lo", "rho_hi", "damage", "dmg_lo", "dmg_hi"], r))))
    d = pd.DataFrame(rows).round(3)
    d.to_csv(cfg["out"], index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main(CFG)
