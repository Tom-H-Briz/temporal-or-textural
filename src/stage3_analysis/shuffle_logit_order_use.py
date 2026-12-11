"""11/12/26: order use on the logit, so it matches the s1 removal measure (d_logit). Per backbone, baseline rows of a
CONDS=R+C (VM R+C1) run: per class, mean over R-correct clips of true-class logit under shuffle minus on R. Check:
shuffle accuracy here must track the raw model's full-val shuffle accuracy (stage1 per-class files). NB the AP file's
correct_C (the paper's old order use, flip_ap) is the SAE-SPLICED model's (dfa_engine splices), so it is not a check. Then Spearman of the logit
shuffle drop against s1 removal d_logit at 5% / 10%, L5 / L7 / L9, class-bootstrap CI.
Usage: uv run python src/stage3_analysis/shuffle_logit_order_use.py"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

A = Path(__file__).resolve().parents[2] / "outputs/analysis"
CFG = {"models": {"umt": ("C", "dfa_mass_delta_umt/dfa_mass_delta_umt_ssv2_all174_thrfix_l9_job7ep_k64.parquet"),
                  "vm": ("C1", "dfa_mass_delta_vm_c1/dfa_mass_delta_vm_c1_ssv2_all174_thrfix_l9_job7ep_k64.parquet"),
                  "tf": ("C", "dfa_mass_delta_tf/dfa_mass_delta_tf_ssv2_all174_thrfix_l9_job9_k64.parquet")},
       "full_val": {"umt": "stage1_class_selection_UMT_ssv2/per_class_accuracy_UMT_ssv2_C.csv",
                    "vm": "stage1_class_selection_VM_ssv2/per_class_accuracy_VM_ssv2_C1.csv",
                    "tf": "stage1_class_selection_TF/per_class_accuracy_TF_C.csv"},
       "shuffle_run": "{m}_shuffle_baseline",
       "ablation_runs": {"umt": [("umt", ""), ("umt", "15")], "vm": [("vm", ""), ("vm+dup", "_dup"), ("vm", "15")], "tf": [("tf", ""), ("tf", "15")]},   # 11/12: "15" = 15% run dir
       "ablation_run": "{m}_spectrum_ablation_meanproj{dup}_L{L}/gate_base",
       "arms": {"umt": ("s1_5", "s1_10", "s1_15"), "vm": ("s1_5", "s1_10", "s1_15"), "tf": ("s1_5", "s1_10", "s1_15", "time_all")}, "layers": (5, 7, 9), "n_boot": 2000, "seed": 0, "out": A / "shuffle_logit_order_use"}


def shuffle_by_class(m, cfg):
    """class_id -> shuffle logit drop (positive = logit falls), flip rate here and in the AP file."""
    cond, ap = cfg["models"][m]
    d = pd.read_parquet(A / cfg["shuffle_run"].format(m=m) / "per_clip_logits.parquet")
    d = d[d.arm == "baseline"]
    lg = lambda c: d[d.condition == c].set_index("clip_id")
    r, c = lg("R"), lg(cond).reindex(lg("R").index)
    true = lambda t: t.apply(lambda row: float(row[f"lg_{int(row.class_id):03d}"]), axis=1)
    pred = lambda t: t.filter(like="lg_").to_numpy(float).argmax(1)
    keep = (pred(r) == r.class_id.to_numpy())                     # R-correct gate, as the ablation tables
    t = pd.DataFrame({"class_id": r.class_id, "drop": true(r) - true(c),
                      "flip": pred(c) != r.class_id.to_numpy()})[keep]
    out = t.groupby("class_id").agg(shuffle_logit_drop=("drop", "mean"), flip_here=("flip", "mean"))
    out["acc_shuf_here"] = pd.Series(pred(c) == r.class_id.to_numpy(), index=r.class_id.to_numpy()).groupby(level=0).mean()
    fv = pd.read_csv(A.parent / cfg["full_val"][m]).set_index("class_id").accuracy
    out["acc_shuf_full_val"] = fv.reindex(out.index)
    apd = pd.read_parquet(A / ap, columns=["class_id", f"correct_{cond}"])
    out["flip_ap"] = 1 - apd.groupby("class_id")[f"correct_{cond}"].mean()
    return out


def rho_ci(x, y, cfg):
    """Spearman and 95% class-bootstrap CI."""
    rng, n = np.random.default_rng(cfg["seed"]), len(x)
    bs = [spearmanr(x[i], y[i])[0] for i in (rng.integers(0, n, n) for _ in range(cfg["n_boot"]))]
    return spearmanr(x, y)[0], *np.nanpercentile(bs, [2.5, 97.5])


def main(cfg):
    cfg["out"].mkdir(exist_ok=True); rows = []
    for m in cfg["models"]:
        s = shuffle_by_class(m, cfg); s.to_csv(cfg["out"] / f"{m}_shuffle_by_class.csv")
        print(f"{m}: check, shuffle acc here vs raw full val r = {s.acc_shuf_here.corr(s.acc_shuf_full_val):.3f}")
        for (name, dup), L in ((r, L) for r in cfg["ablation_runs"][m] for L in cfg["layers"]):
            t = pd.read_csv(A / cfg["ablation_run"].format(m=m, dup=dup, L=L) / "summary_by_class.csv")
            for arm in (a for a in cfg["arms"][m] if a in set(t.arm)):   # each run holds only its own arms
                g = t[t.arm == arm].set_index("class_id").join(s)
                for x in ("shuffle_logit_drop", "flip_ap"):        # new logit order use vs the old accuracy one
                    rho, lo, hi = rho_ci(g[x].to_numpy(), -g.d_logit.to_numpy(), cfg)
                    rows.append(dict(model=name, layer=L, arm=arm, order_use=x, rho=rho, lo=lo, hi=hi))
    o = pd.DataFrame(rows).round(3); o.to_csv(cfg["out"] / "order_use_rho.csv", index=False)
    print(o.to_string(index=False))


if __name__ == "__main__":
    main(CFG)
