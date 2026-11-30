"""30/11/26 audit: recompute the spectrum-ablation headline numbers straight from per_clip_logits.parquet (no
summarise code reused) and compare them with the gate_*/summary_sl_accuracy.csv tables on disk.
d_acc = 174-way top-1 with the arm minus top-1 at batch_base, per clip; class mean; then mean over SL-35 classes.
Order use = Spearman rho over the 35 classes of (-class d_acc) with the model's own shuffle drop (point value only).
PRIMARY = raw-stream mean projection (no SAE splice: TF's time signal is concentrated, so the splice alone costs it
~13 pt). UMT spliced runs are printed separately as SECONDARY (comparison only).
Usage: uv run python src/stage3_analysis/results_audit/spectrum_ablation_check.py"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "outputs/analysis"
AP = {"umt": ("dfa_mass_delta_umt/dfa_mass_delta_umt_ssv2_all174_thrfix_l9_job7ep_k64.parquet", "correct_C"),
      "vm": ("dfa_mass_delta_vm_c1/dfa_mass_delta_vm_c1_ssv2_all174_thrfix_l9_job7ep_k64.parquet", "correct_C1"),
      "tf": ("dfa_mass_delta_tf/dfa_mass_delta_tf_ssv2_all174_thrfix_l9_job9_k64.parquet", "correct_C")}
CFG = {"runs": {f"{m}{tag}_L{L}": (m, f"{m}_spectrum_ablation_{d}_L{L}", "base")       # primary: raw stream
                for m, tag, d in (("umt", "", "meanproj"), ("vm", "", "meanproj"), ("vm", "_dup", "meanproj_dup"),
                                  ("tf", "", "meanproj")) for L in (5, 7, 9)}
       | {f"umt_splice_L{L}": ("umt", f"umt_spectrum_ablation_L{L}_splice", "ref") for L in (5, 7, 9)},  # secondary
       "ap": AP, "tol": 1e-6, "out": A / "results_audit"}


def class_dacc(run, gate):
    """per_clip_logits -> (class x arm table of mean d top-1, SL label per class, clips kept by the gate)."""
    d = pd.read_parquet(A / run / "per_clip_logits.parquet")
    lg, y = d.filter(like="lg_").to_numpy("float32"), d.class_id.to_numpy()
    d["correct"], d["true_logit"] = (lg.argmax(1) == y).astype(float), lg[np.arange(len(y)), y]
    out = []
    for v in ("correct", "true_logit"):                  # d top-1 and d true-class logit, both vs batch_base
        wide = d.pivot_table(index=["clip_id", "condition"], columns="arm", values=v)
        meta = d[d.arm == "baseline"].set_index(["clip_id", "condition"]).loc[wide.index]
        keep = (meta[f"{gate}_correct"] == 1).to_numpy()
        delta = wide.sub(wide["batch_base"], axis=0)[keep].drop(columns=["baseline", "batch_base"])
        out.append(delta.groupby(meta.class_id.to_numpy()[keep]).mean())
    sl = meta.drop_duplicates("class_id").set_index("class_id").sl_label.loc[out[0].index]
    return out[0], out[1], sl, int(keep.sum())


def shuffle_drop(model, cfg):
    """class_id -> % of R-correct clips wrong after the model's own shuffle (UMT / TF C, VM C1)."""
    f, col = cfg["ap"][model]
    d = pd.read_parquet(A / f, columns=["class_id", col])
    return 100 * (1 - d.groupby("class_id")[col].mean())


def check_run(name, model, run, gate, cfg):
    """One run: per arm, recomputed temporal / static / all-class d top-1 (pt), order use rho, diff vs summary on disk."""
    cls, clg, sl, kept = class_dacc(run, gate)
    disk = pd.read_csv(A / run / f"gate_{gate}" / "summary_sl_accuracy.csv").set_index("arm")
    shuf = shuffle_drop(model, cfg).loc[cls.index]
    rows = []
    for arm in cls.columns:
        t, s = cls.loc[sl == "temporal", arm].mean(), cls.loc[sl == "static", arm].mean()
        diff = max(abs(t - disk.at[arm, "mean_temporal"]), abs(s - disk.at[arm, "mean_static"]))
        rows.append(dict(run=name, gate=gate, kept=kept, arm=arm, temporal=100 * t, static=100 * s,
                         all35=100 * cls[arm].mean(), gap=100 * (t - s), order_rho=spearmanr(-cls[arm], shuf)[0],
                         order_rho_logit=spearmanr(-clg[arm], shuf)[0],
                         max_diff_vs_disk=diff, match=diff < cfg["tol"]))
    return rows


def disk_rho(run, gate, measure):
    """order_use.csv on disk (d_acc or d_logit measure) -> arm: rho_shuffle, for the cross-check."""
    o = pd.read_csv(A / run / f"gate_{gate}" / "order_use.csv")
    return o[o.measure == measure].set_index("arm").rho_shuffle


def show(tab, value, arms, title):
    """Rows = arm, columns = run; one formatted cell per value."""
    p = tab[tab.arm.isin(arms)].pivot(index="arm", columns="run", values=value).reindex(arms)
    raw = [c for c in tab.run.unique() if "splice" not in c]
    print(f"\n== {title} — PRIMARY, raw stream\n" + p[raw].to_string())
    print(f"-- secondary, UMT spliced\n" + p[[c for c in tab.run.unique() if c not in raw]].dropna(how="all").to_string())


def main(cfg):
    rows = []
    for name, (model, run, gate) in cfg["runs"].items():
        r = pd.DataFrame(check_run(name, model, run, gate, cfg))
        r["rho_diff_vs_disk"] = np.maximum((r.order_rho - r.arm.map(disk_rho(run, gate, "d_acc"))).abs(),
                                           (r.order_rho_logit - r.arm.map(disk_rho(run, gate, "d_logit"))).abs())
        rows.append(r)
    tab = pd.concat(rows, ignore_index=True)
    cfg["out"].mkdir(parents=True, exist_ok=True); tab.to_csv(cfg["out"] / "spectrum_ablation_check.csv", index=False)
    pd.set_option("display.width", 250)
    tab["t/s"] = tab.temporal.round().astype(int).astype(str) + "/" + tab.static.round().astype(int).astype(str)
    arms = [f"s{s}_{x}" for x in (10, 5) for s in range(1, 6)] + ["time_all"]
    show(tab, "t/s", arms, "d top-1 temporal / static (pt)")
    tab = tab.round({"all35": 1, "order_rho": 2, "order_rho_logit": 2})
    show(tab, "all35", arms, "mean d top-1 over SL-35 classes (pt)")
    show(tab, "order_rho", arms, "order use: rho(-class d top-1, own shuffle drop)")
    show(tab, "order_rho_logit", arms, "order use: rho(-class d true logit, own shuffle drop) = measure quoted in findings")
    print("\n== clips kept by gate\n" + tab.drop_duplicates("run").set_index("run").kept.to_string())
    bad = tab[~tab.match | (tab.rho_diff_vs_disk > 1e-6)]
    print(f"\nCHECK vs disk: {len(tab)} arm rows, {len(bad)} mismatches (max d_acc diff {tab.max_diff_vs_disk.max():.2e}, "
          f"max rho diff {tab.rho_diff_vs_disk.max():.2e})")


if __name__ == "__main__":
    main(CFG)
