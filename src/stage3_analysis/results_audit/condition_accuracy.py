"""30/11/26 audit: top-1 of each backbone under every input condition that has been run (no SAE anywhere).
Part 1 = full SSv2 val per-class files: R real, A midpoint frame repeated, B first/last frame, C frame shuffle,
C1 VM tubelet-safe shuffle. Part 2 = the 1,400 SL-35 clips of the ablation runs (baseline rows): R, VM Dup0 / Dup1.
Usage: uv run python src/stage3_analysis/results_audit/condition_accuracy.py"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
O = ROOT / "outputs"
CFG = {"files": {"UMT": {c: O / f"stage1_class_selection_UMT_ssv2/per_class_accuracy_UMT_ssv2_{c}.csv"
                         for c in ("R", "R_recheck", "Rev", "C", "A")},
                 "VM": {c: O / f"stage1_class_selection_VM_ssv2/per_class_accuracy_VM_ssv2_{c}.csv"
                        for c in ("R", "R_recheck", "Rev", "Rev1", "C", "C1", "A")},
                 "TF": {c: O / f"stage1_class_selection_TF/per_class_accuracy_TF{'' if c == 'R' else '_' + c}.csv"
                        for c in ("R", "R_recheck", "Rev", "C", "A", "B")}},   # 30/11: Rev / Rev1 / R_recheck from perturb_accuracy_rev.py
       "sl": O / "Laura_SL/accuracy_SL_subset.csv",
       "runs": {"UMT": "umt_spectrum_ablation_meanproj_L5", "VM": "vm_spectrum_ablation_meanproj_L5",
                "VM dup": "vm_spectrum_ablation_meanproj_dup_L5", "TF": "tf_spectrum_ablation_meanproj_L5"},
       "out": O / "analysis/results_audit"}


def full_val(cfg):
    """Part 1: per model x condition, pooled top-1 (%) on all 174 classes and on SL-35 temporal / static."""
    sl = pd.read_csv(cfg["sl"])[["class_id", "category"]]
    rows = []
    for model, files in cfg["files"].items():
        for cond, f in files.items():
            if not f.exists():                               # not run / not synced yet
                rows.append(dict(model=model, condition=cond, file="PENDING " + f.name)); continue
            d = pd.read_csv(f).merge(sl, on="class_id", how="left")
            acc = lambda x: round(100 * x.correct.sum() / x.total.sum(), 1)
            rows.append(dict(model=model, condition=cond, all174=acc(d), sl_temporal=acc(d[d.category == "temporal"]),
                             sl_static=acc(d[d.category == "static"]), n_clips=int(d.total.sum()), file=f.name))
    return pd.DataFrame(rows)


def sl35_clips(cfg):
    """Part 2: raw top-1 (%) of each model's unedited forward pass (baseline arm) on the 1,400 SL-35 clips."""
    rows = []
    for name, run in cfg["runs"].items():
        d = pd.read_parquet(O / "analysis" / run / "per_clip_logits.parquet").query("arm == 'baseline'")
        lg = d.filter(like="lg_").to_numpy("float32")
        d = d.assign(correct=(lg.argmax(1) == d.class_id.to_numpy()))
        for cond, g in d.groupby("condition"):
            by = g.groupby("sl_label").correct.mean()
            rows.append(dict(model=name, condition=cond, sl35=round(100 * g.correct.mean(), 1),
                             temporal=round(100 * by.temporal, 1), static=round(100 * by.static, 1),
                             n_clips=len(g), stored_base_correct_agrees=bool((g.base_correct == g.correct).all())))
    return pd.DataFrame(rows)


def clipset_guard(cfg):
    """Every condition file of every model must have the same per-class clip totals as UMT's R file (one fixed
    selection rule over validation.json), all 174 classes. No clip ids were saved, so this is the strongest check."""
    ref = pd.read_csv(cfg["files"]["UMT"]["R"]).set_index("class_id").total
    bad = []
    for model, files in cfg["files"].items():
        for cond, f in files.items():
            if f.exists():
                tot = pd.read_csv(f).set_index("class_id").total.reindex(ref.index)
                diff = tot[tot != ref]
                bad += [f"{model} {cond} class {c}: {t} vs {ref[c]}" for c, t in diff.items()]
    print(f"\nCLIP-SET GUARD: {len(ref)} classes, {int(ref.sum())} clips; {len(bad)} mismatching class totals")
    if bad:
        raise SystemExit("CLIP SET DIFFERS:\n" + "\n".join(bad))


def main(cfg):
    clipset_guard(cfg)
    cfg["out"].mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    for title, fn, fname in (("Full SSv2 val, top-1 % (pooled clips)", full_val, "condition_accuracy_fullval.csv"),
                             ("SL-35 1,400 clips, raw top-1 % (ablation-run baselines)", sl35_clips, "condition_accuracy_sl35.csv")):
        tab = fn(cfg)
        tab.to_csv(cfg["out"] / fname, index=False)
        print(f"\n== {title}\n{tab.to_string(index=False)}")
    fv = full_val(cfg).set_index(["model", "condition"])
    for m in cfg["files"]:                                   # R recheck must reproduce the R file on disk
        if (m, "R_recheck") in fv.index and pd.notna(fv.at[(m, "R_recheck"), "all174"]):
            print(f"R RECHECK {m}: on disk {fv.at[(m, 'R'), 'all174']} vs rerun {fv.at[(m, 'R_recheck'), 'all174']}")


if __name__ == "__main__":
    main(CFG)
