"""14/12/26 appendix table (expands the order-use heatmap): per backbone, the 10 SL-35 classes most hurt by shuffle (shuffle
logit drop, the heatmap's measure; unshuffled full-val acc > 50%,
>= 20 val clips; VM = C1 tubelet-pair shuffle) and, per class, in how many timing-removal cells it is also a top-10 damaged
class (-d_logit, gate_base; UMT / VM s1_k{5,10,20} x L5/7/9 on R = 9 cells, TF timing set x L5/7/9 = 3 cells).
Out: outputs/analysis/shuffle_logit_order_use/shuffle_ablation_class_table.{csv,md,tex}
Usage: uv run python src/stage3_analysis/shuffle_ablation_class_table.py"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
O, A = ROOT / "outputs", ROOT / "outputs/analysis"
CFG = {"acc": {"UMT": ("stage1_class_selection_UMT_ssv2/per_class_accuracy_UMT_ssv2_R.csv", "stage1_class_selection_UMT_ssv2/per_class_accuracy_UMT_ssv2_C.csv"),
               "VideoMAE": ("stage1_class_selection_VM_ssv2/per_class_accuracy_VM_ssv2_R.csv", "stage1_class_selection_VM_ssv2/per_class_accuracy_VM_ssv2_C1.csv"),
               "TimeSformer": ("stage1_class_selection_TF/per_class_accuracy_TF.csv", "stage1_class_selection_TF/per_class_accuracy_TF_C.csv")},
       "tag": {"UMT": "umt", "VideoMAE": "vm", "TimeSformer": "tf"},
       "cells": {"umt": [("umt_spectrum_ablation_meanproj_count_L{L}", f"s1_k{k}") for k in (5, 10, 20)],
                 "vm": [("vm_spectrum_ablation_meanproj_count_L{L}", f"s1_k{k}") for k in (5, 10, 20)],
                 "tf": [("tf_spectrum_ablation_meanproj_timing_L{L}", "time_all")]},
       "layers": (5, 7, 9), "min_acc": 0.5, "min_clips": 20, "top": 10,
       "out": A / "shuffle_logit_order_use/shuffle_ablation_class_table"}


def eligible(cfg, name):
    """SL-35 classes passing the accuracy / clip filters: unshuffled acc and the shuffle logit drop (heatmap measure)."""
    r = pd.read_csv(O / cfg["acc"][name][0]).set_index("class_id")
    s = pd.read_csv(A / f"shuffle_logit_order_use/{cfg['tag'][name]}_shuffle_by_class.csv").set_index("class_id")
    d = r[["template", "total", "accuracy"]].join(s.shuffle_logit_drop.rename("drop"), how="inner")
    return d[(d.accuracy > cfg["min_acc"]) & (d.total >= cfg["min_clips"])]


def ablation_tops(cfg, name, idx):
    """List of top-10 damaged class sets, one per timing-removal cell (layer x arm), over the eligible classes idx."""
    out = []
    for L in cfg["layers"]:
        for run, arm in cfg["cells"][cfg["tag"][name]]:
            t = pd.read_csv(A / run.format(L=L) / "gate_base/summary_by_class.csv").query("arm == @arm").set_index("class_id")
            out.append(set((-t.d_logit.reindex(idx)).nlargest(cfg["top"]).index))
    return out


def table(cfg):
    """One row per (backbone, shuffle top-10 class): accuracies, drop, and 'also top-10 under timing removal' in x / n cells."""
    rows, notes = [], []
    for name in cfg["acc"]:
        d = eligible(cfg, name)
        tops, top = ablation_tops(cfg, name, d.index), d.nlargest(cfg["top"], "drop")
        for c, r in top.iterrows():
            rows.append(dict(backbone=name, class_id=c, template=r.template, acc=round(r.accuracy, 2),
                             shuffle_logit_drop=round(r["drop"], 2), also_top10=f"{sum(c in t for t in tops)}/{len(tops)}"))
        ov = [len(set(top.index) & t) for t in tops]
        notes.append(f"{name}: {len(d)} eligible classes; overlap per cell {min(ov)}-{max(ov)} of 10 "
                     f"(mean {sum(ov) / len(ov):.1f}), chance {cfg['top'] ** 2 / len(d):.1f}")
    return pd.DataFrame(rows), notes


def main(cfg):
    t, notes = table(cfg)
    t.to_csv(f"{cfg['out']}.csv", index=False)
    m = t.drop(columns="class_id").astype(str)                            # plain markdown (no tabulate dependency)
    md = "\n".join(["| " + " | ".join(m.columns) + " |", "|" + "---|" * m.shape[1]] + ["| " + " | ".join(r) + " |" for r in m.values])
    md += "\n\n" + "\n".join(f"- {n}" for n in notes)
    Path(f"{cfg['out']}.md").write_text(md + "\n")
    tex = t.drop(columns="class_id").rename(columns={"template": "class", "shuffle_logit_drop": "shuffle logit drop",
                                                      "also_top10": "also top-10 (timing removal)"})
    Path(f"{cfg['out']}.tex").write_text(tex.to_latex(index=False, escape=True, column_format="llrrr", float_format="%.2f"))
    print(md)


if __name__ == "__main__":
    main(CFG)
