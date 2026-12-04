"""04/12/26: readout of the VM all-class mechanism ablation (vm_mechanism_arms.py; run dir vm_mechanism_L5_meanproj,
R only, 1,640 R-correct clips = 10 x 164 classes). Measures (existing): top-1 kept and -dlogit of the true class,
real - control (m_X_5 -> m_ctrl_5, m_X_6 -> m_ctrl_6, m_all_6 -> m_all_6_ctrl), clip-bootstrap 95% CIs; product-of-
singles check; per class: real - control vs stage-1 C1 / Rev top-1 drop (Spearman), split-half reliability, template
families. Writes outputs/analysis/vm_mechanism_arms/{pooled,per_class,class_corr,families}.csv.
Usage: uv run python src/stage3_analysis/vm_mechanism_analyse.py"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "outputs/stage1_class_selection_VM_ssv2"
CFG = dict(run=ROOT / "outputs/analysis/vm_mechanism_L5_meanproj", out=ROOT / "outputs/analysis/vm_mechanism_arms",
           cmp=S / "comparison.csv", rev=S / "per_class_accuracy_VM_ssv2_Rev.csv", n_boot=1000, seed=0,
           ctrl={**{f"m_{k}_{lv}": f"m_ctrl_{lv}" for k in ("spk", "pe", "tub") for lv in "56"}, "m_all_6": "m_all_6_ctrl"},
           families={"Putting": r"^Putting", "Pretending": r"^Pretending", "camera": r"camera",
                     "left/right": r"left|right", "up/down": r"\bup\b|down|upwards|downwards",
                     "colliding/falling": r"collid|fall|drop|roll"})


def load():
    """(arm names, true class per clip, -dlogit (clips, arms), top-1 kept 0/1 (clips, arms)) on finished clips."""
    d = CFG["run"]; ok = np.load(d / "done_R.npy").astype(bool)
    lg = np.load(d / "logits_R.npy", mmap_mode="r")[ok].astype(np.float32)
    y = pd.read_csv(d / "clips.csv").class_id.values[ok]; arms = pd.read_csv(d / "arms.csv").arm.tolist()
    assert arms[0] == "baseline", arms
    tl = lg[np.arange(len(y)), :, y]
    return arms, y, -(tl - tl[:, [0]]), (lg.argmax(-1) == y[:, None]).astype(np.float32)


def ci(v, boots):
    """Mean and clip-bootstrap 95% CI."""
    b = [v[i].mean() for i in boots]
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def pooled(arms, dl, kept):
    """Per arm: raw top-1 / -dlogit, and real - control with CIs (control rows: raw only)."""
    rng = np.random.default_rng(CFG["seed"]); boots = [rng.integers(0, len(dl), len(dl)) for _ in range(CFG["n_boot"])]
    rows = []
    for j, a in enumerate(arms[2:], 2):
        r = dict(arm=a, top1=100 * kept[:, j].mean(), neg_dlogit=dl[:, j].mean())
        if a in CFG["ctrl"]:
            c = arms.index(CFG["ctrl"][a])
            for name, v in (("dlogit", dl[:, j] - dl[:, c]), ("top1", 100 * (kept[:, j] - kept[:, c]))):
                m, lo, hi = ci(v, boots); r.update({f"{name}_vs_ctrl": m, f"{name}_lo": lo, f"{name}_hi": hi})
        rows.append(r)
    t = pd.DataFrame(rows).round(3)
    single = np.prod([kept[:, arms.index(f"m_{k}_6")].mean() for k in ("spk", "pe", "tub")])
    print(f"top-1 kept, all_6 {kept[:, arms.index('m_all_6')].mean():.3f} vs product of 6.3% singles {single:.3f}")
    return t


def adj(arms, dl):
    """Per-clip real - control -dlogit, one column per controlled arm."""
    return pd.DataFrame({a: dl[:, arms.index(a)] - dl[:, arms.index(c)] for a, c in CFG["ctrl"].items()})


def per_class(arms, y, dl, kept):
    """Per class: real - control -dlogit per arm, top-1 kept with all_6, stage-1 C1 / Rev top-1 drop, template."""
    pc = adj(arms, dl).assign(c=y).groupby("c").mean()
    pc["kept_all_6"] = 100 * pd.Series(kept[:, arms.index("m_all_6")]).groupby(y).mean()
    cmp = pd.read_csv(CFG["cmp"]).set_index("class_id"); rev = pd.read_csv(CFG["rev"]).set_index("class_id")
    pc["c1_drop"] = -cmp.delta_C1_minus_R.reindex(pc.index)
    pc["rev_drop"] = (cmp.accuracy_R - rev.accuracy.reindex(cmp.index)).reindex(pc.index)
    pc["template"] = cmp.template.reindex(pc.index)
    return pc


def class_corr(arms, y, dl, pc):
    """Per controlled arm: Spearman of per-class cost with C1 / Rev drop; split-half (5 vs 5 clips per class)."""
    a = adj(arms, dl).assign(c=y)
    a["h"] = a.groupby("c").cumcount() % 2                 # alternate clips within class -> two halves of 5
    h = a.groupby(["h", "c"]).mean()
    rows = [dict(arm=k, rho_c1=spearmanr(pc[k], pc.c1_drop)[0], rho_rev=spearmanr(pc[k], pc.rev_drop)[0],
                 split_half=spearmanr(h.loc[0][k], h.loc[1][k])[0]) for k in CFG["ctrl"]]
    return pd.DataFrame(rows).round(3)


def families(pc):
    """Mean per-class cost by template family (word match; camera classes kept out of left/right and up/down)."""
    cam = pc.template.str.contains("camera")
    rows = []
    for n, p in CFG["families"].items():
        s = pc.template.str.contains(p)
        if n in ("left/right", "up/down"):
            s = s & ~cam
        rows.append(dict(family=n, n=int(s.sum()), **pc.loc[s, list(CFG["ctrl"])].mean().round(3)))
    rows.append(dict(family="all", n=len(pc), **pc[list(CFG["ctrl"])].mean().round(3)))
    return pd.DataFrame(rows)


def main():
    arms, y, dl, kept = load()
    pc = per_class(arms, y, dl, kept)
    out = {"pooled": pooled(arms, dl, kept), "per_class": pc.round(3), "class_corr": class_corr(arms, y, dl, pc),
           "families": families(pc)}
    CFG["out"].mkdir(parents=True, exist_ok=True)
    for k, t in out.items():
        t.to_csv(CFG["out"] / f"{k}.csv"); print(f"\n{k}\n{t.to_string() if k != 'per_class' else ''}")
    for k in ("m_spk_6", "m_pe_6", "m_tub_6", "m_all_6"):
        print(f"\ntop 10 classes, {k}"); print(pc.sort_values(k, ascending=False).head(10)[["template", k, "c1_drop"]].to_string())


if __name__ == "__main__":
    main()
