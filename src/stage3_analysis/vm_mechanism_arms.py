"""04/12/26: VM all-class mechanism ablation, L5. Arms m_{spk,pe,tub}_{5,6}: spike / graded PE / tubelet pools
(routing_arms.pools) picked by AP to 5% and to 6.3% of layer AP (6.3% = the whole spike pool's share; there is no
10% level). Overlaps (pe & tub) sit in both. One timing-free control per level (m_ctrl_5 / m_ctrl_6) matched to the
MEAN total mass of that level's three arms; m_all_6 = union of the three 6.3% arms + its own control.
Clips: 10 VM R-correct val clips per class (any, seed 0); classes with < 10 are dropped.
Writes vm_clock_downstream_sets.json layer 5 m_* keys, vm_mechanism_clips.csv (tracked, for CLIPS_CSV) and
outputs/analysis/vm_mechanism_arms/arms_L5.csv.   Usage: uv run python src/stage3_analysis/vm_mechanism_arms.py"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "stage3_analysis")]
from routing_arms import CFG as RCFG, pools, timing, control

A = ROOT / "outputs/analysis"
CFG = dict(lo=0.05, per_class=10, seed=0, logits=ROOT / "outputs/stage1_class_selection_VM_ssv2/per_clip_logits_VM_ssv2_R_recheck.parquet",
           clips=ROOT / "src/stage3_analysis/vm_mechanism_clips.csv", out=A / "vm_mechanism_arms/arms_L5.csv")


def pick_to(h, tot, x):
    """Latents by AP descending until the arm holds x of layer AP (x = whole spike share takes the whole spike pool)."""
    c = h.ap.cumsum().values / tot
    assert c[-1] >= x - 1e-9, f"pool holds {c[-1]:.4f} < {x:.4f}"
    return h.latent.head(int(np.searchsorted(c, x - 1e-9) + 1)).astype(int).tolist()


def ctrl_to(target, mass, pool):
    """Timing-free latents added one at a time, each the one closest to the remaining mass gap, until total >= target
    (the top-up half of routing_arms.control). Returns (control, mass ratio vs target)."""
    c, rest = [], set(pool)
    while (gap := target - mass[c].sum()) > 0 and rest:
        j = min(rest, key=lambda j: abs(mass[j] - gap)); c.append(j); rest.discard(j)
    return c, mass[c].sum() / target


def build(g, s, mass, free):
    """{name: latents}: three arms per level, a mean-mass control per level, the 6.3% union + its control."""
    P, tot = pools("vm", g, s), g.ap.sum()
    xs = {"5": CFG["lo"], "6": P["spk"].ap.sum() / tot}
    arms = {}
    for lv, x in xs.items():
        for k in ("spk", "pe", "tub"):
            arms[f"m_{k}_{lv}"] = pick_to(P[k], tot, x)
        tgt = np.mean([mass[arms[f"m_{k}_{lv}"]].sum() for k in ("spk", "pe", "tub")])
        arms[f"m_ctrl_{lv}"] = ctrl_to(tgt, mass, free)[0]
    u = sorted(set().union(*(arms[f"m_{k}_6"] for k in ("spk", "pe", "tub"))))
    arms["m_all_6"], arms["m_all_6_ctrl"] = u, ctrl_to(mass[u].sum(), mass, free)[0]
    return arms


def clips():
    """10 VM R-correct clips per class (seed 0); classes short of 10 dropped and printed."""
    d = pd.read_parquet(CFG["logits"], columns=["clip_id", "class_id", "correct"]).query("correct == 1")
    n = d.groupby("class_id").size().reindex(range(174), fill_value=0)
    print("dropped classes (n correct):", n[n < CFG["per_class"]].to_dict())
    keep = d[d.class_id.isin(n.index[n >= CFG["per_class"]])]
    out = keep.groupby("class_id").sample(CFG["per_class"], random_state=CFG["seed"])
    return out[["clip_id", "class_id"]].sort_values(["class_id", "clip_id"]).reset_index(drop=True)


def main():
    p = Path(str(RCFG["sets"]).format("vm")); s = json.load(open(p))
    g = pd.read_parquet(RCFG["spectrum"]).query("model == 'vm' and L == 5")
    z = np.load(Path(str(RCFG["mass"]).format("vm"))); x = z["R"].astype(np.float32)
    mass = (x + z["R_massive"].astype(np.float32) if "R_massive" in z.files else x).sum(1).mean(0)   # as routing_arms
    free = set(np.where(mass > 0)[0].tolist()) - timing("vm", g, s["5"])
    arms = build(g, s["5"], mass, free)
    ap = g.set_index("latent").ap.reindex(range(len(mass)), fill_value=0).values
    t = pd.DataFrame([dict(arm=k, n=len(f), ap_share=round(ap[f].sum() / g.ap.sum(), 4), mass=round(float(mass[f].sum()), 1),
                           timing_free=not set(f) & (set(range(len(mass))) - free)) for k, f in arms.items()])
    s["5"] = {k: v for k, v in s["5"].items() if not k.startswith("m_")} | arms
    json.dump(s, open(p, "w"))
    CFG["out"].parent.mkdir(parents=True, exist_ok=True); t.to_csv(CFG["out"], index=False); print(t.to_string(index=False))
    c = clips(); c.to_csv(CFG["clips"], index=False); print(f"{len(c)} clips, {c.class_id.nunique()} classes")


if __name__ == "__main__":
    main()
