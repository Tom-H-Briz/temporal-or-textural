"""04/12/26: readout of the all-class (SL-35, 1,400 clips) routing run, three backbones. Per arm (routing_arms.py r_*)
and its total-mass-matched timing-free control, pooled and per class: decision = top-1 kept on base-correct clips and
mean change in the true-class logit; routing = umt_clock_downstream_analyse.attention() unchanged (block 6, per head
diag / near / next / prev / mean distance), arm - batch_base and control - batch_base.
Usage: uv run python src/stage3_analysis/routing_analyse.py -> outputs/analysis/routing_arms/{decision,routing}.csv"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "stage3_analysis")]
import umt_clock_downstream_analyse as U

A = ROOT / "outputs/analysis"
CFG = dict(runs={m: A / f"{m}_routing_sl35_L5_meanproj" for m in ("umt", "vm", "tf")}, cond="R", min_correct=5,
           stats=("diag", "near", "next", "prev", "dist"), out=A / "routing_arms")


def meta(d):
    """clips (done under R), arm -> row, real arms (r_*, not controls)."""
    clips = pd.read_csv(d / "clips.csv", dtype={"clip_id": str})
    clips["done"] = np.asarray(np.load(d / f"done_{CFG['cond']}.npy")).astype(bool)
    rows = dict(zip(*pd.read_csv(d / "arms.csv")[["arm", "row"]].values.T))
    return clips, rows, [a for a in rows if a.startswith("r_") and not a.endswith("_ctrl")]


def decision(m, d, clips, rows, arms):
    """Per arm and its control, pooled and per class: top-1 kept (base-correct), mean d true-class logit."""
    lg = np.asarray(np.load(d / f"logits_{CFG['cond']}.npy", mmap_mode="r"), dtype=np.float32)
    cls, ok = clips.class_id.values, clips.done.values
    ix, out = np.arange(len(cls)), []
    correct = lg[:, rows["baseline"]].argmax(-1) == cls
    for c in ["all"] + sorted(set(cls[ok])):
        s = ok & ((cls == c) if c != "all" else True); bc = s & correct
        for a in [x for r in arms for x in (r, f"{r}_ctrl")]:
            kept = 100 * (lg[bc, rows[a]].argmax(-1) == cls[bc]).mean() if bc.sum() >= CFG["min_correct"] else np.nan
            dl = (lg[ix, rows[a], cls] - lg[ix, rows["batch_base"], cls])[s].mean()
            out.append(dict(model=m, cls=c, arm=a, n=int(s.sum()), base_correct=int(bc.sum()), top1_kept=kept, d_true_logit=dl))
    return pd.DataFrame(out)


def routing(m, d, clips, rows, arms):
    """attention() per class and pooled -> long table: model, cls, arm, head, base and d (arm - batch_base) per stat."""
    cls, ok, out = clips.class_id.values, clips.done.values, []
    every = [x for r in arms for x in (r, f"{r}_ctrl")]
    for c in ["all"] + sorted(set(cls[ok])):
        mask = ok & ((cls == c) if c != "all" else True)
        t, _ = U.attention(dict(run_dir=d, arms_cmp=every, arm=every[0]), CFG["cond"], rows, mask)
        for a in every:
            for _, r in t.iterrows():
                out.append(dict(model=m, cls=c, arm=a, head=int(r["head"]), n=int(mask.sum()),
                                **{f"base_{k}": r[f"{k}_batch_base"] for k in CFG["stats"]},
                                **{f"d_{k}": r[f"{k}_{a}"] - r[f"{k}_batch_base"] for k in CFG["stats"]}))
    return pd.DataFrame(out)


def main():
    D, Rt = [], []
    for m, d in CFG["runs"].items():
        if not (d / "arms.csv").exists():
            print(f"skip {m}: no run at {d}"); continue
        clips, rows, arms = meta(d); print(f"{m}: {int(clips.done.sum())}/{len(clips)} clips, arms {arms}", flush=True)
        D.append(decision(m, d, clips, rows, arms)); Rt.append(routing(m, d, clips, rows, arms))
    CFG["out"].mkdir(parents=True, exist_ok=True)
    for name, v in (("decision", D), ("routing", Rt)):
        if v:
            pd.concat(v).to_csv(CFG["out"] / f"{name}.csv", index=False)
    if D:
        print(pd.concat(D).query("cls == 'all'").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
