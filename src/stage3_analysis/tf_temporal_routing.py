"""04/12/26: TF block-6 temporal-attention routing per arm, with the VM / UMT readout unchanged
(umt_clock_downstream_analyse.attention: per head diag / near / next / prev mass and mean |d frame|, each arm vs
batch_base paired per clip). TF's temporal attention is within-patch over 8 frames, averaged over the 196 patches
(umt_clock_downstream_ablation.attn_frames_tf). All done clips, R and Rev.
Usage: [RUN_DIR=...] uv run python src/stage3_analysis/tf_temporal_routing.py -> <run dir>/analysis/routing_{R,Rev}.csv"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "stage3_analysis")]
import umt_clock_downstream_analyse as U

CFG = dict(run_dir=Path(os.environ.get("RUN_DIR", str(ROOT / "outputs/analysis/tf_s1_routing_L5_meanproj"))),
           arms_cmp=["time_all", "time_all_ctrl", "s1_10", "s1_10_ctrl"], conds=("R", "Rev"))


def run(cond):
    """attention() once per timing arm (it reports d_diag for cfg['arm']); merged on head."""
    clips, rows = U.meta(dict(run_dir=CFG["run_dir"]))
    mask, arms = clips.done.values, [a for a in CFG["arms_cmp"] if a in rows]
    t, _ = U.attention(dict(run_dir=CFG["run_dir"], arms_cmp=arms, arm=arms[0]), cond, rows, mask)
    for a in arms[1:]:                                           # paired d_diag for every other arm too
        x, _ = U.attention(dict(run_dir=CFG["run_dir"], arms_cmp=arms, arm=a), cond, rows, mask)
        t = t.merge(x[["head", f"d_diag_{a}"]], on="head")
    print(f"\n== {cond}: {int(mask.sum())} clips, arms {arms}\n{t.round(3).to_string(index=False)}", flush=True)
    return t


def main():
    out = CFG["run_dir"] / "analysis"; out.mkdir(exist_ok=True)
    for c in CFG["conds"]:
        run(c).to_csv(out / f"routing_{c}.csv", index=False)


if __name__ == "__main__":
    main()
