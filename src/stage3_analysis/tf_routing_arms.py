"""04/12/26: TF L5 arms for the temporal-attention routing run: time_all (24/11 order-sensitive latents, 9) and a
mass-matched control with NO timing latents (pool excludes s1, time_all and both existing s1_10 sets; same rule as
timing_arms.py: nearest mean L5 clip-total mass on the 696-clip characterise R file, heaviest first, no replacement).
s1_10 / s1_10_ctrl already exist (control is s2-s5, timing-free). Writes tf_clock_downstream_sets.json layer 5.
Usage: uv run python src/stage3_analysis/tf_routing_arms.py"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "stage3_analysis")]
from umt_bridge_phase3 import mass_controls

A = ROOT / "outputs/analysis"
CFG = dict(time_all=A / "tf_spectrum_ablation/sets_L5.csv", spectrum=A / "pe_spectrum/spectrum.parquet",
           mass=A / "tf_layer_pe_characterise/L5.npz", sets=ROOT / "src/stage3_analysis/tf_clock_downstream_sets.json")


def main():
    s = json.load(open(CFG["sets"]))
    t = pd.read_csv(CFG["time_all"]); ta = sorted(int(f) for f in t[t.arm == "time_all"].feature)
    s1 = set(pd.read_parquet(CFG["spectrum"]).query("model == 'tf' and L == 5 and seg == 's1'").latent.tolist())
    z = np.load(CFG["mass"]); x = z["R"].astype(np.float32)
    if "R_massive" in z.files:
        x = x + z["R_massive"].astype(np.float32)
    mass = x.sum(1).mean(0)                                          # mean clip total per latent, all tokens
    pool = set(np.where(mass > 0)[0].tolist()) - s1 - set(ta) - set(s["5"]["s1_10"]) - set(s["5"]["s1_10_ctrl"])
    ctrl, gap = mass_controls(mass, np.array(ta), None, None, pool=pool)
    assert not (set(ctrl.tolist()) & (s1 | set(ta))), "timing latent in the control"
    s["5"].update(time_all=ta, time_all_ctrl=ctrl.tolist()); json.dump(s, open(CFG["sets"], "w"))
    print(f"time_all {ta}\ncontrol {ctrl.tolist()}\nmass gap median {np.median(gap):.3f} max {gap.max():.3f}")


if __name__ == "__main__":
    main()
