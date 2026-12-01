"""01/12/26: mass-matched control arms for the #4250 mean-projection rerun (clock, builders), written into
umt_clock_downstream_sets.json as clock_ctrl / builders_ctrl (layer 5). Matching = umt_bridge_phase3.mass_controls
(nearest L5 activation mass, heaviest first, no replacement); pool = active latents not named anywhere in the L5 sets.
Usage: uv run python src/stage3_analysis/umt_4250_controls.py"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "src/stage3_analysis"); from umt_bridge_phase3 import mass_controls
ROOT = Path(__file__).resolve().parents[2]
CFG = {"mass": ROOT / "outputs/analysis/umt_layer_positional_ablation_L5_splice/mass_R.npy",
       "sets": ROOT / "src/stage3_analysis/umt_clock_downstream_sets.json", "arms": ("clock", "builders")}
mass, sets = np.load(CFG["mass"]), json.load(open(CFG["sets"]))
flat = lambda v: [f for x in (v.values() if isinstance(v, dict) else [v]) for f in (x if isinstance(x, list) else [])]
pool = set(np.where(mass > 0)[0].tolist()) - {f for v in sets["5"].values() for f in flat(v)}
for a in CFG["arms"]:
    ctrl, gap = mass_controls(mass, np.array(sets["5"][a]), None, None, pool=pool); pool -= set(ctrl.tolist())
    sets["5"][f"{a}_ctrl"] = ctrl.tolist()
    print(f"{a}: mass {mass[sets['5'][a]].sum():.0f} vs ctrl {mass[ctrl].sum():.0f}, max gap {gap.max():.3f}, ctrl {ctrl.tolist()}")
json.dump(sets, open(CFG["sets"], "w")); print("wrote", CFG["sets"])
