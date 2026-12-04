"""01/12/26: VM (MODEL=vm, default) or UMT (MODEL=umt) L5 s1 arm (s1_10 of the formal spectrum, the arm whose damage is in Results) + a mass-matched control,
written into {m}_clock_downstream_sets.json["5"] as s1_10 / s1_10_ctrl for the block-6 attention rerun (VM_ARMS= / ARMS=s1_10,s1_10_ctrl).
Control = umt_bridge_phase3.mass_controls: nearest L5 activation mass (696 spectrum clips, all tokens), heaviest first, no
replacement; pool = active latents outside s1 and outside every set already named under "5".
Usage: [MODEL=umt] uv run python src/stage3_analysis/vm_s1_attention_sets.py"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "src/stage3_analysis"); from umt_bridge_phase3 import mass_controls
ROOT = Path(__file__).resolve().parents[2]; A = ROOT / "outputs/analysis"
M = os.environ.get("MODEL", "vm")                                      # vm | umt | tf
CFG = {"arms": A / f"{M}_spectrum_ablation/sets_L5.csv", "arm": "s1_10", "codes": A / f"{M}_layer_pe_characterise/L5.npz",
       "spec": A / "pe_spectrum/spectrum.parquet", "sets": ROOT / f"src/stage3_analysis/{M}_clock_downstream_sets.json"}
a = pd.read_csv(CFG["arms"]); s1 = a.feature[a.arm == CFG["arm"]].astype(int).to_numpy()
z = np.load(CFG["codes"]); mass = (z["R"].astype(np.float32) + z["R_massive"].astype(np.float32)).sum(1).mean(0)
S, sets = pd.read_parquet(CFG["spec"]).query("model == @M and L == 5"), \
    json.load(open(CFG["sets"])) if CFG["sets"].exists() else {"5": {}}   # tf: file created by the first run
ind = 1 if CFG["sets"].exists() and open(CFG["sets"]).read(2) == "{\n" else None   # keep the file's own formatting
named = {f for v in sets["5"].values() for f in (v if isinstance(v, list) else [])}
pool = set(np.where(mass > 0)[0].tolist()) - set(S.latent[S.seg == "s1"].astype(int)) - named - set(s1.tolist())
ctrl, gap = mass_controls(mass, s1, None, None, pool=pool)
sets["5"][CFG["arm"]], sets["5"][CFG["arm"] + "_ctrl"] = s1.tolist(), ctrl.tolist(); json.dump(sets, open(CFG["sets"], "w"), indent=ind)
print(f"{M} {CFG['arm']}: {len(s1)} latents, mass {mass[s1].sum():.0f} | ctrl {mass[ctrl].sum():.0f}, max gap {gap.max():.2f}, median {np.median(gap):.2f}")
