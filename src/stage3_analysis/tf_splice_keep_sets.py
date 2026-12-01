"""01/12/26: arm sets for the TF splice test (RAW_OP=splicekeep in the positional driver): splice = plain SAE splice
(sentinel -1); keep_fp = splice with the frozen-profile (order-sensitive) directions kept raw; keep_mass / keep_rand =
heaviest other latents until their total mass reaches keep_fp's (more directions: biased against the hypothesis;
the fp latents are the layer's heaviest, so no per-latent mass match exists) / same count of C75 latents outside s1,
random (seed 0). Mass = mean clip total over the 696 spectrum clips (tf_layer_pe_characterise L{L}.npz).
Usage: uv run python src/stage3_analysis/tf_splice_keep_sets.py"""
from pathlib import Path
import numpy as np, pandas as pd
A = Path(__file__).resolve().parents[2] / "outputs/analysis"
CFG = {"fp": A / "frozen_pe_real/latents_tf_L{L}.csv", "codes": A / "tf_layer_pe_characterise/L{L}.npz",
       "spec": A / "pe_spectrum/spectrum.parquet", "out": A / "tf_splice_keep", "seed": 0}
for L in (5, 7, 9):
    o = pd.read_csv(str(CFG["fp"]).format(L=L)); fp = o.latent[o.order_sensitive.astype(bool)].astype(int).to_numpy()
    z = np.load(str(CFG["codes"]).format(L=L)); x = z["R"].astype(np.float32) + z["R_massive"].astype(np.float32)
    mass = x.sum(1).mean(0); S = pd.read_parquet(CFG["spec"]).query("model == 'tf' and L == @L")
    pool = set(S.latent[S.seg != "s1"].astype(int)) - set(fp.tolist())
    o = [j for j in np.argsort(-mass) if j not in set(fp.tolist())]          # heaviest non-fp first
    cm = np.array(o[:int(np.searchsorted(np.cumsum(mass[o]), mass[fp].sum()) + 1)]); pool -= set(cm.tolist())
    cr = np.random.default_rng(CFG["seed"]).choice(sorted(pool), len(fp), replace=False)
    arms = {"splice": [-1], "keep_fp": fp, "keep_mass": cm, "keep_rand": cr}
    t = pd.DataFrame([dict(feature=int(f), arm=a) for a, fs in arms.items() for f in fs]); CFG["out"].mkdir(exist_ok=True)
    for n in (f"sets_L{L}.csv", f"sets_L{L}_smoke.csv"):
        t.to_csv(CFG["out"] / n, index=False)
    print(f"L{L}: fp {len(fp)} (mass {mass[fp].sum():.0f}) | mass ctrl {mass[cm].sum():.0f} ({len(cm)} latents) | rand {mass[cr].sum():.0f}")
