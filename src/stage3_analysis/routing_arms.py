"""04/12/26: L5 mechanism arms for the all-class (SL-35) routing run, all three backbones. Pools: spk = VM position-
locked spikes (11/11 set); pe = PE-sensitive s1 (VM: minus spikes); tub = VM tubelet clock t1 (Duplicate spectrum).
Each pool picked by AP with the 26/11 spectrum-arm rule (umt_spectrum_arms.pick: latents by AP until the arm holds
5% / 10% of the layer's C75 AP); a pool too light for the target is taken whole and flagged. Controls: timing-free
(pool excludes s1, t1, spikes, others, clock, time_all), matched on TOTAL arm mass: nearest-mass per latent (the
mass_controls rule), then the heaviest remaining timing-free latents added until the control's mass reaches the arm's;
N and the mass ratio are reported. Mass = mean L5 clip total on the 696-clip characterise R files.
Writes {m}_clock_downstream_sets.json layer 5 as r_<pool>_<5|10>[_ctrl] + outputs/analysis/routing_arms/arms_L5.csv.
Usage: uv run python src/stage3_analysis/routing_arms.py"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "stage3_analysis")]
from umt_bridge_phase3 import mass_controls
from umt_spectrum_arms import pick

A = ROOT / "outputs/analysis"
CFG = dict(models=("umt", "vm", "tf"), xs=(0.05, 0.10), spectrum=A / "pe_spectrum/spectrum.parquet",
           dup=A / "pe_spectrum/dup_spectrum.parquet", mass=A / "{}_layer_pe_characterise/L5.npz",
           sets=ROOT / "src/stage3_analysis/{}_clock_downstream_sets.json", tf_time=A / "tf_spectrum_ablation/sets_L5.csv",
           timing_sets={"vm": ("spikes", "others"), "umt": ("clock",), "tf": ()}, out=A / "routing_arms/arms_L5.csv")


def pools(m, g, sets):
    """{pool: C75 rows sorted by AP}: pe = s1 (VM minus spikes), spk / tub VM only."""
    spk = set(sets["spikes"]) if m == "vm" else set()
    P = {"pe": g[(g.seg == "s1") & ~g.latent.isin(spk)]}
    if m == "vm":
        t1 = set(pd.read_parquet(CFG["dup"]).query("L == 5 and dup_seg == 't1'").latent)
        P.update(spk=g[g.latent.isin(spk)], tub=g[g.latent.isin(t1)])
    return {k: v.sort_values("ap", ascending=False) for k, v in P.items()}


def timing(m, g, sets):
    """Every L5 timing latent, kept out of the control pool."""
    out = set(g.latent[g.seg == "s1"]) | {f for k in CFG["timing_sets"][m] for f in sets[k]}
    if m == "vm":
        out |= set(pd.read_parquet(CFG["dup"]).query("L == 5 and dup_seg == 't1'").latent)
    if m == "tf":
        t = pd.read_csv(CFG["tf_time"]); out |= set(t.feature[t.arm == "time_all"])
    return out


def arm(h, tot, x):
    """(latents, AP share held, whole pool used?): the 26/11 pick; a pool lighter than x is taken whole."""
    p = pick(h, tot, x)
    whole = len(p) == 0
    p = h if whole else p
    return p.latent.astype(int).tolist(), p.ap.sum() / tot, whole


def control(feats, mass, pool):
    """Nearest-mass per latent, then unused timing-free latents (each the one closest to the remaining gap, i.e. the
    heaviest while the gap exceeds every latent) until total mass >= the arm's. Returns (control, mass ratio)."""
    pool = set(pool)
    c, _ = mass_controls(mass, np.array(feats), None, None, pool=set(pool))
    c, rest = c.tolist(), pool - set(c.tolist())
    while (gap := mass[feats].sum() - mass[c].sum()) > 0 and rest:
        j = min(rest, key=lambda j: abs(mass[j] - gap)); c.append(j); rest.discard(j)
    return c, mass[c].sum() / mass[feats].sum()


def main():
    rows = []
    for m in CFG["models"]:
        p = Path(str(CFG["sets"]).format(m)); s = json.load(open(p))
        g = pd.read_parquet(CFG["spectrum"]).query("model == @m and L == 5")
        z = np.load(Path(str(CFG["mass"]).format(m))); x = z["R"].astype(np.float32)
        mass = (x + z["R_massive"].astype(np.float32) if "R_massive" in z.files else x).sum(1).mean(0)
        free = set(np.where(mass > 0)[0].tolist()) - timing(m, g, s["5"])
        s["5"] = {k: v for k, v in s["5"].items() if not k.startswith("r_")}   # replace earlier routing arms
        for k, h in pools(m, g, s["5"]).items():
            for xx in CFG["xs"]:
                f, share, whole = arm(h, g.ap.sum(), xx); c, ratio = control(f, mass, free - set(f))
                name = f"r_{k}_{round(xx * 100)}"; s["5"].update({name: f, f"{name}_ctrl": c})
                rows.append(dict(model=m, arm=name, n=len(f), ap_share=round(share, 4), whole_pool=whole,
                                 n_ctrl=len(c), ctrl_mass_ratio=round(ratio, 3)))
        json.dump(s, open(p, "w"))
    t = pd.DataFrame(rows); CFG["out"].parent.mkdir(parents=True, exist_ok=True); t.to_csv(CFG["out"], index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
