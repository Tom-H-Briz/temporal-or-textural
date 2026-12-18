"""04/12/26: L5 ablation arms for one L9 target's reliance on its timing signals (#4250 UMT, #4775 VM, like for like).
Top-N positive inputs of the target's raw-stream L5 attribution (11/11 raw runs, home clips) bucketed by segment:
pe = s1 of the PE spectrum; tub (VM only) = t1 of the Duplicate spectrum; con = s5 (VM: s5 and t5); mix = the rest. A latent in s1 and t1 sits
in both arms. Every non-empty subset of arms is written as one arm (union), plus mass-matched controls: one per input,
nearest mean L5 clip-total mass (696-clip characterise R files), heaviest first, no replacement, pool = active latents
outside the target's top N (umt_bridge_phase3.mass_controls rule). Written into {umt,vm}_clock_downstream_sets.json
layer 5 as f<target>_<arm>[_ctrl].   Usage: uv run python src/stage3_analysis/timing_arms.py"""
import itertools
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "stage3_analysis")]
from umt_bridge_phase3 import mass_controls

A = ROOT / "outputs/analysis"
CFG = dict(top_n=20, targets={"umt": (9, 4250), "vm": (9, 4775)}, run=A / "{}_clock_downstream_L5_raw",
           spectrum=A / "pe_spectrum/spectrum.parquet", dup=A / "pe_spectrum/dup_spectrum.parquet",
           mass=A / "{}_layer_pe_characterise/L5.npz", sets=ROOT / "src/stage3_analysis/{}_clock_downstream_sets.json",
           spikes={"vm": "spikes"},                              # 04/12: VM position-locked spikes get their own arm
           timing_sets={"vm": ("spikes", "others"), "umt": ("clock",)})   # sets-json timing sets kept out of controls


def top_inputs(m):
    """Top-N latent ids of the target's L5 attribution, mean over its home clips."""
    d, (lay, t) = Path(str(CFG["run"]).format(m)), CFG["targets"][m]
    a, tg = np.load(d / "attr_R.npy", mmap_mode="r"), np.load(d / "attr_tg_R.npy")
    ci, ki = np.where((tg[:, :, 0] == lay) & (tg[:, :, 1] == t))
    A = np.stack([a[c, k].astype(np.float32).sum(0) for c, k in zip(ci, ki)]).mean(0)[:-1]   # last col = remainder
    top = np.argsort(-A)[:CFG["top_n"]]
    print(f"{m} #{t}: {len(ci)} home clips, top {CFG['top_n']} hold {A[top].sum() / np.clip(A, 0, None).sum():.1%}")
    return top


def buckets(m, top):
    """{arm: latents}: spk = position-locked spikes (VM, 11/11 set), pe = other s1 (graded), tub = t1 (VM), then the
    rest by PE segment: mix = s2-s4, con = s5. A latent that is both s1 / spike and t1 sits in both arms."""
    seg = pd.read_parquet(CFG["spectrum"]).query("model == @m and L == 5").set_index("latent").seg
    sets = json.load(open(str(CFG["sets"]).format(m)))["5"]
    spk = [int(f) for f in top if m in CFG["spikes"] and f in sets[CFG["spikes"][m]]]
    pe = [int(f) for f in top if seg.get(f) == "s1" and f not in spk]
    tub, dseg = [], {}
    if m == "vm":
        dseg = pd.read_parquet(CFG["dup"]).query("L == 5").set_index("latent").dup_seg
        tub = [int(f) for f in top if dseg.get(f) == "t1"]
    rest = [int(f) for f in top if f not in spk + pe + tub]
    # 09/12 user: s2-s4 = mixed, s5 = content. 18/12 user: VM content = s5 AND t5 (insensitive on both axes)
    con = [f for f in rest if seg.get(f) == "s5" and (m != "vm" or dseg.get(f) == "t5")]
    mix = [f for f in rest if f not in con]
    return {k: v for k, v in dict(spk=spk, pe=pe, tub=tub, mix=mix, con=con).items() if v}


def tub_split(m, arms):
    """09/12 branch (VM): the tubelet arm split by PE segment into ts1 / tmix (s2-s4) / tcon (s5); #3486 (s1 and t1)
    stays in pe as well (user). Its 7 subsets give a nested split of the tubelet group's Shapley share."""
    seg = pd.read_parquet(CFG["spectrum"]).query("model == @m and L == 5").set_index("latent").seg
    t = arms.get("tub", [])
    out = dict(ts1=[f for f in t if seg.get(f) == "s1"], tmix=[f for f in t if seg.get(f) in ("s2", "s3", "s4")],
               tcon=[f for f in t if seg.get(f) == "s5"])
    return {k: v for k, v in out.items() if v}


def timing_latents(m):
    """Every L5 timing latent kept out of the control pool: s1, t1 (VM) and the sets-json timing sets."""
    out = set(pd.read_parquet(CFG["spectrum"]).query("model == @m and L == 5 and seg == 's1'").latent.tolist())
    if m == "vm":
        out |= set(pd.read_parquet(CFG["dup"]).query("L == 5 and dup_seg == 't1'").latent.tolist())
    sets = json.load(open(str(CFG["sets"]).format(m)))["5"]
    return out | {f for k in CFG["timing_sets"][m] for f in sets[k]}


def controls(m, top):
    """{input latent: its control}: nearest mean L5 clip-total mass, heaviest first, pool outside top N and timing."""
    z = np.load(Path(str(CFG["mass"]).format(m)))
    x = z["R"].astype(np.float32) + z["R_massive"].astype(np.float32) if "R_massive" in z.files else z["R"]
    mass = x.astype(np.float32).sum(1).mean(0)                       # mean clip total per latent, all tokens
    pool = set(np.where(mass > 0)[0].tolist()) - set(top.tolist()) - timing_latents(m)   # 04/12: no timing in controls
    ctrl, gap = mass_controls(mass, np.array(top), None, None, pool=pool)
    print(f"   controls: max relative mass gap {gap.max():.3f}, median {np.median(gap):.3f}")
    return dict(zip(top.tolist(), ctrl.tolist()))


def subsets(arms, ctrl, t):
    """Every non-empty subset of arms as one union arm, and its control (the members' controls)."""
    out = {}
    for r in range(1, len(arms) + 1):
        for ks in itertools.combinations(arms, r):
            feats = list(dict.fromkeys(f for k in ks for f in arms[k]))   # in two arms -> ablated once
            out[f"f{t}_{'_'.join(ks)}"], out[f"f{t}_{'_'.join(ks)}_ctrl"] = feats, [ctrl[f] for f in feats]
    return out


def main():
    for m in CFG["targets"]:
        t = CFG["targets"][m][1]
        top = top_inputs(m)
        arms = buckets(m, top)
        for k, v in arms.items():
            print(f"   {k} ({len(v)}): {v}")
        ctrl = controls(m, top)
        new = subsets(arms, ctrl, t) | subsets(tub_split(m, arms), ctrl, t)   # 09/12: + tubelet branch (empty for UMT)
        p = Path(str(CFG["sets"]).format(m)); s = json.load(open(p))
        s["5"] = {k: v for k, v in s["5"].items() if not k.startswith(f"f{t}_")}   # 04/12: replace earlier arms
        s["5"].update(new); json.dump(s, open(p, "w"))
        print(f"   wrote {len(new)} arms to {p.name}: ARMS={','.join(new)}")


if __name__ == "__main__":
    main()
