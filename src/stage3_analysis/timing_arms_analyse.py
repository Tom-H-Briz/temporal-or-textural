"""04/12/26: readout of the timing-signal arm ablations (timing_arms.py arms, raw-stream mean projection at L5).
Per target on its home clips: % drop of its clip-summed L9 activation for every arm subset and its mass-matched
control (pooled over clips, as the #4250 2x2); Shapley split over the arms (value = % drop of the union, so
unexplained = 100 - all arms); reversal check = target under each arm on Swap (VM) / Rev (UMT) clips relative to that
condition's baseline (the #4250 Rev gate); behaviour = home top-1 kept on base-correct clips and up-vs-down margin.
Clip-bootstrap 95% CIs.  Out: outputs/analysis/timing_arms/.  Usage: uv run python src/stage3_analysis/timing_arms_analyse.py"""
import itertools
import os
from math import factorial
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "outputs/analysis"
V = os.environ.get("V", "v3")   # 18/12: V=v4 = VM content s5 AND t5 (#3826 -> mixed); UMT unchanged, reads v3.
# 09/12: v3 = mix / con split + VM tubelet branch (slurm/submit_timing_arms_v3.sh); v2 = 04/12 run
CFG = dict(runs={"vm": dict(dir=A / f"vm_timing_arms_4775_L5_meanproj_{V}", target=4775, home=45, partner=43, gate="Swap"),
                 "umt": dict(dir=A / f"umt_timing_arms_4250_L5_meanproj_{'v3' if V == 'v4' else V}", target=4250, home=43, partner=45, gate="Rev")},
           n_boot=1000, seed=0, routing_heads=dict(same=(6, 9, 10, 11), next=(1,), prev=(2,)),   # VM block 6, 11/11
           min_correct=20, out=A / ("timing_arms" if V == "v2" else f"timing_arms_{V}"),   # >= 20 base-correct clips
           branch=("ts1", "tmix", "tcon"))          # 09/12: tubelet-branch keys, kept out of the main Shapley game


def load(r, cond):
    """(arm names, clip classes, target clip totals (clips, arms), logits (clips, arms, 174)) on finished clips."""
    d = r["dir"]
    arms, cls = pd.read_csv(d / "arms.csv").arm.tolist(), pd.read_csv(d / "clips.csv").class_id.values
    ok = np.load(d / f"done_{cond}.npy").astype(bool)
    prof = np.load(d / f"prof_L9_{cond}.npy", mmap_mode="r")
    tot = np.asarray(prof[:, :, :, r["target"]])[ok].astype(np.float32).sum(2)   # sum over the 8 / 12 positions
    lg = np.load(d / f"logits_{cond}.npy", mmap_mode="r")[ok].astype(np.float32)
    want = [a for a in arms if a.startswith(f"f{r['target']}_")]
    assert want, f"{d.name}: no f{r['target']}_* arms in arms.csv ({arms}) - run used the wrong ARMS / old code"
    print(f"{d.name} {cond}: {ok.sum()}/{len(ok)} clips done", flush=True)
    return arms, cls[ok], tot, lg


def boot(n, cfg):
    """(1 + n_boot, n) clip weights: row 0 = every clip once, then clips resampled with replacement."""
    rng = np.random.default_rng(cfg["seed"])
    return np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(cfg["n_boot"])])


def drops(arms, tot, w):
    """{arm: (1 + n_boot,) % drop of the pooled target total vs baseline} for every arm except the baselines."""
    base = w @ tot[:, arms.index("baseline")]
    return {a: 100 * (1 - (w @ tot[:, i]) / base) for i, a in enumerate(arms) if a not in ("baseline", "batch_base")}


def shapley(v, keys):
    """{key: Shapley value} over the arm keys; v[frozenset] = % drop of that union (empty = 0)."""
    n, out = len(keys), {}
    for k in keys:
        rest = [x for x in keys if x != k]
        out[k] = sum(factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n)
                     * (v[frozenset(S) | {k}] - v[frozenset(S)])
                     for r in range(n) for S in itertools.combinations(rest, r))
    return out


def ci(x, d=1):
    """'point [lo, hi]' from row 0 and the bootstrap rows, d decimals."""
    return f"{x[0]:.{d}f} [{np.percentile(x[1:], 2.5):.{d}f}, {np.percentile(x[1:], 97.5):.{d}f}]"


def target_tables(m, r, cfg):
    """Home clips, R: % drop per arm / control, and Shapley split over the arm keys (real arms and controls)."""
    arms, cls, tot, _ = load(r, "R")
    home = cls == r["home"]; w = boot(int(home.sum()), cfg)
    D = drops(arms, tot[home], w)
    key = lambda a: frozenset(a.split("_")[1:]) - {"ctrl"}             # f4775_pe_tub[_ctrl] -> {pe, tub}
    keys = sorted({k for a in D for k in key(a)})
    rows = [dict(model=m, target=r["target"], arm=a, ctrl=a.endswith("_ctrl"), drop=ci(x)) for a, x in D.items()]
    sh = []
    main_k, br_k = [k for k in keys if k not in cfg["branch"]], [k for k in keys if k in cfg["branch"]]
    for c in (False, True):
        v = {frozenset(): 0} | {key(a): x for a, x in D.items() if a.endswith("_ctrl") == c}
        S = shapley(v, main_k); S["unexplained"] = 100 - v[frozenset(main_k)]
        if br_k and not c:     # 09/12 branch: tub's share split by its sub-buckets' Shapley (nested; not for controls)
            B = shapley(v, br_k)
            S |= {f"tub:{k}": S["tub"] * B[k] / v[frozenset(br_k)] for k in br_k}
        tot = v[frozenset(main_k)]     # 09/12 user: share_top20 = % of the top-20 removal's effect (groups sum to 100)
        sh += [dict(model=m, target=r["target"], ctrl=c, part=k, share=ci(x),
                    share_top20=ci(100 * x / tot) if k != "unexplained" and not c else "") for k, x in S.items()]
    return pd.DataFrame(rows), pd.DataFrame(sh), int(home.sum())


def gate_table(m, r, cfg):
    """Home clips under the reversal (Swap / Rev): target under each arm / that condition's baseline (x, the #4250
    Rev-gate ratio); first row = reversal baseline / R baseline (what the reversal itself does to the target)."""
    ar, cr, tr, _ = load(r, "R"); arms, cls, tot, _ = load(r, r["gate"])
    assert len(cls) == len(cr) and (cls == cr).all(), "R and reversal finished different clips"
    home = cls == r["home"]; w = boot(int(home.sum()), cfg); b = arms.index("baseline")
    pool = lambda T, i: w @ T[home][:, i]
    rows = [dict(model=m, cond=r["gate"], arm="reversal_vs_R", ratio=ci(pool(tot, b) / pool(tr, ar.index("baseline")), 2))]
    rows += [dict(model=m, cond=r["gate"], arm=a, ratio=ci(pool(tot, i) / pool(tot, b), 2))
             for i, a in enumerate(arms) if a not in ("baseline", "batch_base")]
    return pd.DataFrame(rows)


def behaviour(m, r, cfg, cond):
    """Per side (home / partner clips): top-1 kept (%) on base-correct clips, and mean change in the pair margin
    (logit true - logit other class of the pair) vs baseline, per arm."""
    arms, cls, _, lg = load(r, cond); b, rows = arms.index("baseline"), []
    for side, c, o in (("home", r["home"], r["partner"]), ("partner", r["partner"], r["home"])):
        s = cls == c
        if not s.any():
            continue
        L = lg[s]; ok = L[:, b].argmax(1) == c; w = boot(int(s.sum()), cfg)
        mg = L[:, :, c] - L[:, :, o]
        for i, a in enumerate(arms):
            if a in ("baseline", "batch_base"):
                continue
            kept = 100 * (w[:, ok] @ (L[ok, i].argmax(1) == c)) / w[:, ok].sum(1)
            rows.append(dict(model=m, cond=cond, side=side, arm=a, n=int(s.sum()), base_correct=int(ok.sum()),
                             top1_kept=ci(kept) if ok.sum() >= cfg["min_correct"] else "n<20", d_margin=ci((w @ (mg[:, i] - mg[:, b])) / w.sum(1), 2)))
    return pd.DataFrame(rows)


def routing(m, r, cfg):
    """VM block-6 time routing per arm, home clips, R (11/11 heads): same-tubelet / t->t+1 / t->t-1 attention."""
    d = r["dir"]; arms = pd.read_csv(d / "arms.csv").arm.tolist(); cls = pd.read_csv(d / "clips.csv").class_id.values
    ok = np.load(d / "done_R.npy").astype(bool) & (cls == r["home"])
    A = np.asarray(np.load(d / "attn_R.npy", mmap_mode="r")[ok]).astype(np.float32).mean(0)   # (arms, heads, T, T)
    diag = {"same": 0, "next": 1, "prev": -1}
    val = lambda a, k: np.mean([np.diagonal(A[a, h], diag[k]).mean() for h in cfg["routing_heads"][k]])
    return pd.DataFrame([dict(model=m, arm=a, **{k: round(val(i, k), 3) for k in diag})
                         for i, a in enumerate(arms) if a != "batch_base"])


def main(cfg=CFG):
    cfg["out"].mkdir(parents=True, exist_ok=True); T = {k: [] for k in ("drop", "shapley", "gate", "behaviour", "routing")}
    for m, r in cfg["runs"].items():
        if not (r["dir"] / "arms.csv").exists():
            print(f"skip {m}: no run at {r['dir']}"); continue
        d, sh, n = target_tables(m, r, cfg); print(f"{m} #{r['target']}: {n} home clips")
        T["drop"].append(d); T["shapley"].append(sh); T["gate"].append(gate_table(m, r, cfg))
        T["behaviour"] += [behaviour(m, r, cfg, c) for c in ("R", r["gate"])]
        if m == "vm":
            T["routing"].append(routing(m, r, cfg))
    for k, v in T.items():
        if v:
            df = pd.concat(v); df.to_csv(cfg["out"] / f"{k}.csv", index=False)
            print(f"\n== {k}\n{df.to_string(index=False)}", flush=True)


if __name__ == "__main__":
    main()
