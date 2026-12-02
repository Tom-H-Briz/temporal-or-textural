"""01/12/26: verb / noun top-20 positive L5 input share by 20% spectrum segment (s1..s5, formal pe_spectrum), with
clip-bootstrap CIs (top 20 re-picked per resample) and the exact pair-level permutation. Same targets and clips as
pe_groups_251126/vn_ci.py (which used thirds). "none" = inputs outside C75 (no segment). Usage: uv run python src/stage3_analysis/vn_segment_share.py"""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "src/stage3_analysis")
from umt_4250_feature_sheet import PRESETS, A
ROOT = Path(__file__).resolve().parents[2]
CFG = {"n_boot": 2000, "seed": 0, "top_k": 20, "spec": ROOT / "outputs/analysis/pe_spectrum/spectrum.parquet",
       "out": ROOT / "outputs/analysis/pe_spectrum/vn_segment_share.csv", "segs": ("s1", "s2", "s3", "s4", "s5", "none")}
T = {"down_4250": PRESETS["4250"], "up_393": dict(PRESETS["4250"], target=(9, 393)), "push_5083": PRESETS["push_5083"],
     "pull_719": dict(PRESETS["4250"], target=(9, 719)), "behind_491": PRESETS["behind_491"], "front_768": PRESETS["front_768"],
     "ball_713": PRESETS["ball_713"], "paper_4228": PRESETS["paper_4228"], "cup_6011": PRESETS["cup_6011"],
     **{f"{n}_{t}": dict(PRESETS["ball_713"], target=(9, t), attr_run=A / f"umt_noun_attr_{n}_L5_raw") for n, t in (("book", 5973), ("pen", 2428))},
     **{f"{w}_{t}": dict(PRESETS["behind_491"], target=(9, t), attr_cls=c, attr_run=A / "umt_verb_attr_46_5_L5_raw") for w, t, c in (("closing", 1789, 5), ("opening", 117, 46))}}
PAIRS = {"45/43": ("down_4250", "up_393"), "93/86": ("push_5083", "pull_719"), "8/9": ("behind_491", "front_768"), "46/5": ("closing_1789", "opening_117")}
NOUNS = ("ball_713", "paper_4228", "cup_6011", "book_5973", "pen_2428")


def clip_attr(cfg):
    """(n clips, F) frame-summed attribution of the target; clip selection as vn_ci.py / umt_4250_feature_sheet."""
    at, tg = (np.load(cfg["attr_run"] / f"{n}_R.npy", mmap_mode="r") for n in ("attr", "attr_tg"))
    keep = np.ones(len(tg), bool); cl = pd.read_csv(cfg["attr_run"] / "clips.csv", dtype={"clip_id": str})
    if cfg["attr_roles"]:
        keep = cl.role.isin(cfg["attr_roles"]).to_numpy()
    if cfg.get("attr_cls") is not None:
        keep &= (cl.class_id == cfg["attr_cls"]).to_numpy()
    return np.stack([at[i, k, :, :-1].astype(np.float32).sum(0) for k in range(tg.shape[1])
                     for i in np.where((tg[:, k] == cfg["target"]).all(1) & keep)[0]])


def shares(tot, seg, k):
    """% of the k largest positive inputs' attribution in each segment (+ none).
    02/12: was top-k by |attribution| then drop negatives (only 9-14 of 20 kept); now always the k largest drivers."""
    pos = np.argsort(-tot)[:k]
    assert (tot[pos] > 0).all(), "fewer than k positive inputs"
    return np.array([100 * tot[pos][seg[pos] == s].sum() / tot[pos].sum() for s in CFG["segs"]])


def main():
    S = pd.read_parquet(CFG["spec"]).query("model == 'umt' and L == 5")
    seg = np.full(6144, "none", dtype=object); seg[S.latent.values] = S.seg.values
    rng, B, V = np.random.default_rng(CFG["seed"]), {}, {}
    for name, cfg in T.items():
        X = clip_attr(cfg); n = len(X); V[name] = shares(X.sum(0), seg, CFG["top_k"])
        B[name] = np.array([shares(np.bincount(rng.integers(0, n, n), minlength=n) @ X, seg, CFG["top_k"])
                            for _ in range(CFG["n_boot"])]); print(name, n, "clips", V[name].round(1), flush=True)
    for p, (a, b) in PAIRS.items():
        V[p], B[p] = (V[a] + V[b]) / 2, (B[a] + B[b]) / 2
    # 01/12 user: headline = top 40% (s1+s2) minus bottom 40% (s4+s5); each segment and both sums reported too
    comb = {"s1+s2": lambda x: x[..., 0] + x[..., 1], "s4+s5": lambda x: x[..., 3] + x[..., 4],
            "s12-s45": lambda x: x[..., 0] + x[..., 1] - x[..., 3] - x[..., 4]}
    rows = [dict(unit=u, segment=s, value=V[u][j], lo=np.percentile(B[u][:, j], 2.5), hi=np.percentile(B[u][:, j], 97.5))
            for u in V for j, s in enumerate(CFG["segs"])]
    rows += [dict(unit=u, segment=c, value=f(V[u]), lo=np.percentile(f(B[u]), 2.5), hi=np.percentile(f(B[u]), 97.5))
             for u in V for c, f in comb.items()]
    pd.DataFrame(rows).round(1).to_csv(CFG["out"], index=False); print("wrote", CFG["out"])
    for lab in ("s1+s2", "s12-s45"):
        test(lab, {u: comb[lab](V[u]) for u in V}, {u: comb[lab](B[u]) for u in B})


def test(lab, v, b):
    """Gap (mean pairs - mean nouns) with bootstrap CI, P(every pair > every noun), exact permutation (pair = unit)."""
    gap_b = np.mean([b[p] for p in PAIRS], 0) - np.mean([b[n] for n in NOUNS], 0)
    x = np.r_[[v[p] for p in PAIRS], [v[n] for n in NOUNS]]; k = len(PAIRS)
    g = np.array([x[list(c)].mean() - np.delete(x, list(c)).mean() for c in itertools.combinations(range(len(x)), k)])
    every = np.mean(np.min([b[p] for p in PAIRS], 0) > np.max([b[n] for n in NOUNS], 0))
    print(f"{lab}: pairs {[round(v[p], 1) for p in PAIRS]} nouns {[round(v[n], 1) for n in NOUNS]} | gap "
          f"{x[:k].mean() - x[k:].mean():.1f} [{np.percentile(gap_b, 2.5):.1f}, {np.percentile(gap_b, 97.5):.1f}] | "
          f"every pair > every noun {every:.3f} | exact p {np.mean(g >= x[:k].mean() - x[k:].mean() - 1e-9):.4f} (floor {1 / len(g):.4f})")


if __name__ == "__main__":
    main()
