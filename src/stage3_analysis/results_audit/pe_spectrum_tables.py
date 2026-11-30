"""30/11/26 audit: the formal PE time-sensitivity spectrum (pe_spectrum/spectrum.parquet) as readable tables, plus
checks that each ablation arm (sets_L{L}.csv) holds only latents of its own segment and the AP mass it claims.
fold = 2**size (worst frozen-PE k, after the layer shift); mag_lost = frame-to-frame CV lost; AP share = % of layer AP.
Usage: uv run python src/stage3_analysis/results_audit/pe_spectrum_tables.py"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "outputs/analysis"
CFG = {"spectrum": A / "pe_spectrum/spectrum.parquet", "sets": A / "{m}_spectrum_ablation/sets_L{L}.csv",
       "extra_arms": {"time_all": None},                  # TF 24/11 order-sensitive arm: not a segment, segment check skipped
       "out": A / "results_audit"}


def segment_table(S):
    """Per model x layer x segment: n latents, median fold, median mag lost, % of the layer's AP."""
    S = S.assign(ap=S.ap.astype("float64"), fold=2 ** S["size"])
    S = S.assign(ap_pct=100 * S.ap / S.groupby(["model", "L"]).ap.transform("sum"))
    return S.groupby(["model", "L", "seg"]).agg(n=("latent", "size"), fold_med=("fold", "median"),
                                               mag_lost_med=("mag_lost", "median"), ap_pct=("ap_pct", "sum")).round(2).reset_index()


def arm_check(S, cfg):
    """Per arm: n latents, segments its latents sit in, % of layer AP held, and whether that matches the arm name."""
    rows = []
    for (m, L), g in S.groupby(["model", "L"]):
        g = g.set_index("latent"); ap_tot = g.ap.sum()
        for arm, a in pd.read_csv(str(cfg["sets"]).format(m=m, L=L)).groupby("arm", sort=False):
            seg = g.seg.reindex(a.feature)
            want_seg, want_pct = (arm.split("_") + [None])[:2] if arm not in cfg["extra_arms"] else (None, None)
            pct = 100 * g.ap.reindex(a.feature).sum() / ap_tot
            rows.append(dict(model=m, L=L, arm=arm, n=len(a), segs=",".join(sorted(seg.fillna("missing").unique())),
                             ap_pct=round(pct, 2), seg_ok=want_seg is None or bool((seg == want_seg).all()),
                             mass_ok=want_pct is None or float(want_pct) <= pct < float(want_pct) + 3))
    return pd.DataFrame(rows)


def main(cfg):
    S = pd.read_parquet(cfg["spectrum"])
    cfg["out"].mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    seg = segment_table(S); seg.to_csv(cfg["out"] / "pe_spectrum_segments.csv", index=False)
    print(f"Spectrum: {len(S)} C75 latents, clips per layer {sorted(S.n_clips.unique())}")
    for col, title in (("fold_med", "median fold change under worst frozen-PE k"), ("mag_lost_med", "median CV lost"),
                       ("ap_pct", "% of layer AP"), ("n", "latents")):
        print(f"\n== {title}\n" + seg.pivot(index=["model", "L"], columns="seg", values=col).to_string())
    arms = arm_check(S, cfg); arms.to_csv(cfg["out"] / "pe_spectrum_arm_check.csv", index=False)
    print("\n== ablation arms\n" + arms.to_string(index=False))
    print(f"\nARM CHECK: {(~arms.seg_ok).sum()} arms with out-of-segment latents, {(~arms.mass_ok).sum()} off their AP target")


if __name__ == "__main__":
    main(CFG)
