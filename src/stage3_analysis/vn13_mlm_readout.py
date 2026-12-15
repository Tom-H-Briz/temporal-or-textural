"""14/12/26: masked-word readout of the 13 verb / noun L9 targets (paper tab:mlm-vn) + cup L7 #2392, one row per unit:
d log p (+ CI, control), % of vision's log p, baseline top-1, clips lost (top-1 at baseline, not after) and the words
that replace them. Reads umt_object_ablation.py outputs (TAG=_raw_meanproj_vn13 for the 14/12 rerun; TAG=_splice for 09/11).
Usage: [TAG=_raw_meanproj_vn13] uv run python src/stage3_analysis/vn13_mlm_readout.py"""
import os
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
TAG = os.environ.get("TAG", "_raw_meanproj_vn13")
A = ROOT / "outputs/analysis"
CFG = {"units": [   # (unit, kind, run, edit, masked object)
    ("down", "verb", "pair_ablation_L9", "45_43_43_4250", "45_43:43"), ("up", "verb", "pair_ablation_L9", "45_43_45_393", "45_43:45"),
    ("push", "verb", "pair_ablation_L9", "93_86_93_5083", "93_86:93"), ("pull", "verb", "pair_ablation_L9", "93_86_86_719", "93_86:86"),
    ("behind", "verb", "pair_ablation_L9", "8_9_8_491", "8_9:8"), ("front", "verb", "pair_ablation_L9", "8_9_9_768", "8_9:9"),
    ("closing", "verb", "pair_ablation_L9", "46_5_5_1789", "46_5:5"), ("opening", "verb", "pair_ablation_L9", "46_5_46_117", "46_5:46"),
    *[(n, "noun", "object_ablation_L9", f"{n}_{t}", n) for n, t in
      (("ball", 713), ("paper", 4228), ("cup", 6011), ("book", 5973), ("pen", 2428))],
    ("cup L7", "noun", "object_ablation_L7", "cup_2392", "cup")],
    "out": A / f"vn13_mlm_readout{TAG}.csv"}


def unit_row(run, edit, obj, words):
    """One unit: summary_logp (R, test) + lost clips and their replacement words from per_row."""
    d = A / f"umt_{run}{TAG}"
    s = pd.read_csv(d / "summary_logp.csv").query("edit == @edit and object == @obj and cond == 'R' and source == 'test'").iloc[0]
    p = pd.read_parquet(d / "per_row.parquet").query("cond == 'R' and object == @obj")
    j = p[p.edit == "baseline"].set_index("clip_id").join(p[p.edit == edit].set_index("clip_id"), rsuffix="_e", how="inner")
    lost = j[j.top1 & ~j.top1_e]
    return dict(n=len(j), d_logp=s.d_logp, lo=s.lo, hi=s.hi, ctrl=s.ctrl_d_logp, pct_vision=s.pct_headroom,
                base_top1=100 * j.top1.mean(), n_correct=int(j.top1.sum()), n_lost=len(lost),
                replaced_by=", ".join(f"{words(i)} {k}" for i, k in lost.top1_id_e.value_counts().head(3).items()))


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    words = lambda i: tok.convert_ids_to_tokens(int(i))
    out = pd.DataFrame([dict(unit=u, kind=k, edit=e, **unit_row(r, e, o, words)) for u, k, r, e, o in CFG["units"]])
    out.to_csv(CFG["out"], index=False)
    print(out.round(2).to_string(index=False), f"\n-> {CFG['out']}")


if __name__ == "__main__":
    main()
