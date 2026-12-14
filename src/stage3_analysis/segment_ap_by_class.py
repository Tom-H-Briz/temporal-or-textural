"""11/12/26: which classes lean on which spectrum segment? Per model x layer x class: share of the class's |AP| over
C75 latents that falls in each segment (s1..s5). Same per-class AP as the spectrum (pe_spectrum.load_ap: class-mean
|signed_vec_R|, all-174 thrfix AP files). Lean = class share minus the layer's mean share for that segment.
Usage: uv run python src/stage3_analysis/segment_ap_by_class.py"""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "stage3_analysis")]
from pe_spectrum import CFG as SPEC, load_ap

CFG = {"spectrum": ROOT / "outputs/analysis/pe_spectrum/spectrum.parquet", "layers": (5, 7, 9),
       "labels": ROOT / "data/ssv2/labels/labels.json", "sl": ROOT / "outputs/Laura_SL/Static_Temporal.csv",
       "out": ROOT / "outputs/analysis/segment_ap_by_class"}


def layer_shares(m, L, sp):
    """(174 classes x 5 segments) share of each class's C75 |AP| per segment, long format."""
    ap = load_ap(SPEC["ap"][m], L)                               # (174, 6144)
    g = sp[(sp.model == m) & (sp.L == L)]
    seg_ap = pd.DataFrame({s: ap[:, h.latent.to_numpy()].sum(1) for s, h in g.groupby("seg")})
    sh = 100 * seg_ap.div(seg_ap.sum(1), axis=0)
    sh["class_id"] = range(len(sh))
    return sh.melt(id_vars="class_id", var_name="seg", value_name="share").assign(model=m, L=L)


def main(cfg):
    cfg["out"].mkdir(exist_ok=True)
    sp, names = pd.read_parquet(cfg["spectrum"]), {int(v): k for k, v in json.load(open(cfg["labels"])).items()}
    d = pd.concat([layer_shares(m, L, sp) for m in SPEC["models"] for L in cfg["layers"]])
    d["lean"] = d.share - d.groupby(["model", "L", "seg"]).share.transform("mean")
    d["name"] = d.class_id.map(names)
    d.to_csv(cfg["out"] / "segment_share_by_class.csv", index=False)
    return d


if __name__ == "__main__":
    main(CFG)
