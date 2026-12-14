"""14/12/26: TF timing set vs the rest. time_all = TF order-sensitive latents (frozen_pe_real, 9 / 15 / 15 at L5 / L7 / L9);
ctrl_ap = the same count of heaviest-AP C75 latents that are not order-sensitive (decision-relevant, no mass matching).
-> outputs/analysis/tf_spectrum_ablation_timing/sets_L{L}.csv (+ smoke copies), for the spectrum launcher:
   MODELS=tf SETS=_timing V=_timing bash slurm/spectrum_shape_only_launch.sh
Usage: uv run python src/stage3_analysis/tf_timing_vs_rest_arms.py"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "outputs/analysis"
CFG = {"spectrum": A / "pe_spectrum/spectrum.parquet", "order": A / "frozen_pe_real/latents_tf_L{L}.csv",
       "out": A / "tf_spectrum_ablation_timing", "layers": (5, 7, 9)}


def main(cfg):
    S = pd.read_parquet(cfg["spectrum"]).query("model == 'tf'")
    cfg["out"].mkdir(parents=True, exist_ok=True)
    for L in cfg["layers"]:
        o = pd.read_csv(str(cfg["order"]).format(L=L))
        t = set(o.latent[o.order_sensitive.astype(bool)])
        g = S[(S.L == L) & ~S.latent.isin(t)]
        c = g.nlargest(len(t), "ap").latent
        sets = pd.DataFrame([dict(feature=int(f), arm="time_all") for f in sorted(t)] +
                            [dict(feature=int(f), arm="ctrl_ap") for f in c])
        for name in (f"sets_L{L}.csv", f"sets_L{L}_smoke.csv"):
            sets.to_csv(cfg["out"] / name, index=False)
        print(f"L{L}:", sets.groupby("arm", sort=False).size().to_dict())


if __name__ == "__main__":
    main(CFG)
