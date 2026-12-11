"""11/12/26: low-AP s1 control. Does AP ranking within s1 matter, or would any s1 latents do? Per layer: drop the top-AP
s1 group (the existing s1_x arm), then fill from the LOWEST-AP s1 latents upward until the group holds the same x of the
layer's C75 AP. Disjoint from s1_x, mass matched, many more latents (stated in results). Skips x where s1 is too light.
Usage: MODEL=umt uv run python src/stage3_analysis/s1_low_ap_arms.py  -> outputs/analysis/{m}_spectrum_ablation_s1lo/"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CFG = {"model": os.environ.get("MODEL", "umt"), "xs": (0.05, 0.10),
       "spectrum": ROOT / "outputs/analysis/pe_spectrum/spectrum.parquet",
       "out": ROOT / "outputs/analysis/{m}_spectrum_ablation_s1lo"}


def low_group(h, tot, x):
    """h = s1 sorted by AP descending. Remove the top group reaching x, then lowest-AP upward to x; None if too light."""
    n_top = int(np.searchsorted(h.ap.cumsum().values / tot, x) + 1)
    rest = h.iloc[n_top:].sort_values("ap"); c = rest.ap.cumsum().values / tot
    return rest.head(int(np.searchsorted(c, x) + 1)) if c[-1] >= x else None


def main(model):
    S = pd.read_parquet(CFG["spectrum"]).query("model == @model")
    out = Path(str(CFG["out"]).format(m=model)); out.mkdir(parents=True, exist_ok=True)
    for L, g in S.groupby("L"):
        h, rows = g[g.seg == "s1"].sort_values("ap", ascending=False), []
        for x in CFG["xs"]:
            lo = low_group(h, g.ap.sum(), x)
            rows += [] if lo is None else [dict(feature=int(f), arm=f"s1lo_{round(x * 100)}") for f in lo.latent]
        t = pd.DataFrame(rows); t.to_csv(out / f"sets_L{L}.csv", index=False)
        print(f"{model} L{L}:", t.groupby("arm", sort=False).size().to_dict())


if __name__ == "__main__":
    main(CFG["model"])
