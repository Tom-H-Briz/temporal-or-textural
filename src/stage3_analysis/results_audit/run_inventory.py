"""30/11/26 audit: what ablation runs exist on disk? One row per per_clip_logits.parquet under outputs/analysis:
model, layer, raw / spliced, input conditions, arms, clips, and which gate folders were summarised.
Usage: uv run python src/stage3_analysis/results_audit/run_inventory.py"""
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CFG = {"search": ROOT / "outputs/analysis", "out": ROOT / "outputs/analysis/results_audit/run_inventory.csv",
       "meta": ["clip_id", "condition", "arm"]}


def describe(p, cfg):
    """One run folder -> a dict of what was run (read from the logits file, not the folder name)."""
    d = pd.read_parquet(p, columns=cfg["meta"])
    name = p.parent.name
    return dict(run=name, model=name.split("_")[0], layer=(re.findall(r"_L(\d+)", name) or ["?"])[0],
                stream="spliced" if "splice" in name else "raw", conditions=",".join(sorted(d.condition.unique())),
                n_clips=d.clip_id.nunique(), arms=",".join(sorted(set(d.arm) - {"baseline", "batch_base"})),
                gates=",".join(sorted(g.name for g in p.parent.glob("gate_*"))) or "-", date=pd.Timestamp(p.stat().st_mtime, unit="s").date())


def main(cfg):
    rows = [describe(p, cfg) for p in sorted(cfg["search"].rglob("per_clip_logits.parquet"))]
    tab = pd.DataFrame(rows).sort_values(["model", "run"])
    cfg["out"].parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(cfg["out"], index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(tab.to_string(index=False))
    print(f"\n{len(tab)} runs -> {cfg['out'].relative_to(ROOT)}")


if __name__ == "__main__":
    main(CFG)
