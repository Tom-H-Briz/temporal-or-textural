"""01/12/26: pull every SAE training run's per-epoch held-out metrics (val/r2, val/l0, val/dead_features, val/score) from
W&B into one CSV, so SAE quality comes from the training record, not memory. Needs WANDB_API_KEY (Isambard: ~/.tokens).
Usage (Isambard login node): source ~/.tokens && python scripts/wandb_sae_metrics.py -> outputs/sae/wandb_sae_metrics.csv"""
import os
import pandas as pd
import wandb

CFG = {"project": "temporal-or-textural", "keys": ["val/r2", "val/l0", "val/dead_features", "val/score", "epoch"],
       "conf": ["model_name", "dataset_name", "layer", "job_label", "nb_concepts", "top_k", "aux_loss_coeff", "epochs"],
       "out": "outputs/sae/wandb_sae_metrics.csv"}
api = wandb.Api(); rows = []
for r in api.runs(f"{api.default_entity}/{CFG['project']}"):
    if "val/r2" not in r.summary.keys():                  # SAE training runs only (June runs lack nb_concepts in config)
        continue
    h = r.history(samples=100000, pandas=True)           # full history: keys=[...] drops runs missing any one key
    h = h[[k for k in CFG["keys"] if k in h.columns]].dropna(subset=["val/r2"])
    meta = dict(run=r.name, run_id=r.id, state=r.state, created=r.created_at, tags=",".join(r.tags),
                **{k: r.config.get(k) for k in CFG["conf"]})
    rows += [dict(meta, **row) for row in h.to_dict("records")] or [meta]
os.makedirs(os.path.dirname(CFG["out"]), exist_ok=True); pd.DataFrame(rows).to_csv(CFG["out"], index=False)
print(f"{len(rows)} rows from {len({x['run_id'] for x in rows})} SAE runs -> {CFG['out']}")
