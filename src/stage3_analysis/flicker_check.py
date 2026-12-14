"""Does our fixed inference threshold remove TopK-style flicker? Same SAE, same codes, two sparsity rules:
fixed threshold (what we use) vs per-token top-k (TopK). Flicker = a latent switching on/off between
neighbouring time positions at the same spatial patch. Uses cached VM L5 h_raw from raw_stream_ablation."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage3_analysis.l5_ablation_l7_feature_impact import load_sae

CFG = {"act_dir": Path("outputs/analysis/raw_stream_ablation/activations"), "model_flag": "videomae",
       "layer": 5, "sae_k": 64, "n_time": 8, "n_space": 196, "device": "cpu"}


def two_rules(h, sae, dim_mean, k):
    """Return on/off masks (tokens x latents) under the fixed threshold and per-token top-k."""
    _, codes = sae.encoder(h.float() - dim_mean)
    fixed = codes >= sae.running_threshold
    topk = torch.zeros_like(fixed).scatter_(1, codes.topk(k, dim=1).indices, True) & (codes > 0)
    return fixed, topk


def switch_counts(mask, n_time, n_space):
    """Switches between neighbouring time positions per patch, and pairs where the latent is on at least once."""
    m = mask.reshape(n_time, n_space, -1)
    return (m[1:] != m[:-1]).sum().item(), (m[1:] | m[:-1]).sum().item()


def clip_stats(h, sae, dim_mean, cfg):
    fixed, topk = two_rules(h, sae, dim_mean, cfg["sae_k"])
    nt, ns = cfg["n_time"], cfg["n_space"]
    above = fixed.reshape(nt, ns, -1)
    both_above = above[1:] & above[:-1]                     # value above threshold at both times
    tk = topk.reshape(nt, ns, -1)
    rank_only = ((tk[1:] != tk[:-1]) & both_above).sum().item()  # switches caused by competition alone
    return {"fixed": switch_counts(fixed, nt, ns), "topk": switch_counts(topk, nt, ns),
            "rank_only": rank_only, "l0_fixed": fixed.sum(1).float().mean().item(),
            "l0_topk": topk.sum(1).float().mean().item()}


def main(cfg=CFG):
    sae, dim_mean = load_sae(cfg["model_flag"], cfg["layer"], cfg["sae_k"], cfg["device"])
    tot = {"fixed": [0, 0], "topk": [0, 0], "rank_only": 0, "l0_fixed": 0.0, "l0_topk": 0.0}
    files = sorted(cfg["act_dir"].glob("*.pt"))
    with torch.no_grad():
        for f in files:
            s = clip_stats(torch.load(f, weights_only=False)["h_raw"], sae, dim_mean, cfg)
            for rule in ("fixed", "topk"):
                tot[rule] = [a + b for a, b in zip(tot[rule], s[rule])]
            for key in ("rank_only", "l0_fixed", "l0_topk"):
                tot[key] += s[key]
    print(f"{len(files)} clips, VM L{cfg['layer']}, k={cfg['sae_k']}")
    print(f"mean L0  fixed {tot['l0_fixed']/len(files):.1f}  topk {tot['l0_topk']/len(files):.1f}")
    for rule in ("fixed", "topk"):
        sw, on = tot[rule]
        print(f"{rule:6s} switch rate {sw/on:.3f}  ({sw:,} switches / {on:,} neighbour pairs with latent on)")
    print(f"topk switches where the latent is above the fixed threshold at both times: {tot['rank_only']:,} "
          f"({tot['rank_only']/tot['topk'][0]:.1%} of topk switches); fixed rule: 0 by construction")


if __name__ == "__main__":
    main()
