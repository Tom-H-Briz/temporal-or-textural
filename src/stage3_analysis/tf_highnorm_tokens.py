"""14/12/26: TF high-norm tokens vs time sensitivity (CPU, local). 60 SL-35 clips (every class once, 25 twice), each under
the normal time table and frozen at each frame k (0-7, spatial PE untouched). Per layer, per token: norm (classes assigned
later from these: ordinary < 3x / middle 3-10x / high >= 10x clip median), total SAE activation (sum of z), and z for the
latents of interest (time_all, ctrl_ap, tf count-run s1_k20 + rand_k20). -> outputs/analysis/tf_highnorm_tokens/L{L}.npz
Usage: [MAX_CLIPS=2] uv run python src/stage3_analysis/tf_highnorm_tokens.py"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "stage3_analysis")]
import tf_layer_pe_characterise as T

A = ROOT / "outputs/analysis"
CFG = dict(T.CFG, layers=(5, 7, 9), num_workers=0, device="cpu", n_clips=60, max_clips=int(os.environ.get("MAX_CLIPS", 0)),
           shuffle=A / "shuffle_logit_order_use/tf_shuffle_by_class.csv", tables=["full"] + [f"frozen{k}" for k in range(8)],
           sets=[A / "tf_spectrum_ablation_timing/sets_L{L}.csv", A / "tf_spectrum_ablation_count/sets_L{L}.csv",
                 A / "tf_spectrum_ablation/sets_L{L}.csv"],              # 14/12 (2nd run): + the AP-mass 10% arms
           arms=("time_all", "ctrl_ap", "rand_k20") + tuple(f"s{i}_{x}" for i in range(1, 6) for x in ("k20", "10")),
           out=A / "tf_highnorm_tokens")


def clip_rows(cfg):
    """60 of the 696 characterise clips in the 35 SL classes: each class's first clip, then second clips by class id."""
    c = pd.read_csv(cfg["umt_clips"], dtype={"clip_id": str})
    c = c[c.class_id.isin(pd.read_csv(cfg["shuffle"]).class_id)].sort_values(["class_id", "clip_id"])
    c = c.assign(rank=c.groupby("class_id").cumcount()).sort_values(["rank", "class_id"])
    return c.head(cfg["max_clips"] or cfg["n_clips"]).reset_index(drop=True)


def keep_latents(cfg, L):
    """Union of the arms' latents at layer L, sorted, plus each latent's arm list (a latent can be in several)."""
    s = pd.concat([pd.read_csv(str(p).format(L=L)) for p in cfg["sets"]])
    s = s[s.arm.isin(cfg["arms"])]
    return np.array(sorted(s.feature.unique())), s.groupby("feature").arm.apply(";".join)


def token_pass(model, saes, keep, pv, te):
    """One forward with time table te -> per layer (norm (1568,), z total (1568,), z of kept latents (1568, n)).
    Tokens are patch-major as TF's encoder holds them: token i = patch i // 8, frame i % 8 (CLS dropped)."""
    out, x = {}, T.embed(model.timesformer.embeddings, pv.float(), te)
    with torch.no_grad():
        for i, layer in enumerate(model.timesformer.encoder.layer[:max(saes) + 1]):
            x = layer(x)
            x = x[0] if isinstance(x, tuple) else x
            if i in saes:
                sae, dm = saes[i]
                tok = x[0, 1:].float()
                _, z = sae.encode(tok - dm)
                out[i] = (tok.norm(dim=-1).numpy(), z.sum(1).numpy(), z[:, keep[i]].numpy().astype(np.float16))
    return out


def share_all(cfg, model, proc, saes):
    """14/12 SHARE_ALL=1: normal time table only; per layer, every latent's activation summed over all tokens and over
    middle (3-10x clip median norm) / high (>= 10x) tokens -> share_all_L{L}.csv (all 6,144 latents, no per-token store)."""
    te, rows, sums = model.timesformer.embeddings.time_embeddings, clip_rows(cfg), {}
    for pv, _ in T.loader(rows.clip_id.tolist(), cfg["video_dir"], "R", proc, cfg):
        every = {L: np.arange(6144) for L in saes}
        for L, (n, _, z) in token_pass(model, saes, every, pv, te).items():
            r, z = n / np.median(n), z.astype(np.float32)
            s = np.stack([z.sum(0), z[(r >= 3) & (r < 10)].sum(0), z[r >= 10].sum(0)])
            sums[L] = sums.get(L, 0) + s
    cfg["out"].mkdir(parents=True, exist_ok=True)
    for L, (tot, mid, hi) in sums.items():
        pd.DataFrame(dict(latent=np.arange(6144), total=tot, share_middle=mid / np.maximum(tot, 1e-9),
                          share_high=hi / np.maximum(tot, 1e-9))).to_csv(cfg["out"] / f"share_all_L{L}.csv", index=False)


def main(cfg):
    model, proc, saes = T.load_all(cfg)
    if os.environ.get("SHARE_ALL") == "1":
        return share_all(cfg, model, proc, saes)
    te, rows = model.timesformer.embeddings.time_embeddings, clip_rows(cfg)
    keep = {L: keep_latents(cfg, L) for L in cfg["layers"]}
    acc = {L: {} for L in cfg["layers"]}
    for tab in cfg["tables"]:
        tt = T.time_variant(te, tab)
        for pv, i in T.loader(rows.clip_id.tolist(), cfg["video_dir"], "R", proc, cfg):
            for L, (n, zs, zk) in token_pass(model, saes, {L: k[0] for L, k in keep.items()}, pv, tt).items():
                for key, v in (("norm", n), ("zsum", zs), ("zk", zk), ("row", int(i))):
                    if key != "zk" or tab == "full":                   # kept-latent codes: normal time table only (RAM)
                        acc[L].setdefault(f"{key}_{tab}", []).append(v)
        print(f"{tab}: {len(acc[cfg['layers'][0]][f'row_{tab}'])} clips", flush=True)
    cfg["out"].mkdir(parents=True, exist_ok=True)
    for L, (lat, arms) in keep.items():
        np.savez_compressed(cfg["out"] / f"L{L}.npz", latents=lat, arms=arms.reindex(lat).to_numpy(str),
                            **{k: np.stack(v) for k, v in acc[L].items()})
    rows.to_csv(cfg["out"] / "clips.csv", index=False)


if __name__ == "__main__":
    main(CFG)
