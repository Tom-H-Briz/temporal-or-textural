"""01/12/26 check: does computing TF AP on the SAE-spliced model change the latent selection, vs AP with the raw model's
gradient? Per clip and layer, signed AP per latent = sum_tokens z_i * (d_i . g), z = SAE codes of the raw layer-L patch
tokens. splice: g through the spliced model (= DFAEngine's grad_z * z; reproduces the all-174 thrfix parquets, r >= 0.999).
raw: g through the unedited model. Same clips and z; only the gradient's model differs.
Usage: MODE=run [MAX=2] uv run python src/stage3_analysis/tf_ap_raw_vs_splice.py   (CPU, ~105 clips)
       MODE=compare uv run python src/stage3_analysis/tf_ap_raw_vs_splice.py"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "notebooks"), str(ROOT / "src"), str(ROOT / "src/stage3_analysis")]
A = ROOT / "outputs/analysis"
CFG = {"layers": (5, 7, 9), "per_class": 3, "max": int(os.environ.get("MAX", 0)), "c_mass": 0.75,
       "clips_from": A / "tf_splice_keep/run_L7/per_clip_logits.parquet",   # TF-correct SL-35 clips (base_correct)
       "video_dir": ROOT / "data/ssv2_val_set", "arms": A / "tf_spectrum_ablation/sets_L{L}.csv",
       "out": A / "tf_ap_raw_vs_splice"}


def setup(cfg):
    """TF + processor (frozen weights) and, per layer, (SAE at its trained threshold, dim_mean, decoder D)."""
    from ToT_utils import MODEL_REGISTRY, CHECKPOINT_REGISTRY, resolve_sae_checkpoint, load_sae_eval
    m = MODEL_REGISTRY["timesformer"]; ck = CHECKPOINT_REGISTRY[("timesformer", "ssv2")]
    model = m["model_class"].from_pretrained(ck).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    S = {}
    for L in cfg["layers"]:
        r = resolve_sae_checkpoint("timesformer", L, dataset_name="ssv2", sae_k=64)
        sae = load_sae_eval(r["sae_path"], m["hidden_dim"], m["num_patch_tokens"], "cpu", sae_k=64)
        S[L] = (sae, torch.load(r["dim_mean_path"], weights_only=True).float(), sae.get_dictionary().float())
    return model, m["processor_class"].from_pretrained(ck), m["layer_getter"], S


def make_hook(L, S, st, first):
    """Layer-L output hook. st['splice'] == L: patch rows -> decode(z) + dim_mean with z a grad leaf. st['splice'] None
    (raw): first layer's patch tokens become the grad leaf; later layers keep the graph and retain their grad."""
    def f(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        wrap = lambda new: (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        if st["splice"] == L:
            sae, dm, _ = S[L]; z = sae.encode(h[0, 1:].float() - dm)[1].detach().requires_grad_(True); st[L] = z
            return wrap(torch.cat([h[:, :1], (sae.decode(z) + dm).to(h.dtype)[None]], 1))
        if st["splice"] is None and L == first:
            x = h[0, 1:].detach().requires_grad_(True); st[L] = x
            return wrap(torch.cat([h[:, :1], x[None].to(h.dtype)], 1))
        if st["splice"] is None:
            h.retain_grad(); st[L] = h
    return f


def clip_ap(model, pv, y, S, st, layers):
    """One clip -> {('raw' | 'splice', L): (F,) signed AP}. One raw backward covers every layer; one spliced pass per layer."""
    out = {}
    with torch.enable_grad():
        st["splice"] = None; model(pixel_values=pv).logits[0, y].backward()
        for L in layers:
            sae, dm, D = S[L]; x = st[L]
            xt, g = (x, x.grad) if L == layers[0] else (x[0, 1:], x.grad[0, 1:])
            z = sae.encode(xt.detach().float() - dm)[1]
            out[("raw", L)] = (z * (g.float() @ D.T)).sum(0).detach().numpy()
        for L in layers:
            st["splice"] = L; model(pixel_values=pv).logits[0, y].backward()
            out[("splice", L)] = (st[L].grad * st[L].detach()).sum(0).numpy()
    return out


def run(cfg):
    """TF-correct SL-35 clips (per_class per class) -> clips.csv + ap_{raw,splice}_L{L}.npy (clips, F)."""
    from dfa_engine import _preprocess_clip
    from ToT_utils import sample_frames_ssv2
    model, proc, getter, S = setup(cfg); st, L0 = {"splice": None}, cfg["layers"][0]
    for L in cfg["layers"]:
        getter(model, L).register_forward_hook(make_hook(L, S, st, L0))
    d = pd.read_parquet(cfg["clips_from"], columns=["clip_id", "class_id", "arm", "base_correct"])
    d = d[(d.arm == "batch_base") & (d.base_correct == 1)].drop_duplicates("clip_id")
    clips = d.groupby("class_id").head(cfg["per_class"]).reset_index(drop=True).head(cfg["max"] or None)
    cfg["out"].mkdir(parents=True, exist_ok=True); clips.to_csv(cfg["out"] / "clips.csv", index=False)
    acc = {}
    for n, r in clips.iterrows():
        pv = _preprocess_clip(cfg["video_dir"] / f"{r.clip_id}.webm", 8, proc, "cpu", sample_frames_ssv2)
        for k, v in clip_ap(model, pv, int(r.class_id), S, st, cfg["layers"]).items():
            acc.setdefault(k, []).append(v)
        print(f"{n + 1}/{len(clips)}", flush=True) if n % 10 == 0 else None
    [np.save(cfg["out"] / f"ap_{k}_L{L}.npy", np.stack(v)) for (k, L), v in acc.items()]


def c75(m, c_mass):
    """filters_c rule on a (classes, F) class-mean |AP| table: latents in the top c_mass of |AP| for >= 1 class."""
    top = np.zeros(m.shape[1], bool)
    for row in m:
        o = np.argsort(-row); cs = np.cumsum(row[o]) / row.sum(); top[o[:int((cs < c_mass).sum() + 1)]] = True
    return top


def compare(cfg):
    """Per layer: Spearman of latent AP mass, top-20 / top-100 overlap, C75 Jaccard, arm share of layer AP -> compare.csv."""
    cls, rows = pd.read_csv(cfg["out"] / "clips.csv").class_id.values, []
    tab = lambda k, L: pd.DataFrame(np.abs(np.load(cfg["out"] / f"ap_{k}_L{L}.npy"))).groupby(cls).mean().to_numpy()
    for L in cfg["layers"]:
        ms, mr = tab("splice", L), tab("raw", L); s, r = ms.sum(0), mr.sum(0); act = (s > 0) | (r > 0)
        cs, cr = c75(ms, cfg["c_mass"]), c75(mr, cfg["c_mass"])
        row = dict(L=L, spearman=spearmanr(s[act], r[act])[0], top20=len(set(np.argsort(-s)[:20]) & set(np.argsort(-r)[:20])),
                   top100=len(set(np.argsort(-s)[:100]) & set(np.argsort(-r)[:100])), c75_jaccard=(cs & cr).sum() / (cs | cr).sum())
        for a, g in pd.read_csv(str(cfg["arms"]).format(L=L)).groupby("arm"):
            if a.endswith("_10") or a == "time_all":
                row[f"{a}_splice"], row[f"{a}_raw"] = 100 * s[g.feature].sum() / s.sum(), 100 * r[g.feature].sum() / r.sum()
        rows.append(row)
    t = pd.DataFrame(rows); t.round(3).to_csv(cfg["out"] / "compare.csv", index=False); print(t.round(2).T.to_string())


if __name__ == "__main__":
    {"run": run, "compare": compare}[os.environ.get("MODE", "compare")](CFG)
