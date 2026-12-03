"""03/12/26: VideoMAE tubelet clock, formalised. Patch embed W0 f0 + W1 f1 = S(f0+f1) + A(f0-f1), S / A = (W0 +/- W1)/2;
one PE per tubelet, so the change term A(f0-f1) is the only within-tubelet order signal. Scaling A by alpha in the weights:
alpha 0 (A0) = both frames replaced by their mean; alpha -1 (swap) = frames swapped inside every tubelet.
MODE=real (GPU): UMT's 696 clips x {R, A0, swap} -> SAE frame profiles L5/7/9 + top-1, change-term stats, identity checks.
MODE=synth (CPU): 34 synthetic clips x alpha sweep -> synth.npz.   MODE=analyse (CPU): R-correct clips, spectrum-term sizes
for PE (frozen sweep) / A0 / Duplicate / swap, buckets (no time < 5% on both; else tubelet share), CSV tables.
Out: outputs/analysis/vm_tubelet_clock/.  Usage: MODE=real|synth|analyse [MAX_CLIPS=4] python src/stage3_analysis/vm_tubelet_clock.py"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "stage3_analysis")]
import vm_layer_pe_characterise as V

A_DIR = ROOT / "outputs/analysis"
CFG = dict(mode=os.environ.get("MODE", "analyse"), layers=(5, 7, 9), alphas_real={"R": 1.0, "A0": 0.0, "swap": -1.0},
           alphas_synth=(-1, -0.5, 0, 0.25, 0.5, 1, 1.5, 2), max_clips=int(os.environ.get("MAX_CLIPS", 0)),
           out=A_DIR / os.environ.get("OUT_NAME", "vm_tubelet_clock"), pe_dir=A_DIR / "vm_layer_pe_characterise",
           min_change=np.log2(1.05), n_pcs=(20, 50, 100), n_boot=1000, seed=0, r_floor=1e-3,
           device="cuda" if torch.cuda.is_available() else "cpu")


def split_weights(conv):
    """W (768, 3, 2, 16, 16) and S, A (768, 3, 1, 16, 16); asserts the tubelet kernel = stride = (2, 16, 16)."""
    assert tuple(conv.kernel_size) == tuple(conv.stride) == (2, 16, 16), (conv.kernel_size, conv.stride)
    W = conv.weight.data.clone()
    return W, (W[:, :, :1] + W[:, :, 1:]) / 2, (W[:, :, :1] - W[:, :, 1:]) / 2


def weights_for(W, S, A, a):
    """Kernel with the change term scaled by a (frame 0: S + aA, frame 1: S - aA); a = 1 returns W itself, bit-exact."""
    return W if a == 1 else torch.cat([S + a * A, S - a * A], 2)


def terms(S, A, pv):
    """Per token: content term S(f0+f1) and change term A(f0-f1), each (1568, 768), and pixel diff |f0 - f1| (1568,)."""
    x = pv.permute(0, 2, 1, 3, 4).float().to(S.device)                         # (1, C, T, H, W)
    conv = lambda k: torch.nn.functional.conv3d(x, k, stride=(2, 16, 16))[0].flatten(1).T   # tokens in (t, h, w) order
    d = (x[0, :, 0::2] - x[0, :, 1::2]).unfold(2, 16, 16).unfold(3, 16, 16)    # (C, 8, 14, 14, 16, 16)
    return conv(torch.cat([S, S], 2)), conv(torch.cat([A, -A], 2)), d.pow(2).sum((0, 4, 5)).sqrt().flatten()


def change_acc(acc, st, at, dn):
    """Running stats over clips: per-token norms of both terms + pixel diff (kept), first and second moments (float64)."""
    for k, x in (("st", st), ("at", at)):
        x = x.double().cpu()
        acc[f"sum_{k}"], acc[f"xx_{k}"] = acc.get(f"sum_{k}", 0) + x.sum(0), acc.get(f"xx_{k}", 0) + x.T @ x
        acc.setdefault(f"norm_{k}", []).append(x.norm(dim=1).float().numpy())
    acc.setdefault("pixdiff", []).append(dn.float().cpu().numpy())


def forward(model, saes, pv):
    """One full forward: VM top-1 and, per capture layer, the (8, F) SAE frame profile over all tokens (float16)."""
    cap = {}
    hook = lambda L: lambda m, i, o: cap.__setitem__(L, o[0] if isinstance(o, tuple) else o)
    hs = [model.videomae.encoder.layer[L].register_forward_hook(hook(L)) for L in saes]
    with torch.no_grad():
        top1 = int(model(pixel_values=pv.float().to(model.device)).logits[0].argmax())
        prof = {L: sae.encode(cap[L][0] - dm)[1].view(8, 196, -1).sum(1).cpu().numpy().astype(np.float16)
                for L, (sae, dm) in saes.items()}
    [h.remove() for h in hs]
    return top1, prof


def identities(model, conv, W, S, A, pv):
    """Max |logit diff| for the exact identities: A0 = mean-of-pair input; swap = pair-swapped input; A0 leaves dup0 as is."""
    blend, swap = pv.clone(), pv.clone()
    blend[:, 0::2] = blend[:, 1::2] = (pv[:, 0::2] + pv[:, 1::2]) / 2
    swap[:, 0::2], swap[:, 1::2] = pv[:, 1::2], pv[:, 0::2]
    def run(x, a):
        conv.weight.data = weights_for(W, S, A, a)
        with torch.no_grad():
            return model(pixel_values=x.float().to(model.device)).logits
    dup = V.dup_frames(pv, "dup0")
    out = dict(a0_vs_blend=(run(pv, 0) - run(blend, 1)).abs().max().item(),
               swap_vs_swapped_input=(run(pv, -1) - run(swap, 1)).abs().max().item(),
               a0_on_dup0_vs_dup0=(run(dup, 0) - run(dup, 1)).abs().max().item())
    conv.weight.data = W
    return out


def run_real(cfg):
    """696 clips x {R, A0, swap}: top-1 and SAE frame profiles at L5/7/9, change-term stats; identities on clip 0."""
    model, proc, saes = V.load_all(dict(V.CFG, device=cfg["device"], layers=cfg["layers"]))
    conv = model.videomae.embeddings.patch_embeddings.projection; W, S, A = split_weights(conv)
    ids = pd.read_csv(V.CFG["umt_clips"], dtype={"clip_id": str}).clip_id.head(cfg["max_clips"] or None).tolist()
    vcfg, acc, prof, top1, rows = dict(V.CFG, device=cfg["device"]), {}, {}, {c: [] for c in cfg["alphas_real"]}, []
    for pv, i in V.loader(ids, vcfg["video_dir"], "R", proc, vcfg):
        if not rows:
            pd.DataFrame([identities(model, conv, W, S, A, pv)]).to_csv(cfg["out"] / "identities.csv", index=False)
        rows.append(int(i)); change_acc(acc, *terms(S, A, pv))
        for c, a in cfg["alphas_real"].items():
            conv.weight.data = weights_for(W, S, A, a); t, p = forward(model, saes, pv); top1[c].append(t)
            [prof.setdefault(L, {}).setdefault(c, []).append(x) for L, x in p.items()]
        conv.weight.data = W; print(len(rows), flush=True)
    save_real(cfg, rows, top1, prof, acc)


def save_real(cfg, rows, top1, prof, acc):
    """L{L}.npz: <cond> (clips, 8, F) float16 + row / top1_<cond>; change.npz: norms, pixel diff, moments, n tokens."""
    for L, d in prof.items():
        np.savez(cfg["out"] / f"L{L}.npz", row=np.array(rows), **{c: np.stack(v) for c, v in d.items()},
                 **{f"top1_{c}": np.array(v) for c, v in top1.items()})
    flat = {k: np.concatenate(v) for k, v in acc.items() if isinstance(v, list)}
    np.savez(cfg["out"] / "change.npz", n=len(flat["pixdiff"]), **flat,
             **{k: v.numpy() for k, v in acc.items() if not isinstance(v, list)})
    print("saved", len(rows), "clips", flush=True)


def run_synth(cfg):
    """34 synthetic clips (ball / pyramid x 8 directions x slow / fast + 2 static) x alpha sweep -> synth.npz."""
    model, proc, saes = V.load_all(dict(V.CFG, device=cfg["device"], layers=cfg["layers"]))
    conv = model.videomae.embeddings.patch_embeddings.projection; W, S, A = split_weights(conv)
    names, vcfg = sorted(p.stem for p in V.CFG["synth_dir"].glob("*.webm")), dict(V.CFG, device=cfg["device"])
    Z, got, at = {L: [] for L in cfg["layers"]}, [], []
    for pv, i in V.loader(names, V.CFG["synth_dir"], "R", proc, vcfg):
        per = {L: [] for L in cfg["layers"]}; at.append(terms(S, A, pv)[1].norm(dim=1).sum().item())   # change-term size
        for a in cfg["alphas_synth"]:
            conv.weight.data = weights_for(W, S, A, a)
            [per[L].append(x) for L, x in forward(model, saes, pv)[1].items()]
        [Z[L].append(np.stack(per[L])) for L in cfg["layers"]]; conv.weight.data = W; got.append(names[int(i)])
    np.savez(cfg["out"] / "synth.npz", names=np.array(got), alphas=np.array(cfg["alphas_synth"]), change_norm=np.array(at),
             **{f"L{L}": np.stack(v) for L, v in Z.items()})


def clip_stats(X, lat):
    """Per clip: C75 latent totals (clips, n_lat), layer mass and firing-latent count (clips,), all tokens summed."""
    t = X.astype(np.float32).sum(1)
    return t[:, lat], t.sum(1), (t > 0).sum(1).astype(np.float32)


def sizes(sx, sr, w, floor):
    """Signed spectrum term, one row per weight row w (B, clips): log2 clip-mean total X / R (floored as in pe_spectrum)
    minus log2 of the layer shift (mass per firing latent X / R). Row 0 of w = every clip once = the point estimate."""
    (tx, mx, fx), (tr, mr, fr) = sx, sr
    with np.errstate(all="ignore"):
        ratio = np.clip((w @ tx) / (w @ tr), floor, None)
        return np.log2(ratio) - np.log2(((w @ mx) / (w @ fx)) / ((w @ mr) / (w @ fr)))[:, None]


def sources(cfg, L):
    """(name, clip rows, (clips, 8, F)) one at a time: R / A0 / swap (this run), dup0 / dup1 (27/11), R_old + frozen k."""
    from pe_spectrum import load_cond
    z = np.load(cfg["out"] / f"L{L}.npz")
    for c in cfg["alphas_real"]:
        yield c, list(z["row"]), z[c]
    d, d5 = np.load(cfg["pe_dir"] / f"dup_L{L}.npz"), np.load(cfg["pe_dir"] / "dup_L5.npz")
    for c in ("dup0", "dup1"):
        yield c, list(d5[f"row_R_{c}"]), d[f"R_{c}"].astype(np.float32) + d[f"R_{c}_massive"].astype(np.float32)
    for k in [None] + list(range(8)):
        r, x, _ = load_cond("vm", L, k)
        yield ("R_old" if k is None else f"frozen{k}"), list(r), x


def load_layer(cfg, L, lat, keep):
    """Clip stats per condition on the kept rows present in every condition (decode retries can skip clips)."""
    st = {c: (r, clip_stats(x, lat)) for c, r, x in sources(cfg, L)}
    com = sorted(set(keep).intersection(*[set(r) for r, _ in st.values()]))
    return com, {c: tuple(a[[r.index(i) for i in com]] for a in s) for c, (r, s) in st.items()}


def boot_weights(cls, cfg):
    """(1 + n_boot, clips): row 0 = every clip once; then classes resampled with replacement, each clip weighted by count."""
    rng, u = np.random.default_rng(cfg["seed"]), np.unique(cls)
    pos = np.searchsorted(u, cls)
    draws = [np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[pos] for _ in range(cfg["n_boot"])]
    return np.vstack([np.ones(len(cls))] + draws).astype(np.float64)


def buckets(pe, a0, cfg):
    """silent (size not finite: no mass in R and X, or none in the baseline R / R_old) / no_time (PE and A0 both move < 5%) / else tubelet share a0 / (a0 + pe) in thirds."""
    with np.errstate(all="ignore"):
        share = a0 / (a0 + pe)
    lab = np.select([~np.isfinite(pe) | ~np.isfinite(a0), (pe < cfg["min_change"]) & (a0 < cfg["min_change"]),
                     share < 1 / 3, share > 2 / 3], ["silent", "no_time", "pe_led", "tubelet_led"], "mixed")
    return share, lab


def layer_table(cfg, L, keep, cls):
    """Per C75 latent: |size| for PE (worst frozen k), A0, Duplicate (mean dup0 / dup1), swap; signed A0; bucket, share.
    Returns (table, bootstrap draws (1 + n_boot, n_lat) per measure, n clips)."""
    S = pd.read_parquet(A_DIR / "pe_spectrum/spectrum.parquet").query("model == 'vm' and L == @L").reset_index(drop=True)
    com, st = load_layer(cfg, L, S.latent.values, keep)
    w = boot_weights(cls[com], cfg)
    sz = lambda c, base: sizes(st[c], st[base], w, cfg["r_floor"])
    with np.errstate(all="ignore"):
        B = dict(pe=np.nanmax(np.abs(np.stack([sz(f"frozen{k}", "R_old") for k in range(8)])), 0),
                 a0_signed=sz("A0", "R"), swap=np.abs(sz("swap", "R")),
                 dup=(np.abs(sz("dup0", "R_old")) + np.abs(sz("dup1", "R_old"))) / 2)
    B["a0"] = np.abs(B["a0_signed"])
    share, lab = buckets(B["pe"][0], B["a0"][0], cfg)
    T = S[["latent", "seg", "ap", "size"]].rename(columns={"size": "pe_size_spectrum"}).assign(
        L=L, **{k: v[0] for k, v in B.items()}, share=share, bucket=lab)
    with np.errstate(all="ignore"):                                            # this run's R vs the 24/11 R files
        a, b = st["R"][0].sum(0), st["R_old"][0].sum(0); m = (a > 0) & (b > 0)   # threshold-edge latents flip: median
        chk = (np.median(np.abs(np.log2(a[m] / b[m]))), st["R"][1].sum() / st["R_old"][1].sum())
    return T, B, len(com), chk


def ci(x):
    """'point [lo, hi]': row 0 = point estimate, rows 1: = class-bootstrap draws (95% percentile interval)."""
    return f"{x[0]:.3f} [{np.nanpercentile(x[1:], 2.5):.3f}, {np.nanpercentile(x[1:], 97.5):.3f}]"


def spearman_rows(a, b):
    """Spearman r per row of two (B, n_lat) arrays, over latents finite in both."""
    m = np.isfinite(a) & np.isfinite(b)
    return np.array([pd.Series(x[k]).corr(pd.Series(y[k]), method="spearman") for x, y, k in zip(a, b, m)])


def mixed_frac(pe, a0, cfg):
    """Fraction of timed latents (pe_led / mixed / tubelet_led) that are mixed: both clocks move them comparably."""
    lab = buckets(pe, a0, cfg)[1]
    return (lab == "mixed").sum() / np.isin(lab, ["pe_led", "mixed", "tubelet_led"]).sum()


def layer_summary(cfg, L, T, B, n, chk):
    """One row: clock independence (Spearman), merge (mixed fraction vs shuffled null), order vs amount (swap / A0)."""
    obs = np.array([mixed_frac(p, a, cfg) for p, a in zip(B["pe"], B["a0"])])
    rng = np.random.default_rng(cfg["seed"])
    fin = np.isfinite(B["pe"][0]) & np.isfinite(B["a0"][0])                    # shuffle only latents finite on both
    null = np.array([mixed_frac(B["pe"][0][fin], rng.permutation(B["a0"][0][fin]), cfg) for _ in range(cfg["n_boot"])])
    tl = (T.bucket == "tubelet_led").values
    with np.errstate(all="ignore"):
        swap_a0 = np.nanmedian(B["swap"][:, tl] / B["a0"][:, tl], 1)
    return dict(L=L, n_clips=n, n_lat=len(T), R_vs_old_median_abs_log2=round(float(chk[0]), 4), R_vs_old_mass_ratio=round(float(chk[1]), 4),
                spearman_a0_pe=ci(spearman_rows(B["a0"], B["pe"])), spearman_a0_dup=ci(spearman_rows(B["a0"], B["dup"])),
                mixed_frac=ci(obs), mixed_null_mean=round(float(null.mean()), 3),
                mixed_obs_over_null=round(float(obs[0] / null.mean()), 2), mixed_p_perm=float((null >= obs[0]).mean()),
                swap_over_a0_tubelet_led=ci(swap_a0))


def bucket_table(T):
    """Per layer x bucket: n, share of the layer's AP, median sizes, swap / A0, fraction of latents A0 turns down."""
    T = T.assign(swap_over_a0=T.swap / T.a0, a0_down=T.a0_signed < 0)
    g = T.groupby(["L", "bucket"])
    out = g.agg(n=("latent", "size"), med_pe=("pe", "median"), med_a0=("a0", "median"), med_dup=("dup", "median"),
                med_swap=("swap", "median"), med_swap_over_a0=("swap_over_a0", "median"), a0_frac_down=("a0_down", "mean"))
    return out.join((g.ap.sum() / T.groupby("L").ap.sum()).rename("ap_share")).round(3).reset_index()


def accuracy(cfg, cls):
    """VM top-1 (%) per condition on all clips and on R-correct clips (dup0 / dup1 from the 27/11 run)."""
    z, d = np.load(cfg["out"] / "L5.npz"), np.load(cfg["pe_dir"] / "dup_L5.npz")
    P = {c: (z["row"], z[f"top1_{c}"]) for c in cfg["alphas_real"]}
    P.update({c: (d[f"row_R_{c}"], d[f"pred_R_{c}"]) for c in ("dup0", "dup1")})
    ok = set(z["row"][z["top1_R"] == cls[z["row"]]])
    return pd.DataFrame([dict(cond=c, all=100 * (p == cls[r]).mean(),
                              r_correct=100 * (p == cls[r])[[i in ok for i in r]].mean()) for c, (r, p) in P.items()]).round(1)


def mechanism(cfg):
    """Weights: norms, per-channel cos(W0, W1). Change term over all clip tokens: size vs content, link to pixel diff,
    fixed-offset share (1 = PE-like), participation ratio, share of its variance inside the content term's top PCs."""
    from transformers import VideoMAEForVideoClassification
    from ToT_utils import CHECKPOINT_REGISTRY
    conv = VideoMAEForVideoClassification.from_pretrained(CHECKPOINT_REGISTRY[("videomae", "ssv2")]).videomae.embeddings.patch_embeddings.projection
    W, S, A = split_weights(conv); W0, W1 = W[:, :, 0].flatten(1), W[:, :, 1].flatten(1)
    c = np.load(cfg["out"] / "change.npz"); n = int(c["n"]); na, ns, dn = c["norm_at"], c["norm_st"], c["pixdiff"]
    cov = lambda k: c[f"xx_{k}"] / n - np.outer(c[f"sum_{k}"], c[f"sum_{k}"]) / n**2
    ev_a, (_, U) = np.linalg.eigvalsh(cov("at"))[::-1], np.linalg.eigh(cov("st"))
    still, moving = dn <= np.quantile(dn, .1), dn >= np.quantile(dn, .9)
    m = dict(norm_W0=W0.norm(), norm_W1=W1.norm(), norm_S=S.norm(), norm_A=A.norm(),
             cos_W0_W1_median=torch.nn.functional.cosine_similarity(W0, W1, dim=1).median(), n_tokens=n,
             change_energy_share=(na**2).sum() / ((na**2).sum() + (ns**2).sum()), a_over_s_median=np.median(na / ns),
             a_over_s_still10=np.median(na[still] / ns[still]), a_over_s_moving10=np.median(na[moving] / ns[moving]),
             r_change_vs_pixdiff=np.corrcoef(na, dn)[0, 1], mean_vector_share=n * (c["sum_at"] / n) @ (c["sum_at"] / n) / (na**2).sum(),
             participation_ratio=ev_a.sum()**2 / (ev_a**2).sum())
    m.update({f"change_var_in_content_top{k}": np.trace(U[:, -k:].T @ cov("at") @ U[:, -k:]) / np.trace(cov("at")) for k in cfg["n_pcs"]})
    return pd.DataFrame([{k: float(v) for k, v in m.items()}]).round(4)


def synth_curves(cfg, T):
    """Per layer x bucket on the moving synthetic clips: median clip-total response y(alpha) / y(1) (latent-clip pairs with
    y(1) above the layer's 10th percentile of firing values), static -> slow -> fast gains, swap vs opposite direction."""
    d = np.load(cfg["out"] / "synth.npz"); nm, al = list(d["names"]), [float(a) for a in d["alphas"]]
    mv = np.array(["static" not in n for n in nm]); out = []
    for L in cfg["layers"]:
        Y = d[f"L{L}"].astype(np.float32).sum(2)                                # (clips, alphas, F)
        y1 = Y[mv, al.index(1.0)]; thr = np.percentile(y1[y1 > 0], 10)
        for b, g in T[T.L == L].groupby("bucket"):
            lat = g.latent.values; ok = y1[:, lat] > thr
            row = {f"y({a:g})/y(1)": np.median((Y[mv, i][:, lat] / np.where(ok, y1[:, lat], np.nan))[ok]) for i, a in enumerate(al)}
            out.append(dict(L=L, bucket=b, n_lat=len(lat), n_pairs=int(ok.sum()), **row, **synth_tuning(Y, nm, al, lat, d["change_norm"])))
    return pd.DataFrame(out).round(3)


def synth_tuning(Y, nm, al, lat, cn):
    """Median over latents: log2 slow / static and fast / slow (ball + pyramid x 8 directions averaged), the change term's
    own log2 fast / slow, and r over the 8 directions of swap at theta vs the real clip at theta + 180."""
    dirs, objs = range(0, 360, 45), ("ball", "pyramid")
    ix = lambda o, s, t: nm.index(f"{o}_dir_{t:03d}_{s}_center")
    y, ysw = Y[:, al.index(1.0)][:, lat] + 1e-3, Y[:, al.index(-1.0)][:, lat] + 1e-3
    mean = lambda s: np.mean([y[ix(o, s, t)] for o in objs for t in dirs], 0)
    static = np.mean([y[nm.index(f"{o}_static_center")] for o in objs], 0)
    def r(o, s):
        a = np.stack([ysw[ix(o, s, t)] for t in dirs]); b = np.stack([y[ix(o, s, (t + 180) % 360)] for t in dirs])
        a, b = a - a.mean(0), b - b.mean(0)
        with np.errstate(all="ignore"):
            return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
    return dict(log2_slow_over_static=np.median(np.log2(mean("slow") / static)),
                log2_fast_over_slow=np.median(np.log2(mean("fast") / mean("slow"))),
                change_log2_fast_over_slow=np.log2(np.mean([cn[ix(o, "fast", t)] / cn[ix(o, "slow", t)] for o in objs for t in dirs])),
                r_swap_vs_opposite=np.nanmedian(np.nanmedian([r(o, s) for o in objs for s in ("slow", "fast")], 0)))


def analyse(cfg):
    """R-correct gate (this run's VM top-1), per-layer latent tables and summaries, then every table to CSV + stdout."""
    cls = pd.read_csv(V.CFG["umt_clips"]).class_id.values
    z = np.load(cfg["out"] / "L5.npz"); keep = set(z["row"][z["top1_R"] == cls[z["row"]]].tolist())
    tabs, summ = [], []
    for L in cfg["layers"]:
        T, B, n, chk = layer_table(cfg, L, keep, cls); tabs.append(T); summ.append(layer_summary(cfg, L, T, B, n, chk))
    T = pd.concat(tabs); T.to_csv(cfg["out"] / "latents.csv", index=False)
    res = dict(identities=pd.read_csv(cfg["out"] / "identities.csv"), mechanism=mechanism(cfg), accuracy=accuracy(cfg, cls),
               summary=pd.DataFrame(summ), buckets=bucket_table(T))
    if (cfg["out"] / "synth.npz").exists():
        res["synth"] = synth_curves(cfg, T)
    for k, v in res.items():
        v.to_csv(cfg["out"] / f"{k}.csv", index=False); print(f"\n== {k}\n{v.to_string(index=False)}", flush=True)


if __name__ == "__main__":
    assert "CLIP_CSV" not in os.environ, "row ids assume the default 696-clip list (dup / frozen files use it)"
    CFG["out"].mkdir(parents=True, exist_ok=True)
    {"real": run_real, "synth": run_synth, "analyse": analyse}[CFG["mode"]](CFG)
