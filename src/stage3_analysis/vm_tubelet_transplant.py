"""03/12/26: VideoMAE change-term transplant on move up (45) / move down (43). Each clip keeps its own content S(f0+f1)
but gets another clip's change term A(g0-g1): from a random clip of the opposite class (opp) or of an unrelated class
(ref). Pixel space, exact: f0' = (f0+f1)/2 + (g0-g1)/2, f1' = (f0+f1)/2 - (g0-g1)/2. Also dup0 and swap on the same clips.
Question: do up- / down-preferring latents trade places (separate up and down features), or do they hold while the
up-vs-down margin moves (direction read from elsewhere, e.g. by sign)?   CPU, local.
Usage: MODE=run|analyse [N_PER_CLASS=120] uv run python src/stage3_analysis/vm_tubelet_transplant.py"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "stage3_analysis")]
import vm_layer_pe_characterise as V
import vm_tubelet_clock as TC

CFG = dict(mode=os.environ.get("MODE", "analyse"), up=45, down=43, n_per_class=int(os.environ.get("N_PER_CLASS", 120)),
           seed=0, layers=(5, 7, 9), conds=("R", "opp", "ref", "dup0", "swap"), auroc_cut=0.7,
           clock_conds=("R", "dup0", "dup1", "frozen", "frozen_dup0", "frozen_dup1"),
           abl_target=int(os.environ.get("TARGET", 4775)), abl_layer=9,
           ap_layers=tuple(int(x) for x in os.environ.get("LAYERS", "9").split(",")), n_boot=500,
           pairs=ROOT / "outputs/analysis/videomae_vision_pair_contrast/per_clip.parquet",
           pool=ROOT / "outputs/analysis/umt_layer_pe_characterise/clips.csv",
           std_ap=ROOT / "outputs/analysis/dfa_mass_delta_vm_c1/dfa_mass_delta_vm_c1_ssv2_all174_thrfix_l{}_job7ep_k64.parquet",
           clock=ROOT / "outputs/analysis/vm_tubelet_clock/latents.csv", out=ROOT / "outputs/analysis/vm_tubelet_transplant", device="cpu")


def donor_table(cfg):
    """n_per_class up + down clips; per clip one random opposite-class donor (from the same sample) and one random
    unrelated-class donor (UMT's 696-clip pool minus classes 43 / 45). Fixed seed."""
    rng = np.random.default_rng(cfg["seed"])
    r = pd.read_parquet(cfg["pairs"]).query("condition == 'R'")[["clip_id", "true_class"]].astype({"clip_id": str})
    t = pd.concat([g.sample(cfg["n_per_class"], random_state=cfg["seed"]) for _, g in r.groupby("true_class")])
    pool = pd.read_csv(cfg["pool"], dtype={"clip_id": str}).query("class_id not in [43, 45]").clip_id.values
    opp = {c: t[t.true_class != c].clip_id.values for c in (cfg["up"], cfg["down"])}
    return t.assign(opp=[rng.choice(opp[c]) for c in t.true_class], ref=rng.choice(pool, len(t))).reset_index(drop=True)


def transplant(pv, dv):
    """Keep pv's pair content, take dv's within-pair change: (1, T, C, H, W) -> same shape."""
    m, d = (pv[:, 0::2] + pv[:, 1::2]) / 2, (dv[:, 0::2] - dv[:, 1::2]) / 2
    out = pv.clone(); out[:, 0::2], out[:, 1::2] = m + d, m - d
    return out


def forward(model, saes, pv):
    """Logits (174,) and per capture layer the (8, F) SAE frame profile over all tokens (as vm_tubelet_clock.forward)."""
    cap = {}
    hook = lambda L: lambda m, i, o: cap.__setitem__(L, o[0] if isinstance(o, tuple) else o)
    hs = [model.videomae.encoder.layer[L].register_forward_hook(hook(L)) for L in saes]
    with torch.no_grad():
        logits = model(pixel_values=pv.float()).logits[0].numpy()
        prof = {L: sae.encode(cap[L][0] - dm)[1].view(8, 196, -1).sum(1).numpy().astype(np.float16) for L, (sae, dm) in saes.items()}
    [h.remove() for h in hs]
    return logits, prof


def run(cfg):
    """Per clip x {R, opp, ref, dup0, swap}: logits + SAE profiles. Checks the transplant identity at the embedding once."""
    t = donor_table(cfg); t.to_csv(cfg["out"] / "clips.csv", index=False)
    model, proc, saes = V.load_all(dict(V.CFG, device="cpu", layers=cfg["layers"])); vc = dict(V.CFG, device="cpu", num_workers=0)
    L = lambda ids: V.loader(list(ids), vc["video_dir"], "R", proc, vc)
    acc = {"logits": {c: [] for c in cfg["conds"]}, **{L_: {c: [] for c in cfg["conds"]} for L_ in cfg["layers"]}}
    for n, ((pv, _), (ov, _), (rv, _)) in enumerate(zip(L(t.clip_id), L(t.opp), L(t.ref))):
        x = dict(R=pv, opp=transplant(pv, ov), ref=transplant(pv, rv), dup0=V.dup_frames(pv, "dup0"),
                 swap=pv[:, [i ^ 1 for i in range(pv.shape[1])]])           # swap: frames 2k <-> 2k+1
        if n == 0:
            check_identity(model, pv, ov, x["opp"])
        for c in cfg["conds"]:
            lg, p = forward(model, saes, x[c]); acc["logits"][c].append(lg); [acc[L_][c].append(p[L_]) for L_ in cfg["layers"]]
        print(n + 1, flush=True)
    save(cfg, acc)


def check_identity(model, pv, dv, xt):
    """Assert the pixel transplant equals S(f0+f1) + A(g0-g1) + bias at the patch embedding."""
    conv = model.videomae.embeddings.patch_embeddings.projection; W, S, A = TC.split_weights(conv)
    st, _, _ = TC.terms(S, A, pv); _, at, _ = TC.terms(S, A, dv)
    with torch.no_grad():
        emb = model.videomae.embeddings.patch_embeddings(xt.float())[0]
    err = (emb - (st + at + conv.bias)).abs().max().item()
    assert err < 1e-3, err
    print("transplant identity, max |diff| at embedding:", err, flush=True)


def save(cfg, acc):
    """logits.npz: (clips, 174) per condition; L{L}.npz: (clips, 8, F) float16 per condition."""
    np.savez(cfg["out"] / "logits.npz", **{c: np.stack(v) for c, v in acc["logits"].items()})
    for L in cfg["layers"]:
        np.savez(cfg["out"] / f"L{L}.npz", **{c: np.stack(v) for c, v in acc[L].items()})


def boot(n, cfg):
    """(1 + n_boot, n) clip-bootstrap weights; row 0 = every clip once."""
    rng = np.random.default_rng(cfg["seed"])
    return np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(cfg["n_boot"])])


def margins(cfg, t):
    """Up-vs-down logit margin toward the true class per condition: mean, change vs R [CI], % of R pair-correct clips
    flipped to the other class, 174-way top-1."""
    lg = np.load(cfg["out"] / "logits.npz"); s = np.where(t.true_class == cfg["up"], 1.0, -1.0)
    m = {c: s * (lg[c][:, cfg["up"]] - lg[c][:, cfg["down"]]) for c in cfg["conds"]}
    w, ok = boot(len(s), cfg), m["R"] > 0
    return pd.DataFrame([dict(cond=c, margin=round(m[c].mean(), 3), d_margin=TC.ci(w @ (m[c] - m["R"]) / w.sum(1)),
                              pct_flipped=round(100 * (m[c][ok] < 0).mean(), 1),
                              top1=round(100 * (lg[c].argmax(1) == t.true_class.values).mean(), 1)) for c in cfg["conds"]])


def latent_shifts(cfg, t):
    """Latents grouped by R activation AUROC (up vs down clips): own-class-preferring, other-class-preferring, neutral
    (|AUROC - 0.5| <= 0.1, active on >= 50% of clips of both classes). Per side x condition: median signed spectrum term
    (condition vs R, shift-adjusted, clip-bootstrap CI) and fraction of the group turned down."""
    from umt_vision_pair_aggregate import auroc
    up, rows = (t.true_class == cfg["up"]).values, []
    for L in cfg["layers"]:
        z = np.load(cfg["out"] / f"L{L}.npz"); R = z["R"].astype(np.float32).sum(1); au = auroc(R, up)
        act = lambda m: (R[m] > 0).mean(0) >= .5
        grp = dict(up=au >= cfg["auroc_cut"], down=au <= 1 - cfg["auroc_cut"], neutral=(np.abs(au - .5) <= .1) & act(up) & act(~up))
        for side, m, own, oth in (("up clips", up, "up", "down"), ("down clips", ~up, "down", "up")):
            w = boot(m.sum(), cfg)
            for c in cfg["conds"][1:]:
                for g, k in (("own-class", own), ("other-class", oth), ("neutral", "neutral")):
                    lat = np.where(grp[k])[0]
                    sz = TC.sizes(TC.clip_stats(z[c][m], lat), TC.clip_stats(z["R"][m], lat), w, 1e-3)
                    rows.append(dict(L=L, side=side, cond=c, group=g, n_lat=len(lat), med_log2=TC.ci(np.nanmedian(sz, 1)),
                                     frac_down=round(float(np.nanmean(sz[0] < 0)), 2)))
    return pd.DataFrame(rows)


def run_ap(cfg):
    """AP stage (spliced SAE, DFAEngine as the 19/11 pair contrast): per layer x clip x {R, opp, ref}, latent totals z
    and AP = grad x z summed over tokens, backward from logit(up) - logit(down) (positive = pushes toward up)."""
    from dfa_engine import DFAEngine
    from ToT_utils import resolve_sae_checkpoint
    from umt_vision_pair_contrast import contrast_dfa
    t = pd.read_csv(cfg["out"] / "clips.csv", dtype={"clip_id": str, "opp": str, "ref": str})
    for L in cfg["ap_layers"]:
        r, acc = resolve_sae_checkpoint("videomae", L, dataset_name="ssv2", sae_k=64, job_label="7ep"), {}
        with DFAEngine("videomae", r["sae_path"], r["dim_mean_path"], layer=L, device="cpu") as eng:
            vc = dict(V.CFG, device="cpu", num_workers=0); ld = lambda ids: V.loader(list(ids), vc["video_dir"], "R", eng._processor, vc)
            for n, ((pv, _), (ov, _), (rv, _)) in enumerate(zip(ld(t.clip_id), ld(t.opp), ld(t.ref))):
                for c, x in dict(R=pv, opp=transplant(pv, ov), ref=transplant(pv, rv)).items():
                    lg, z, ap = contrast_dfa(eng, x, cfg["up"], cfg["down"])
                    for k, v in dict(logits=lg, z=z.sum(0), ap=ap.sum(0)).items():
                        acc.setdefault(f"{k}_{c}", []).append(v.float().cpu().numpy())
                print(L, n + 1, flush=True)
        np.savez(cfg["out"] / f"ap_L{L}.npz", **{k: np.stack(v) for k, v in acc.items()})


def ap_groups(cfg, d, up):
    """(clips, F) masks: own-class / other-class preferring (R AUROC cut, per clip's side), polarity (|AUROC - .5| <= .1,
    AP helps the true class on both sides under R: 19/11 definition), rest."""
    from umt_vision_pair_aggregate import auroc
    au, apR = auroc(d["z_R"], up), d["ap_R"]
    pol = (np.abs(au - .5) <= .1) & (apR[up].mean(0) > 0) & (apR[~up].mean(0) < 0)
    hi, lo = au >= cfg["auroc_cut"], au <= 1 - cfg["auroc_cut"]
    own, oth = np.where(up[:, None], hi, lo), np.where(up[:, None], lo, hi)
    return dict(own=own, other=oth, polarity=np.broadcast_to(pol, own.shape), rest=~(own | oth | pol)), pol


def ap_readout(cfg, t):
    """Summed AP toward the true class per group and condition, change vs R [CI]; polarity latents' AP sign flips."""
    up = (t.true_class == cfg["up"]).values; s, w, rows, flips = np.where(up, 1.0, -1.0)[:, None], boot(len(t), cfg), [], []
    for L in cfg["ap_layers"]:
        d = np.load(cfg["out"] / f"ap_L{L}.npz"); grp, pol = ap_groups(cfg, d, up)
        for c in ("R", "opp", "ref"):
            for g, m in grp.items():
                v, dv = (s * d[f"ap_{c}"] * m).sum(1), (s * (d[f"ap_{c}"] - d["ap_R"]) * m).sum(1)
                rows.append(dict(L=L, cond=c, group=g, n_lat_mean=round(float(m.sum(1).mean()), 1),
                                 ap_toward_true=round(float(v.mean()), 3), d_vs_R=TC.ci(w @ dv / w.sum(1))))
            for side, m in (("up", up), ("down", ~up)):
                a0, a1 = d["ap_R"][m][:, pol].mean(0), d[f"ap_{c}"][m][:, pol].mean(0)
                flips.append(dict(L=L, cond=c, side=side, n_polarity=int(pol.sum()), frac_sign_flip=round(float(np.mean(np.sign(a0) != np.sign(a1))), 3)))
    return pd.DataFrame(rows), pd.DataFrame(flips)


def kinds(cfg, z, up):
    """Per latent, from R activation AUROC (up vs down clips): up_pref / down_pref (cut) / direction_blind / other."""
    from umt_vision_pair_aggregate import auroc
    au, c = auroc(z, up), cfg["auroc_cut"]
    return np.select([au >= c, au <= 1 - c, np.abs(au - .5) <= .1], ["up_pref", "down_pref", "direction_blind"], "other")


def ap_mass(cfg, t, L):
    """Share of positive AP toward the true class in R held by each latent kind: pair-margin AP on these clips and the
    standard all-174 true-class AP (thrfix, SL clips of the same class); plus kinds among the top-20 drivers."""
    d, up = np.load(cfg["out"] / f"ap_L{L}.npz"), (t.true_class == cfg["up"]).values
    k, A = kinds(cfg, d["z_R"], up), pd.read_parquet(str(cfg["std_ap"]).format(L), columns=["class_id", "signed_vec_R"])
    rows = []
    for side, m, sgn, cls in (("up clips", up, 1, cfg["up"]), ("down clips", ~up, -1, cfg["down"])):
        pos = np.clip((sgn * d["ap_R"][m]).mean(0), 0, None)
        std = np.clip(np.stack(A.query("class_id == @cls").signed_vec_R.values).mean(0), 0, None)
        top = pd.Series(k[np.argsort(-pos)[:20]]).value_counts()
        rows += [dict(L=L, side=side, kind=q, n=int((k == q).sum()), count_share=round(float((k == q).mean()), 4),
                      pair_ap_share=round(float(pos[k == q].sum() / pos.sum()), 3), std_ap_share=round(float(std[k == q].sum() / std.sum()), 3),
                      n_in_top20=int(top.get(q, 0))) for q in ("up_pref", "down_pref", "direction_blind", "other")]
    return pd.DataFrame(rows)


def direction_features(cfg, t, L):
    """Up / down features (R AUROC cut): Spearman of own-class AP mass in R with the opp-specific activation rise
    (log2 opp/R minus ref/R) on the other class's clips; share voting for their own class on the other class's clips;
    tubelet clock position from vm_tubelet_clock (A0 size, PE size, tubelet share; C75 latents only) vs the layer."""
    d, up = np.load(cfg["out"] / f"ap_L{L}.npz"), (t.true_class == cfg["up"]).values
    k, zR, C = kinds(cfg, d["z_R"], up), d["z_R"], pd.read_csv(cfg["clock"]).query("L == @L").set_index("latent")
    lr = lambda c, m: np.log2((d[f"z_{c}"][m].mean(0) + 1e-3) / (zR[m].mean(0) + 1e-3))
    rows = []
    for own, m, sgn in (("up_pref", up, 1), ("down_pref", ~up, -1)):
        lat = np.where(k == own)[0]; pos = np.clip((sgn * d["ap_R"][m]).mean(0), 0, None)[lat]
        rise = (lr("opp", ~m) - lr("ref", ~m))[lat]; c = C.reindex(lat).dropna(subset=["a0"])
        rows.append(dict(L=L, kind=own, n=len(lat), spearman_ap_vs_opp_rise=round(pd.Series(pos).corr(pd.Series(rise), method="spearman"), 2),
                         med_opp_rise_top_ap_half=round(float(np.median(rise[pos >= np.median(pos)])), 2),
                         votes_own_on_other_clips=round(float(np.mean((sgn * d["ap_R"][~m]).mean(0)[lat] > 0)), 2),
                         n_in_c75=len(c), med_a0=round(c.a0.median(), 2), med_pe=round(c.pe.median(), 2), med_share=round(c.share.median(), 2),
                         layer_med_a0=round(C.a0.median(), 2), layer_med_pe=round(C.pe.median(), 2), layer_med_share=round(C.share.median(), 2),
                         frac_strong_movers=round(float(c.strong.mean()), 2), layer_frac_strong=round(float(C.strong.mean()), 2)))
    return pd.DataFrame(rows)


def tail(model, x, L):
    """Layers L+1.. and the classification head from layer L's output x (1, N, D) -> logits (174,)."""
    v = model.videomae
    for lay in v.encoder.layer[L + 1:]:
        x = lay(x); x = x[0] if isinstance(x, tuple) else x
    x = v.layernorm(x) if v.layernorm is not None else x
    return model.classifier(model.fc_norm(x.mean(1)) if model.fc_norm is not None else x[:, 0])[0]


def ablation_arms(cfg, t, L):
    """Arms (name -> latent list): the target alone + 3 nearest-mass single controls; all up / down features (R AUROC
    cut) + one nearest-mass control per member (umt_bridge_phase3.mass_controls). Pools exclude every up / down feature."""
    from umt_bridge_phase3 import mass_controls
    d, up = np.load(cfg["out"] / f"ap_L{L}.npz"), (t.true_class == cfg["up"]).values
    k, mass = kinds(cfg, d["z_R"], up), d["z_R"].mean(0); f = cfg["abl_target"]
    pool = set(np.where((mass > 0) & ~np.isin(k, ["up_pref", "down_pref"]))[0].tolist()) - {f}
    near = sorted(pool, key=lambda j: abs(mass[j] - mass[f]))[:3]
    arms = {f"f{f}": [f], **{f"ctrl{i}_f{f}": [c] for i, c in enumerate(near)}}
    for g in ("up_pref", "down_pref"):
        feats = np.where(k == g)[0]; arms[g] = feats.tolist()
        arms[f"ctrl_{g}"] = mass_controls(mass, feats, None, None, pool=set(pool) - set(near))[0].tolist()
    return arms, mass


def run_ablate(cfg):
    """Raw-stream mean projection at layer L (umt_vtc_clock_ablation.mean_project: the tokens' component along the arm's
    decoder rows set to dim_mean's): per clip the baseline once, then each arm through tail(). Asserts tail = full."""
    from umt_vtc_clock_ablation import mean_project
    L, t = cfg["abl_layer"], pd.read_csv(cfg["out"] / "clips.csv", dtype={"clip_id": str, "opp": str, "ref": str})
    arms, mass = ablation_arms(cfg, t, L); pd.Series({a: f for a, f in arms.items()}).to_json(cfg["out"] / "abl_arms.json")
    model, proc, saes = V.load_all(dict(V.CFG, device="cpu", layers=(L,))); sae, dm = saes[L]; D = sae.get_dictionary().detach()
    cap, vc, out = {}, dict(V.CFG, device="cpu", num_workers=0), {a: [] for a in ["base", *arms]}
    model.videomae.encoder.layer[L].register_forward_hook(lambda m, i, o: cap.__setitem__("x", o[0] if isinstance(o, tuple) else o))
    ids = list(t.clip_id.head(int(os.environ.get("MAX_CLIPS", 0)) or None))     # MAX_CLIPS: smoke only
    for n, (pv, _) in enumerate(V.loader(ids, vc["video_dir"], "R", proc, vc)):
        with torch.no_grad():
            full = model(pixel_values=pv.float()).logits[0]; x = cap["x"]
            base = tail(model, x, L); assert (base - full).abs().max() < 1e-3, (base - full).abs().max()
            out["base"].append(base.numpy())
            for a, f in arms.items():
                out[a].append(tail(model, mean_project(x[0], D[f], dm)[None], L).numpy())
        print(n + 1, flush=True)
    np.savez(cfg["out"] / f"abl_L{L}_f{cfg['abl_target']}.npz", **{a: np.stack(v) for a, v in out.items()})


def abl_readout(cfg, t):
    """Per arm x side (up / down / all clips): change vs baseline in the up/down margin toward the true class [CI],
    in the true-class logit, and in 174-way top-1 (points) on the clips the baseline gets right."""
    z = np.load(cfg["out"] / f"abl_L{cfg['abl_layer']}_f{cfg['abl_target']}.npz"); y = t.true_class.astype(int).values
    up = y == cfg["up"]; s = np.where(up, 1.0, -1.0); ok = z["base"].argmax(1) == y; rows = []
    mg = lambda lg: s * (lg[:, cfg["up"]] - lg[:, cfg["down"]])
    for side, m in (("up clips", up), ("down clips", ~up), ("all", np.ones_like(up))):
        w = boot(m.sum(), cfg)
        for a in [k for k in z.files if k != "base"]:
            dm, dt = (mg(z[a]) - mg(z["base"]))[m], (z[a] - z["base"])[np.arange(len(y)), y][m]
            rows.append(dict(side=side, arm=a, n=int(m.sum()), d_margin=TC.ci(w @ dm / w.sum(1)), d_true_logit=round(float(dt.mean()), 3),
                             d_top1_on_base_correct=round(float(100 * ((z[a].argmax(1) == y)[m & ok].mean() - 1)), 1)))
    return pd.DataFrame(rows)


def run_clock2x2(cfg):
    """Both clocks x {on, off} on the input: R, dup0 / dup1 (tubelet change 0), frozen (tubelet 0's PE on all 8: time
    PE off), frozen + dup0 / dup1. Per clip: logits and L5 / L9 SAE clip totals (all tokens)."""
    t = pd.read_csv(cfg["out"] / "clips.csv", dtype={"clip_id": str, "opp": str, "ref": str})
    model, proc, saes = V.load_all(dict(V.CFG, device="cpu", layers=(5, 9))); emb = model.videomae.embeddings
    pe = {"full": emb.position_embeddings, "frozen": V.pe_variant(emb.position_embeddings, "frozen")}
    vc, acc = dict(V.CFG, device="cpu", num_workers=0), {}
    ids = list(t.clip_id.head(int(os.environ.get("MAX_CLIPS", 0)) or None))
    for n, (pv, _) in enumerate(V.loader(ids, vc["video_dir"], "R", proc, vc)):
        for c in cfg["clock_conds"]:
            emb.position_embeddings = pe["frozen" if c.startswith("frozen") else "full"]
            x = V.dup_frames(pv, c.split("_")[-1]) if "dup" in c else pv
            lg, prof = forward(model, saes, x)
            for k, v in dict(logits=lg, z5=prof[5].astype(np.float32).sum(0), z9=prof[9].astype(np.float32).sum(0)).items():
                acc.setdefault(f"{k}_{c}", []).append(v)
        emb.position_embeddings = pe["full"]; print(n + 1, flush=True)
    np.savez(cfg["out"] / "clock2x2.npz", **{k: np.stack(v) for k, v in acc.items()})


def clock_readout(cfg, t):
    """Fraction of R left (clip-mean target activation, or top-1 on R-correct clips) under dup (dup0 / dup1 mean), frozen
    PE and both; both vs the additive (r_dup + r_frozen - 1) and multiplicative (r_dup x r_frozen) predictions [CI]."""
    z, y = np.load(cfg["out"] / "clock2x2.npz"), t.true_class.astype(int).values; up = y == cfg["up"]
    k = kinds(cfg, np.load(cfg["out"] / "ap_L9.npz")["z_R"], up)
    ok = z["logits_R"].argmax(1) == y
    tg = {f"#{cfg['abl_target']} (up clips)": (up, lambda c: z[f"z9_{c}"][:, cfg["abl_target"]]),
          "up group (up clips)": (up, lambda c: z[f"z9_{c}"][:, k == "up_pref"].sum(1)),
          "down group (down clips)": (~up, lambda c: z[f"z9_{c}"][:, k == "down_pref"].sum(1)),
          "top-1 (R-correct clips)": (ok, lambda c: (z[f"logits_{c}"].argmax(1) == y).astype(float))}
    rows = []
    for name, (m, f) in tg.items():
        w = boot(m.sum(), cfg); r = lambda c: (w @ f(c)[m]) / (w @ f("R")[m])
        d, fr = (r("dup0") + r("dup1")) / 2, r("frozen"); bo = (r("frozen_dup0") + r("frozen_dup1")) / 2
        rows.append(dict(target=name, n=int(m.sum()), dup=TC.ci(d), frozen=TC.ci(fr), both=TC.ci(bo),
                         both_minus_additive=TC.ci(bo - (d + fr - 1)), both_minus_product=TC.ci(bo - d * fr)))
    return pd.DataFrame(rows)


def run_attr(cfg):
    """#4250 method (umt_clock_downstream_ablation.attribute), raw stream, unablated: grad of the target's clip-summed L9
    activation w.r.t. the L5 tokens g, split over the L5 dictionary: A_f = sum_tokens z_f (d_f . g); last column =
    remainder (x - zD) . g. Up clips only. Out: attr_L5_f<target>.npz (clips, F + 1)."""
    t = pd.read_csv(cfg["out"] / "clips.csv", dtype={"clip_id": str}); t = t[t.true_class.astype(int) == cfg["up"]]
    model, proc, saes = V.load_all(dict(V.CFG, device="cpu", layers=(5, 9))); (s5, m5), (s9, m9) = saes[5], saes[9]
    D5, st, vc, out = s5.get_dictionary().detach(), {}, dict(V.CFG, device="cpu", num_workers=0), []
    def leaf(m, i, o):
        x = (o[0] if isinstance(o, tuple) else o).detach().requires_grad_(True); st["x5"] = x
        return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
    model.videomae.encoder.layer[5].register_forward_hook(leaf)
    model.videomae.encoder.layer[9].register_forward_hook(lambda m, i, o: st.__setitem__("x9", o[0] if isinstance(o, tuple) else o))
    for n, (pv, _) in enumerate(V.loader(list(t.clip_id), vc["video_dir"], "R", proc, vc)):
        model(pixel_values=pv.float())
        y = s9.encode(st["x9"][0] - m9)[1][:, cfg["abl_target"]].sum(); g, = torch.autograd.grad(y, st["x5"])
        with torch.no_grad():
            x, g = st["x5"][0], g[0]; z = s5.encode(x - m5)[1]
            out.append(torch.cat([(z * (g @ D5.T)).sum(0), ((x - z @ D5) * g).sum().view(1)]).numpy())
        print(n + 1, flush=True)
    np.savez(cfg["out"] / f"attr_L5_f{cfg['abl_target']}.npz", attr=np.stack(out), clip_id=t.clip_id.values.astype(str))


def analyse(cfg):
    t = pd.read_csv(cfg["out"] / "clips.csv", dtype={"clip_id": str, "opp": str, "ref": str})
    res = dict(margins=margins(cfg, t), latents=latent_shifts(cfg, t))
    if all((cfg["out"] / f"ap_L{L}.npz").exists() for L in cfg["ap_layers"]):
        res["ap_groups"], res["ap_polarity_flips"] = ap_readout(cfg, t)
        res["ap_mass"] = pd.concat([ap_mass(cfg, t, L) for L in cfg["ap_layers"]])
        res["direction_features"] = pd.concat([direction_features(cfg, t, L) for L in cfg["ap_layers"]])
    if (cfg["out"] / f"abl_L{cfg['abl_layer']}_f{cfg['abl_target']}.npz").exists():
        res["ablation"] = abl_readout(cfg, t)
    if (cfg["out"] / "clock2x2.npz").exists():
        res["clock2x2"] = clock_readout(cfg, t)
    for k, v in res.items():
        v.to_csv(cfg["out"] / f"{k}.csv", index=False); print(f"\n== {k}\n{v.to_string(index=False)}", flush=True)


if __name__ == "__main__":
    CFG["out"].mkdir(parents=True, exist_ok=True)
    {"run": run, "ap": run_ap, "ablate": run_ablate, "clock2x2": run_clock2x2, "attr": run_attr, "analyse": analyse}[CFG["mode"]](CFG)
