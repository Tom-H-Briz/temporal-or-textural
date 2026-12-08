"""08/12/26: #4250 transplant, UMT L9. Put a real move-down clip's #4250 onto R-correct move-up clips; see what happens.
Donors: the 3 R-correct down (43) clips nearest the 90th and the 99th pct of total L9 #4250 SAE activation (baseline
arm of the raw meanproj clock run), averaged per pct. + #393 removal, + mass-matched controls (pick_controls). Per donor: raw-stream coefficient of (x9 - dim_mean) along d_4250, summed per frame.
Edit per recipient token: x' = x - a_own*d + c_t*w*d (a_own = own coefficient, c_t = donor frame-t total,
w = token norm / sum of token norms in that frame). R-correct = raw-model baseline top-1 is the true class.
Usage: MODE=run|analyse [MAX_CLIPS=2] uv run python src/stage3_analysis/umt_4250_transplant.py"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "notebooks"), str(ROOT / "src"), str(ROOT / "src" / "stage3_analysis")]
SRC = ROOT / "outputs/analysis/umt_clock_downstream_L5_meanproj"
CFG = dict(mode=os.environ.get("MODE", "run"), model="umt", layer=9, feat=4250, up_feat=393, up=45, down=43, pcts=(90, 99), n_donors=3,   # 08/12: was 50/75/90/99 x 1 donor
           clips=SRC / "clips.csv", logits=SRC / "logits_R.npy", prof=SRC / "prof_L9_R.npy",
           video_dir=os.environ.get("VIDEO_DIR", str(ROOT / "data/ssv2_val_set")),
           num_workers=int(os.environ.get("NUM_WORKERS", 4)), max_clips=int(os.environ.get("MAX_CLIPS", 0)),
           out=Path(os.environ.get("OUT_DIR", str(ROOT / "outputs/analysis/umt_4250_transplant"))),
           device="cuda" if torch.cuda.is_available() else "cpu")


def pick_clips(cfg):
    """Recipients: R-correct up clips. Donors: per pct, the R-correct down clip whose total L9 #4250 SAE activation
    (summed over frames and patches, baseline arm) is nearest that percentile of the R-correct down clips."""
    c = pd.read_csv(cfg["clips"], dtype={"clip_id": str})
    ok = np.asarray(np.load(cfg["logits"], mmap_mode="r")[:, 0]).argmax(1) == c.class_id.values
    tot = np.asarray(np.load(cfg["prof"], mmap_mode="r")[:, 0, :, cfg["feat"]]).astype(np.float32).sum(1)
    c = c.assign(ok=ok, total=tot)
    rec = c[c.ok & (c.class_id == cfg["up"])].sort_values("clip_id").head(cfg["max_clips"] or None)
    dn = c[c.ok & (c.class_id == cfg["down"])]
    near = lambda p: np.argsort(np.abs(dn.total.values - np.percentile(dn.total, p)))[:cfg["n_donors"]]
    don = pd.concat([dn.iloc[near(p)].assign(pct=p) for p in cfg["pcts"]])     # n_donors nearest clips per pct
    return rec.reset_index(drop=True), don.reset_index(drop=True)


def coef(x, d, m):
    """(N,) raw-stream coefficient of each token along d, measured from dim_mean m (as mean_project): (x - m).d / d.d"""
    return (x - m) @ d / (d @ d)


def transplant(x, d, m, c):
    """x (N, D) recipient tokens, c (12,) donor frame totals. Each frame's total is split over its 196 tokens in
    proportion to token norm, and each token's own component along d is replaced by its share. float64."""
    x64, d64, m64 = x.double(), d.double(), m.double()
    w = x64.norm(dim=1).view(12, 196)
    share = (c.double()[:, None] * w / w.sum(1, keepdim=True)).reshape(-1)
    return (x64 + (share - coef(x64, d64, m64))[:, None] * d64).to(x.dtype)


def remove(x, d, m):
    """Mean projection along one direction (mean_project for k = 1): each token's component along d set to dim_mean's."""
    x64, d64 = x.double(), d.double()
    return (x64 - coef(x64, d64, m.double())[:, None] * d64).to(x.dtype)


def donor_profiles(cfg, st, don):
    """(n_donors, 12): each donor's raw-stream #4250 coefficient summed over each frame's 196 tokens."""
    from umt_mlm_feature_contrast import clip_loader
    from umt_vtc_clock_ablation import clip_pass
    d, out = st["D"][cfg["feat"]].float(), {}
    for pv, i in clip_loader(don, cfg, "R"):
        _, x9, _ = clip_pass(st, pv.to(cfg["device"]))
        out[int(i)] = coef(x9[0], d, st["dm"]).view(12, 196).sum(1)
    assert len(out) == len(don), "a donor clip failed to decode (loader skipped to the next clip)"
    return torch.stack([out[i] for i in range(len(don))])


def pick_controls(cfg):
    """08/12: mass-matched controls for (feat, up_feat): umt_bridge_phase3.mass_controls on the 45/43 VTC contrast arrays,
    as its check_selection_vs_vtc (mean clip mass over up + down clips; pool = active and not discriminative by its
    ratio > max_other filter, inherited from Phase 3). Picked 08/12: #4250 -> #3419, #393 -> #4606."""
    from umt_bridge_phase3 import CFG as P3, discriminative, mass_controls
    d = ROOT / "outputs/analysis/umt_vision_pair_contrast"
    R, lab = np.load(d / "clip_feature_arrays_R.npz"), pd.read_parquet(d / "per_clip.parquet").drop_duplicates("clip_id")
    is_up = (lab.set_index("clip_id").loc[[str(c) for c in R["clip_id"]], "true_class"] == cfg["up"]).to_numpy()
    _, tab = discriminative(R["dfa"], is_up, P3["n_sel"], P3["max_other"])
    ctrl, gap = mass_controls(R["zsum"].mean(0), np.array([cfg["feat"], cfg["up_feat"]]), tab.ratio.to_numpy(), P3["max_other"])
    print(f"controls: #{cfg['feat']} -> #{ctrl[0]}, #{cfg['up_feat']} -> #{ctrl[1]}, mass gaps {gap.round(3)}", flush=True)
    return int(ctrl[0]), int(ctrl[1])


def run(cfg):
    """Per recipient: baseline, batch_base (unedited, inside the batch), then for the real and control latents: one
    transplant arm per pct (mean donor profile), the removal alone, and removal + each transplant -> 174 logits."""
    from vision_pair_phase3 import setup
    from umt_mlm_feature_contrast import clip_loader
    from umt_vtc_clock_ablation import clip_pass, full_logits
    st, (rec, don) = setup(dict(cfg)), pick_clips(cfg)
    c, D, m, rows, done = donor_profiles(cfg, st, don), st["D"].float(), st["dm"], [], set()
    # 08/12: real (#4250 set, #393 removed) and mass-matched control latents, same arms; control gets #4250's exact dose
    sets = [("", cfg["feat"], cfg["up_feat"]), ("c_", *pick_controls(cfg))]
    # 08/12: one dose per pct = the mean frame profile of its n_donors donors (user: average, smooths one clip's timing)
    cd, c = c, torch.stack([c[torch.as_tensor((don.pct == p).values)].mean(0) for p in cfg["pcts"]])
    per = [f"p{p}" for p in cfg["pcts"]] + ["rm"] + [f"p{p}_rm" for p in cfg["pcts"]]
    arms = ["baseline", "batch_base"] + [t + a for t, _, _ in sets for a in per]
    for pv, i in clip_loader(rec, cfg, "R"):
        if int(i) in done:
            continue                                  # the dataset's skip-to-next: already done
        done.add(int(i)); pv = pv.to(cfg["device"])
        with torch.no_grad():
            base, x9, _ = clip_pass(st, pv)
            x, new = x9[0], [x9[0]]
            for _, ft, fr in sets:                           # removal first, so the transplant then lands exact
                xr = remove(x, D[fr], m)
                new += [transplant(x, D[ft], m, cj) for cj in c] + [xr] + [transplant(xr, D[ft], m, cj) for cj in c]
            lg = full_logits(st, pv, torch.stack(new))
        rows += [dict(clip_id=rec.clip_id[int(i)], arm=a, logits=l.cpu().numpy().astype(np.float16))
                 for a, l in zip(arms, [base, *lg])]
    save(cfg, rows, don.assign(**{f"f{t}": cd[:, t].cpu().numpy() for t in range(12)}))   # per-donor profiles


def save(cfg, rows, don):
    cfg["out"].mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(cfg["out"] / "logits.parquet", index=False)
    don.to_csv(cfg["out"] / "donors.csv", index=False)
    print(f"{len(rows)} clip-arm rows; donors:\n{don.drop(columns=['ok'])}")


def analyse(cfg):
    """Per arm vs batch_base: mean change in the down - up margin, % top-1 = down / up, commonest top-1 classes."""
    df = pd.read_parquet(cfg["out"] / "logits.parquet")
    L = np.stack(df.logits.values).astype(np.float32)
    df = df.assign(margin=L[:, cfg["down"]] - L[:, cfg["up"]], top1=L.argmax(1))
    ref = df[df.arm == "batch_base"].set_index("clip_id").margin
    for a, g in df.groupby("arm", sort=False):
        dm = g.margin.values - ref.loc[g.clip_id].values
        print(f"{a:>10}  n={len(g)}  d_margin {dm.mean():+.2f}  top1=down {(g.top1 == cfg['down']).mean():.0%}  "
              f"top1=up {(g.top1 == cfg['up']).mean():.0%}  top-1 counts {g.top1.value_counts().head(4).to_dict()}")


if __name__ == "__main__":
    run(CFG) if CFG["mode"] == "run" else analyse(CFG)
