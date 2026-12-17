"""17/12/26: main-text version of frozen_pe_profiles.py: one latent per backbone on one axis, one column wide.
x = position in the clip (VM 8 tubelets, UMT 12 frames, TF 8 frames, all mapped to 0..1); left = real PE,
right = time PE frozen at k (legend: frozen/real total); each latent / its own real-PE peak. Full grid stays in the appendix.
Usage: uv run python src/stage3_analysis/visualisation/frozen_pe_profiles_small.py"""
import numpy as np
import matplotlib.pyplot as plt
import frozen_pe_profiles as G

CFG = {"picks": [("vm", 5, 3938, "#257de0"), ("umt", 5, 5872, "#00b894"), ("tf", 5, 2698, "#ee7fac")],
       "names": {"vm": "VM", "umt": "UMT", "tf": "TF"}, "size": (3.3, 1.7),
       "out": G.CFG["out"] / "frozen_pe_profiles_small"}


def main():
    fig, (al, ar) = plt.subplots(1, 2, figsize=CFG["size"], sharey=True)
    for m, L, lat, col in CFG["picks"]:
        R, F = G.profiles(m, L, [lat]); r, f = R[:, 0], F[:, :, 0]
        kw, ratio = G.worst_k(r, f); k = G.CFG["k_fixed"].get(lat, kw)
        x, top = np.linspace(0, 1, len(r)), r.max()
        al.plot(x, r / top, color=col, lw=1.4, marker="o", ms=2, )
        ar.plot(x, f[k] / top, color=col, lw=1.4, marker="o", ms=2, mfc="white", label=f"{CFG['names'][m]} #{lat} (×{ratio[k]:.2f})")
        print(f"{m} L{L} #{lat}: k={k}, frozen/real total x{ratio[k]:.2f}", flush=True)
    for ax, t in ((al, "real PE"), (ar, "time PE frozen")):
        ax.set_title(t, fontsize=8); ax.set_xlabel("position in clip", fontsize=7); ax.set_ylim(0, 1.05)
        ax.tick_params(labelsize=6); ax.spines[["top", "right"]].set_visible(False)
    ar.legend(fontsize=5.5, frameon=False, loc="upper right"); al.set_ylabel("activation / real peak", fontsize=7); fig.tight_layout(w_pad=0.8)
    fig.savefig(f"{CFG['out']}.png", dpi=300); fig.savefig(f"{CFG['out']}.pdf"); plt.close(fig)
    print(f"-> {CFG['out']}.png / .pdf")


if __name__ == "__main__":
    main()
