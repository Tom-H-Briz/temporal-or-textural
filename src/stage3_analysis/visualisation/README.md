# Visualisation scripts — known mess, flagged for a rework

Moved here 03/09/26 as a group, not fixed. These six scripts each render an activation-map figure (video frames + a signed-activation overlay, one row per perturbation condition), but they were written independently over time rather than sharing one implementation:

- `feature_vis_vm.py` — single clip, VM, R/Shuffle/Still rows
- `feature_vis_group_vm.py` — 3 random clips, VM, one image per condition
- `feature_vis_group.py` — 3 random clips, TF, one image per condition (older sibling of the two below)
- `feature_vis_taxonomy.py` — batch, both VM and TF, fixed candidate list
- `feature_visualiser.py` — single (feature, clip) pair, DFA-engine-driven
- `max_activating_clips.py` — searches for top-activating clips, then reuses `feature_vis_group_vm`'s renderer

**The actual problem this session surfaced directly**: the same colorbar-overlap bug (`ax=axes` auto-layout fighting a manual `subplots_adjust`, sometimes combined with a stray `plt.tight_layout()` call afterward that re-expands the axes over it) existed independently in `feature_vis_vm.py`, `feature_vis_taxonomy.py`, and `feature_vis_group.py` — three separate copies of nearly the same plotting code, each carrying its own copy of the bug, each needing its own fix. That's the concrete symptom of "shares too much code, should be centrally managed" rather than a hypothetical concern.

Also duplicated across most of these: `load_model_and_sae`, the per-frame `_overlay`/`_overlay_frame` blend, the R/C1(or C)/A frame-perturbation helpers, and the per-condition DFA-sign lookup (which itself had a real bug fixed mid-session — one script was reusing the R-condition sign for all three rows instead of reading each condition's own value).

**Recommended rework** (not attempted here): extract one shared module — model+SAE loading, frame perturbation, per-condition DFA sign lookup, the overlay blend, and `make_figure` — that every one of these six calls into, rather than each carrying its own near-identical copy. `dfa_engine.py` (one level up, deliberately not moved into this folder — see `../dfa_extraction/README.md`) is the right dependency to build that shared module on top of.

Every file's `ROOT` path was updated (`.parent` × 4, not 3) to account for this folder being one level deeper than `src/stage3_analysis/`. No other logic was changed by the move itself.
