#!/bin/bash
# 09/12/26: timing-arm decomposition v3 (timing_arms.py: content split into mix = s2-s4 / con = s5, + VM tubelet branch
# ts1 / tmix / tcon) for #4250 (UMT, R + Rev) and #4775 (VM, R + Swap). Raw-stream mean projection at L5, all move up /
# down val clips (670), as the 04/12 _v2 runs. Arms = every f<target>_* key in the sets json (14 UMT, 76 VM).
# Outputs -> outputs/analysis/{umt_timing_arms_4250,vm_timing_arms_4775}_L5_meanproj_v3/ ; readout: timing_arms_analyse.py
# Usage (Isambard, repo root, after git pull): bash slurm/submit_timing_arms_v3.sh   (resume: rerun the same command)
cd $HOME/temporal-or-textural
arms() { python3 -c "import json; print(','.join(k for k in json.load(open('src/stage3_analysis/$1_clock_downstream_sets.json'))['5'] if k.startswith('f$2_')))"; }
export LAYER=5 SPLICE=0 RAW_OP=meanproj CLASSES=45,43    # CLASSES has a comma: set outside --export
ARMS=$(arms umt 4250) OUT_DIR=outputs/analysis/umt_timing_arms_4250_L5_meanproj_v3 \
    sbatch --export=ALL,MODEL=umt slurm/umt_clock_downstream_ablation.sh
ARMS=$(arms vm 4775) CONDS=R,Swap RES_CONDS= OUT_DIR=outputs/analysis/vm_timing_arms_4775_L5_meanproj_v3 \
    sbatch --time=12:00:00 --export=ALL,MODEL=videomae slurm/umt_clock_downstream_ablation.sh
