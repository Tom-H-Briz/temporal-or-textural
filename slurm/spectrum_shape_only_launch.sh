#!/bin/bash
# 14/12/26: shape-only spectrum heatmap. Segments ranked on mag_lost alone (umt_spectrum_arms.py RANK=shape XS=0.10),
# 10% AP arms, raw stream mean projection, gate base. UMT and TF on R; VM on Dup0+Dup1 (the heatmap's VM + Dup row).
# TF included: its s1 arm is unchanged under shape-only but s2-s5 are not. Needs {umt,vm,tf}_spectrum_ablation_shape/sets uploaded.
# -> outputs/analysis/{umt,tf}_spectrum_ablation_meanproj_shape_L{5,7,9}/, vm_spectrum_ablation_meanproj_dup_shape_L{5,7,9}/
# Run from the repo root on Isambard: bash slurm/spectrum_shape_only_launch.sh
for L in 5 7 9; do
    for spec in "umt umt R umt_spectrum_ablation_meanproj" "videomae vm Dup0+Dup1 vm_spectrum_ablation_meanproj_dup" "timesformer tf R tf_spectrum_ablation_meanproj"; do
        set -- $spec
        E="ALL,MODEL=$1,LAYER=$L,SPLICE=0,RAW_OP=meanproj,CONDS=$3,GATE=base,SETS_CSV=outputs/analysis/$2_spectrum_ablation_shape/sets_L$L.csv,OUT_DIR=outputs/analysis/$4_shape_L$L"
        J=$(sbatch --parsable --export=$E,MODE=ablate slurm/umt_layer_positional_ablation.sh)
        echo $2 L$L ablate $J summarise $(sbatch --parsable --dependency=afterok:$J --time=00:30:00 --export=$E,MODE=summarise slurm/umt_layer_positional_ablation.sh)
    done
done
