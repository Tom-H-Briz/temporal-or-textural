#!/bin/bash
# 14/12/26: shape-only spectrum heatmap. Segments ranked on mag_lost alone (umt_spectrum_arms.py RANK=shape XS=0.10),
# 10% AP arms, raw stream mean projection, gate base. UMT and TF on R; VM on Dup0+Dup1 (the heatmap's VM + Dup row).
# TF included: its s1 arm is unchanged under shape-only but s2-s5 are not. Needs {umt,vm,tf}_spectrum_ablation_shape/sets uploaded.
# -> outputs/analysis/{umt,tf}_spectrum_ablation_meanproj_shape_L{5,7,9}/, vm_spectrum_ablation_meanproj_dup_shape_L{5,7,9}/
# Run from the repo root on Isambard: bash slurm/spectrum_shape_only_launch.sh
# 14/12 rerun of the current (average-rank) arms with today's code, into *_rerun_L* (27/11 runs may predate meanproj):
#   SETS= V=_rerun bash slurm/spectrum_shape_only_launch.sh      (SETS = sets-dir suffix, V = output-dir suffix)
# 14/12 plain-VM on R only (the 27/11 plain-VM run was also subtraction):
#   VM_R=1 SETS= V=_rerun bash slurm/spectrum_shape_only_launch.sh   -> vm_spectrum_ablation_meanproj_rerun_L{5,7,9}
SETS=${SETS-_shape}; V=${V:-_shape}
SPECS=("umt umt R umt_spectrum_ablation_meanproj" "videomae vm Dup0+Dup1 vm_spectrum_ablation_meanproj_dup" "timesformer tf R tf_spectrum_ablation_meanproj")
[ "${VM_R:-0}" = 1 ] && SPECS=("videomae vm R vm_spectrum_ablation_meanproj")
# 14/12 order-lost ranking, UMT + VM Dup only:  MODELS="umt vm" SETS=_count_orderlost V=_count_orderlost bash slurm/spectrum_shape_only_launch.sh
for L in 5 7 9; do
    for spec in "${SPECS[@]}"; do
        set -- $spec
        case " ${MODELS:-umt vm tf} " in *" $2 "*) ;; *) continue ;; esac   # 14/12: MODELS="umt vm" skips TF
        E="ALL,MODEL=$1,LAYER=$L,SPLICE=0,RAW_OP=meanproj,CONDS=$3,GATE=base,SETS_CSV=outputs/analysis/$2_spectrum_ablation$SETS/sets_L$L.csv,OUT_DIR=outputs/analysis/$4${V}_L$L"
        J=$(sbatch --parsable --export=$E,MODE=ablate slurm/umt_layer_positional_ablation.sh)
        echo $2 L$L sets $2_spectrum_ablation$SETS out $4${V}_L$L ablate $J summarise $(sbatch --parsable --dependency=afterok:$J --time=00:30:00 --export=$E,MODE=summarise slurm/umt_layer_positional_ablation.sh)
    done
done
