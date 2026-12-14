#!/bin/bash
# 14/12/26: exact PE split on the 696 real clips (R only), UMT + VM: PE - time (notime) / PE - interaction (nomix),
# _n = each token rescaled to the full PE's norm. Builds a "pure time" spectrum to set beside the frozen-at-k one.
# -> outputs/analysis/{umt,vm}_layer_pe_characterise/<cond>_L{5,7,9}.npz
# Run from the repo root on Isambard: [CONDS="notime_n nomix_n"] bash slurm/pe_split_real_launch.sh
for c in ${CONDS:-notime notime_n nomix nomix_n}; do
    for m in umt vm; do echo $m $c $(sbatch --parsable --export=ALL,SPLIT_REAL=$c slurm/${m}_layer_pe_characterise.sh); done
done
