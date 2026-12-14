#!/bin/bash
# 14/12/26: frozen-mix sweep on the 696 real clips (R only), UMT + VM: PE = mean + a_t + b_p + interaction of frame k,
# k = every frame / tubelet (TF has no interaction). Like for like with the frozen-at-k sweep behind pe_spectrum.
# -> outputs/analysis/{umt,vm}_layer_pe_characterise/frozenmix{k}_L{5,7,9}.npz
# Run from the repo root on Isambard: bash slurm/pe_frozenmix_sweep_launch.sh
for k in $(seq 0 11); do echo umt k$k $(sbatch --parsable --export=ALL,SPLIT_REAL=frozenmix$k slurm/umt_layer_pe_characterise.sh); done
for k in $(seq 0 7); do echo vm k$k $(sbatch --parsable --export=ALL,SPLIT_REAL=frozenmix$k slurm/vm_layer_pe_characterise.sh); done
