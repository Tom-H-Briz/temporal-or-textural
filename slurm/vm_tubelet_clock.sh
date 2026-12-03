#!/bin/bash
#SBATCH --job-name=tot_vm_tubelet_clock
#SBATCH --output=vm_tubelet_clock_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=03:00:00

# VideoMAE tubelet clock (03/12/26): UMT's 696 clips x {R, A0 (change term off), swap (change term negated)} -> SAE profiles
# L5/7/9 + top-1, change-term stats, identity checks -> outputs/analysis/vm_tubelet_clock/. Synth + analyse run locally.
#   sbatch slurm/vm_tubelet_clock.sh            smoke: sbatch --time=00:20:00 --export=ALL,MAX_CLIPS=4 ...
source $HOME/.tokens   # exports HF_TOKEN
export VIDEO_DIR="/scratch/b6o/tomheslin83.b6o/videos"
export MODE=real MAX_CLIPS=${MAX_CLIPS:-0} NUM_WORKERS=${NUM_WORKERS:-4}
SIF="$SCRATCHDIR/pytorch_25.05-py3.sif"
apptainer exec --nv --bind $HOME:$HOME --bind $SCRATCHDIR:$SCRATCHDIR $SIF bash -c "
    pip install --quiet av einops pandas pyarrow scipy \"transformers==5.5.0\" huggingface-hub tqdm \"timm==0.4.12\" easydict &&
    cd \$HOME/temporal-or-textural &&
    unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE &&
    python -u src/stage3_analysis/vm_tubelet_clock.py
"
