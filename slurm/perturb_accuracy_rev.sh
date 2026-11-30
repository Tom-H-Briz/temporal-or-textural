#!/bin/bash
#SBATCH --job-name=tot_perturb_rev
#SBATCH --output=perturb_rev_%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=03:00:00

# 30/11/26: full SSv2 val (24,777) per-class accuracy under frame reversal (Rev; VM also Rev1) + an R recheck.
# One model per job:  sbatch --export=ALL,MODEL=vm slurm/perturb_accuracy_rev.sh   (MODEL = umt | vm | tf)
# Container set-up copied from umt_ssv2_perturb_accuracy.sh (timm/easydict only needed by UMT, harmless for VM / TF).

source $HOME/.tokens
export VIDEO_DIR="/scratch/b6o/tomheslin83.b6o/videos"
export LABELS_PATH="$HOME/labels/labels.json"
export VALIDATION_PATH="$HOME/labels/validation.json"
SIF="$SCRATCHDIR/pytorch_25.05-py3.sif"

apptainer exec --nv --bind $HOME:$HOME --bind $SCRATCHDIR:$SCRATCHDIR $SIF bash -c "
    pip install --quiet av einops pandas pyarrow \"transformers==5.5.0\" huggingface-hub tqdm \"timm==0.4.12\" easydict &&
    cd \$HOME/temporal-or-textural && MODEL=$MODEL python notebooks/perturb_accuracy_rev.py
"
