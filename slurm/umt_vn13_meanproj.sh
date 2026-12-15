#!/bin/bash
#SBATCH --job-name=tot_umt_vn13_mp
#SBATCH --output=umt_vn13_meanproj_%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=06:00:00

# 14/12/26: raw-stream mean-projection rerun of the 13 verb / noun L9 targets (paper tab:vn) + cup L7 #2392,
# single feature + mass-matched control (from umt_{object,pair}_contrast_L{L}). One job per PART:
#   mlm_noun9 / mlm_verb9 / mlm_cup7: umt_object_ablation.py (refit MLM head, R + C [+ Rev for verbs] + blank video)
#   vtc_noun9 / vtc_cup7:             umt_object_vtc.py (174-way, R). Verb VTC already ran: umt_pair_vtc_L9_raw_meanproj.
# Outputs -> outputs/analysis/umt_{object,pair}_ablation_L{L}_raw_meanproj_vn13, umt_object_vtc_L{L}_raw_meanproj_vn13
# Submit all five:
#   for P in mlm_noun9 mlm_verb9 mlm_cup7 vtc_noun9 vtc_cup7; do sbatch -J vn13_$P --export=ALL,PART=$P slurm/umt_vn13_meanproj.sh; done
NOUNS=ball_713,paper_4228,cup_6011,book_5973,pen_2428
VERBS=45_43_43_4250,45_43_45_393,93_86_93_5083,93_86_86_719,8_9_8_491,8_9_9_768,46_5_5_1789,46_5_46_117
case "$PART" in
    mlm_noun9) E="TASK=object LAYER=9 EDITS=$NOUNS FROM_CONTRAST=1";  S=umt_object_ablation.py ;;
    mlm_verb9) E="TASK=pair LAYER=9 EDITS=$VERBS FROM_CONTRAST=1";    S=umt_object_ablation.py ;;
    mlm_cup7)  E="TASK=object LAYER=7 EDITS=cup_2392 FROM_CONTRAST=1"; S=umt_object_ablation.py ;;
    vtc_noun9) E="TASK=object LAYER=9 EDITS=$NOUNS";                  S=umt_object_vtc.py ;;
    vtc_cup7)  E="TASK=object LAYER=7 EDITS=cup_2392";                S=umt_object_vtc.py ;;
    *) echo "PART=$PART: use mlm_noun9 | mlm_verb9 | mlm_cup7 | vtc_noun9 | vtc_cup7"; exit 1 ;;
esac
E="$E SPLICE=0 RAW_OP=meanproj RUN_TAG=_vn13 MAX_CLIPS=0"
echo "PART=$PART  $E  $S"

source $HOME/.tokens   # exports HF_TOKEN, WANDB_API_KEY
export VIDEO_DIR="/scratch/b6o/tomheslin83.b6o/videos"
export LABELS_PATH="$HOME/labels/labels.json"
export VALIDATION_PATH="$HOME/labels/validation.json"
SIF="$SCRATCHDIR/pytorch_25.05-py3.sif"

apptainer exec --nv --bind $HOME:$HOME --bind $SCRATCHDIR:$SCRATCHDIR $SIF bash -c "
    pip install --quiet av einops pandas pyarrow scipy \"transformers==5.5.0\" huggingface-hub tqdm \"timm==0.4.12\" easydict &&
    cd \$HOME/temporal-or-textural && unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE &&
    env $E MODE=ablate python src/stage3_analysis/$S &&
    env $E MODE=summarise python src/stage3_analysis/$S
"
