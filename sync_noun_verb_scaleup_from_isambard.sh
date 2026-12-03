#!/bin/bash
set -euo pipefail

# Pulls the 09/11 noun / verb scale-up outputs (UMT + VideoMAE, object + pair, L5/7/9) down from
# Isambard into outputs/analysis/, wherever this is run from. Skips *.npz (activation summaries).
# Additive and safe to rerun; VTC per_clip.parquet is rewritten every 200 clips, so rerun once jobs finish.

REMOTE="b6o.aip2.isambard"
REMOTE_DIR="~/temporal-or-textural/outputs/analysis/"
LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/outputs/analysis/"

rsync -avz --exclude='*.npz' \
  --include='umt_object_*/' --include='umt_object_*/**' --include='umt_pair_*/' --include='umt_pair_*/**' \
  --include='videomae_object_*/' --include='videomae_object_*/**' --include='videomae_pair_*/' --include='videomae_pair_*/**' \
  --exclude='*' "$REMOTE:$REMOTE_DIR" "$LOCAL_DIR"
