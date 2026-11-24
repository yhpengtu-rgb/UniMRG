#!/usr/bin/env bash
set -e
source "$(dirname "$0")/env.sh"

inputs=/home/xiexu/code/UniMRG/Harmon/work_dirs/v8/method_repair_20261031/mixed_inputs/train_prompts.jsonl
image_root=/nvmedata/xiexu/data/LLaVA-Instruct-150K-UniMRG/tuning_data

python -m UniDraft.cli collect \
  --target-checkpoint "$UNIDRAFT_TARGET" --inputs "$inputs" --image-root "$image_root" \
  --split train --collect-branch both --limit 64 --anchors 8 \
  --output-dir "$UNIDRAFT_RUN_DIR/teacher"
