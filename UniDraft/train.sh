#!/usr/bin/env bash
set -e
source "$(dirname "$0")/env.sh"

# 固定已训练的共享主干，只训练图像 Gaussian 头。
python -m UniDraft.train_heads \
  --target-checkpoint "$UNIDRAFT_TARGET" --draft-checkpoint "$UNIDRAFT_BASE_DRAFT" \
  --manifest "$UNIDRAFT_TEACHER" --iterations 1200 --seed 42 \
  --output-dir "$UNIDRAFT_RUN_DIR/train"
