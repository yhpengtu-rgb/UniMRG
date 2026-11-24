#!/usr/bin/env bash
set -e
source "$(dirname "$0")/env.sh"

base_draft="$UNIDRAFT_BASE_DRAFT"
if [ -z "$base_draft" ]; then
  core_steps=5120
  python -m UniDraft.cli train \
    --target-checkpoint "$UNIDRAFT_TARGET" --manifest "$UNIDRAFT_TEACHER" \
    --iterations "$core_steps" --save-interval "$core_steps" \
    --output-dir "$UNIDRAFT_RUN_DIR/core"
  base_draft="$UNIDRAFT_RUN_DIR/core/draft_iter_$core_steps.pth"
fi

# 冻结共享草稿主干，拟合图像 Gaussian 头。
python -m UniDraft.train_heads \
  --target-checkpoint "$UNIDRAFT_TARGET" --draft-checkpoint "$base_draft" \
  --manifest "$UNIDRAFT_TEACHER" --iterations 1200 \
  --output-dir "$UNIDRAFT_RUN_DIR/train"
