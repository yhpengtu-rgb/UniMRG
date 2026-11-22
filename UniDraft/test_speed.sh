#!/usr/bin/env bash
set -e
source "$(dirname "$0")/env.sh"

# 同卡交替比较原生目标与优化版，关闭 CUDA Graph；1024 只是输出上限。
python -m UniDraft.cli speed \
  --target-checkpoint "$UNIDRAFT_TARGET" --draft-checkpoint "$UNIDRAFT_DRAFT" \
  --image-mode gaussian \
  --baseline native --branch both --inputs UniDraft/speed_inputs.jsonl \
  --warmups 3 --repetitions 5 --output-dir "$UNIDRAFT_RUN_DIR/speed"
