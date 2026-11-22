#!/usr/bin/env bash
set -e
source "$(dirname "$0")/env.sh"
export LMUData=/nvmedata/xiexu/data/LMUData

# 全量推理并按旧口径评分；需要已配置 GPT-4o judge。
python -m UniDraft.cli test \
  --target-checkpoint "$UNIDRAFT_TARGET" --draft-checkpoint "$UNIDRAFT_DRAFT" \
  --datasets MMBench_DEV_EN RealWorldQA MMVP HallusionBench VSR-zeroshot \
  --judge gpt-4o --judge-workers 4 \
  --output-dir "$UNIDRAFT_RUN_DIR/understanding"
