#!/usr/bin/env bash
set -e
source "$(dirname "$0")/env.sh"

# 全量生成并评分；GenEval 每题 12 张，DPGBench 每题 4 张。
for benchmark in geneval dpgbench; do
  if [ "$benchmark" = geneval ]; then samples=12; else samples=4; fi
  output="$UNIDRAFT_RUN_DIR/$benchmark"
  python -m UniDraft.cli test \
    --target-checkpoint "$UNIDRAFT_TARGET" --draft-checkpoint "$UNIDRAFT_DRAFT" \
    --image-mode gaussian \
    --benchmark "$benchmark" --samples-per-prompt "$samples" \
    --output-dir "$output"
  python -m UniDraft.score --benchmark "$benchmark" --experiment "$(basename "$UNIDRAFT_RUN_DIR")-$benchmark" \
    --image-dir "$output/images"
done
