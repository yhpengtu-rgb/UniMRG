#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
weights="${UNIDRAFT_WEIGHTS:-UniDraft/work_dirs/v2/weights}"
draft="${UNIDRAFT_DRAFT:-$weights/reference_large_head/draft.pth}"

# 1. 固定正式权重。文本使用 D64 验证器，图像使用 D100 采样器。
# 2. test 记录逐次输出，speed 比较同一输入的原生目标与草稿。二者都要求新目录。
usage="bash UniDraft/run.sh {test|speed|check|score} [options]"
case "${1:-help}" in
  test|speed)
    exec "$python_bin" -m UniDraft.v2 "$1" --target-checkpoint "$target" --draft-checkpoint "$draft" "${@:2}" ;;
  check)
    exec "$python_bin" -m UniDraft.cli check --target-checkpoint "$target" --draft-checkpoint "$draft" \
      --output-dir "${UNIDRAFT_RUN_DIR:-UniDraft/work_dirs/v2/eval}/structure" "${@:2}" ;;
  # 3. 评分与生成分开执行，已生成的图片无需重新采样。
  score) exec "$python_bin" -m UniDraft.score "${@:2}" ;;
  help|-h|--help) echo "$usage" ;;
  *) echo "$usage"; exit 2 ;;
esac
