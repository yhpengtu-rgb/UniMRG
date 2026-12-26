#!/usr/bin/env bash
# 默认跑完整流程。分步执行时使用同一个 UNIDRAFT_WEIGHTS。
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}"
IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
out="${UNIDRAFT_WEIGHTS:-UniDraft/work_dirs/retrain_v2}"
steps="${UNIDRAFT_CORE_STEPS:-47370}"
images="$out/teachers/image/manifest.jsonl"
texts="$out/teachers/text/manifest.jsonl"
core_path="$out/reference_large_core/draft_iter_$steps.pth"

# 1. 按论文顺序解压训练清单并检查图片。UNIDRAFT_LIMIT 只用于小样本测试。
prepare() {
  "$python_bin" -m UniDraft.data --image-root "$image_root" --output-dir "$out/inputs" --limit "${UNIDRAFT_LIMIT:-0}"
}

# 2. 冻结目标模型，每张图存 8 个状态，每条文本存一条完整轨迹。
collect() {
  for branch in image text; do
    "$python_bin" -m UniDraft.cli collect --target-checkpoint "$target" --image-root "$image_root" \
      --collect-branch "$branch" --inputs "$out/inputs/$branch.jsonl" --output-dir "$out/teachers/$branch"
  done
}

# 3. 第一阶段从头训练共享主干。每 4 个文本微步配 1 个图像微步，每 2 微步更新一次。
train_core() {
  "$python_bin" -m torch.distributed.run --nproc_per_node "${UNIDRAFT_TRAIN_NPROC:-${#gpus[@]}}" \
    --master_port "${UNIDRAFT_TRAIN_PORT:-29500}" -m UniDraft.cli train --target-checkpoint "$target" \
    --manifest "$images" --text-manifest "$texts" --iterations "$steps" --output-dir "$out/reference_large_core"
}

# 4. 第二阶段冻结主干，拟合均值，再依次训练全局方差和条件方差，导出完整草稿。
fit_head() {
  "$python_bin" -m UniDraft.train_heads --target-checkpoint "$target" --manifest "$images" \
    --draft-checkpoint "$core_path" --iterations "${UNIDRAFT_HEAD_STEPS:-1200}" --output-dir "$out/reference_large_head"
}

# 5. 重新加载导出的草稿，检查共享参数、掩码和精度。
check() {
  "$python_bin" -m UniDraft.cli check --target-checkpoint "$target" \
    --draft-checkpoint "$out/reference_large_head/draft.pth" --output-dir "$out/structure"
}

usage="bash UniDraft/train.sh [all|prepare|collect|core|head|check]"
case "${1:-all}" in
  all) prepare; collect; train_core; fit_head; check ;;
  prepare) prepare ;;
  collect) collect ;;
  # 仅分步执行时允许复用缓存或主干，全流程始终用本次生成的文件。
  core) images="${UNIDRAFT_TEACHER:-$images}" texts="${UNIDRAFT_TEXT_POOL:-$texts}" train_core ;;
  head) images="${UNIDRAFT_TEACHER:-$images}" core_path="${UNIDRAFT_BASE_DRAFT:-$core_path}" fit_head ;;
  check) check ;;
  -h|--help) echo "$usage" ;;
  *) echo "$usage"; exit 2 ;;
esac
