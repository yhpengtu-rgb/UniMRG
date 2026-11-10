#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
source /home/xiexu/anaconda3/bin/activate harmon
export PYTHONPATH=/nvmedata/xiexu/uni/runtime/harmon_flash_deps
export UNIDRAFT_MODEL_ROOT=/nvmedata/xiexu/data/uni
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1

# 全量生成并评分；GenEval 每题 12 张，DPGBench 每题 4 张。
for benchmark in geneval dpgbench; do
  if [ "$benchmark" = geneval ]; then samples=12; else samples=4; fi
  python -m UniDraft.cli test \
    --target-checkpoint /home/xiexu/code/UniMRG/Harmon/work_dirs/UniMRG/iter_4000.pth \
    --draft-checkpoint /home/xiexu/code/UniMRG/Harmon/work_dirs/v8/understanding_20261031/long_joint2ep/draft_iter_5120.pth \
    --benchmark "$benchmark" --samples-per-prompt "$samples" \
    --image-size 512 --rounds 64 --diffusion-steps 100 --cfg 3 \
    --warmup-rounds 16 --future-rounds 8 --seed 42 \
    --output-dir "UniDraft/work_dirs/$benchmark"
  python -m UniDraft.score --benchmark "$benchmark" --experiment "u-$benchmark" \
    --image-dir "UniDraft/work_dirs/$benchmark/images"
done
