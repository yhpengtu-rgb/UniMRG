#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
source /home/xiexu/anaconda3/bin/activate harmon
export PYTHONPATH=/nvmedata/xiexu/uni/runtime/harmon_flash_deps
export UNIDRAFT_MODEL_ROOT=/nvmedata/xiexu/data/uni
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
export LMUData=/nvmedata/xiexu/data/LMUData

# 全量推理并按旧口径评分；需要已配置 GPT-4o judge。
python -m UniDraft.cli test \
  --target-checkpoint /home/xiexu/code/UniMRG/Harmon/work_dirs/UniMRG/iter_4000.pth \
  --draft-checkpoint /home/xiexu/code/UniMRG/Harmon/work_dirs/v8/understanding_20261031/long_joint2ep/draft_iter_5120.pth \
  --datasets MMBench_DEV_EN RealWorldQA MMVP HallusionBench VSR-zeroshot \
  --fixed-tokens 1024 --block-size 8 --text-branches 4 --text-native-prefix 4 \
  --judge gpt-4o --judge-workers 4 --seed 42 \
  --output-dir UniDraft/work_dirs/understanding
