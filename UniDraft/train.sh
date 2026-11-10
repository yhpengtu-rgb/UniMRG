#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
source /home/xiexu/anaconda3/bin/activate harmon
export PYTHONPATH=/nvmedata/xiexu/uni/runtime/harmon_flash_deps
export UNIDRAFT_MODEL_ROOT=/nvmedata/xiexu/data/uni
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 NCCL_NVLS_ENABLE=0

# 对齐旧 U 最后阶段：从 large_joint6ep 继续训练，复用教师缓存。
python -m torch.distributed.run --standalone --nproc_per_node=2 -m UniDraft.cli train \
  --target-checkpoint /home/xiexu/code/UniMRG/Harmon/work_dirs/UniMRG/iter_4000.pth \
  --draft-checkpoint /home/xiexu/code/UniMRG/Harmon/work_dirs/v8/method_repair_20261031/large_joint6ep/draft_iter_47370.pth \
  --manifest /home/xiexu/code/UniMRG/Harmon/work_dirs/v8/method_repair_20261031/teacher_mixed64/manifest.jsonl \
  --text-manifest /home/xiexu/code/UniMRG/Harmon/work_dirs/v8/understanding_20261031/text_pool4096/manifest.jsonl \
  --iterations 5120 --accumulation 2 --learning-rate 0.0001 \
  --text-anchors-per-step 64 --text-per-image 4 --save-interval 5120 \
  --seed 42 --output-dir UniDraft/work_dirs/train_u
