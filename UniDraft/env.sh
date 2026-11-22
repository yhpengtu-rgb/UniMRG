#!/usr/bin/env bash
# 修改运行目录即可开始新一轮训练与评测。
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source /home/xiexu/anaconda3/bin/activate harmon
export PYTHONPATH=/nvmedata/xiexu/uni/runtime/harmon_flash_deps
export UNIDRAFT_MODEL_ROOT=/nvmedata/xiexu/data/uni
export CUDA_HOME=/usr/local/cuda-12.8 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0

UNIDRAFT_RUN_DIR=UniDraft/work_dirs/v8_run
UNIDRAFT_TARGET=/home/xiexu/code/UniMRG/Harmon/work_dirs/UniMRG/iter_4000.pth
UNIDRAFT_BASE_DRAFT=/home/xiexu/code/UniMRG/Harmon/work_dirs/v8/understanding_20261031/long_joint2ep/draft_iter_5120.pth
UNIDRAFT_TEACHER=/home/xiexu/code/UniMRG/Harmon/work_dirs/v8/method_repair_20261031/teacher_mixed64/manifest.jsonl
UNIDRAFT_DRAFT="$UNIDRAFT_RUN_DIR/train/draft.pth"
