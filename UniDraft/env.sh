#!/usr/bin/env bash
# 修改运行目录即可开始新一轮训练与评测。
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source /home/xiexu/anaconda3/bin/activate harmon
export PYTHONPATH=/nvmedata/xiexu/uni/runtime/harmon_flash_deps
export UNIDRAFT_MODEL_ROOT=/nvmedata/xiexu/data/uni
export CUDA_HOME=/usr/local/cuda-12.8 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0

UNIDRAFT_RUN_DIR=UniDraft/work_dirs/v8_from_scratch
UNIDRAFT_TARGET=/home/xiexu/code/UniMRG/Harmon/work_dirs/UniMRG/iter_4000.pth
# 留空时重新训练共享草稿。已有可用主干时可填写其检查点路径。
UNIDRAFT_BASE_DRAFT=""
# 优先使用本轮采集的缓存，缺少清单时沿用已有缓存。
UNIDRAFT_TEACHER="$UNIDRAFT_RUN_DIR/teacher/manifest.jsonl"
if [ ! -f "$UNIDRAFT_TEACHER" ]; then
  UNIDRAFT_TEACHER=/home/xiexu/code/UniMRG/Harmon/work_dirs/v8/method_repair_20261031/teacher_mixed64/manifest.jsonl
fi
UNIDRAFT_DRAFT="$UNIDRAFT_RUN_DIR/train/draft.pth"
