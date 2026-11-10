#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
source /home/xiexu/anaconda3/bin/activate harmon
export PYTHONPATH=/nvmedata/xiexu/uni/runtime/harmon_flash_deps
export UNIDRAFT_MODEL_ROOT=/nvmedata/xiexu/data/uni
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1

# 同卡交替测原生模型和 U；理解按自然 EOS 结束，生成包含 VAE。
python -m UniDraft.cli speed \
  --target-checkpoint /home/xiexu/code/UniMRG/Harmon/work_dirs/UniMRG/iter_4000.pth \
  --draft-checkpoint /home/xiexu/code/UniMRG/Harmon/work_dirs/v8/understanding_20261031/long_joint2ep/draft_iter_5120.pth \
  --branch both --image Harmon/assets/image.jpg \
  --question 'Describe this image in detail.' --prompt 'a red ceramic cup on a wooden table' \
  --text-length-mode natural --fixed-tokens 1024 --block-size 8 \
  --text-branches 4 --text-native-prefix 4 \
  --image-size 512 --rounds 64 --diffusion-steps 100 --cfg 3 \
  --warmup-rounds 16 --future-rounds 8 --warmups 1 --repetitions 5 \
  --seed 42 --output-dir UniDraft/work_dirs/speed
