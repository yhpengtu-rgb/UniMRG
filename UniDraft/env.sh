# 训练和推理共用的环境与模型路径，均可在启动前覆盖。
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin="${UNIDRAFT_PYTHON:-$HOME/anaconda3/envs/harmon/bin/python}"
python_bin="$(command -v "$python_bin")" || { echo "找不到 Python，请设置 UNIDRAFT_PYTHON" >&2; exit 1; }
export PATH="$(dirname "$python_bin"):$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}" NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:${UNIDRAFT_DEPS:-/nvmedata/xiexu/uni/runtime/harmon_flash_deps}${PYTHONPATH:+:$PYTHONPATH}"
export UNIDRAFT_MODEL_ROOT="${UNIDRAFT_MODEL_ROOT:-/nvmedata/xiexu/data/uni}"
export LMUData="${LMUData:-/nvmedata/xiexu/data/LMUData}"
target="${UNIDRAFT_TARGET:-/nvmedata/xiexu/uni/work_dirs/UniMRG/iter_4000.pth}"
image_root="${UNIDRAFT_IMAGE_ROOT:-/nvmedata/xiexu/data/LLaVA-Instruct-150K-UniMRG/tuning_data}"
