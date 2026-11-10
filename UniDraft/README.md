# UniDraft · V8 U

一个 3 层、1536 宽的共享草稿，复用本仓库 `Harmon/src` 的目标模型、MAR、VAE、DiffLoss 和原评分器。文本默认 block8、4 路候选、前 4 token 原生保护；图像默认 512、MAR64、DDPM100、CFG3、前 16 轮原生、之后每 8 轮成块。推理关闭 CUDA Graph。

## 固定参数脚本

四个脚本自动激活本机 `harmon` 环境，路径和参数直接在脚本里修改，不需要命令行传参：

```bash
bash UniDraft/train.sh                # GPU 0、1，从 large_joint6ep 继续训练 U
bash UniDraft/test_generation.sh      # GPU 0，GenEval + DPGBench 全量生成和评分
bash UniDraft/test_understanding.sh   # GPU 0，五个理解数据集全量推理和 GPT-4o 评分
bash UniDraft/test_speed.sh           # GPU 0，理解和生成的原生/U 速度比较
```

训练脚本复用旧 U 最后阶段的初始权重和教师缓存，执行 5120 个微步、2560 次优化更新；删除训练脚本中的 `--draft-checkpoint` 才是从头训练。测试默认加载旧仓库的最终 U 权重。测试新训练的模型时，将测试脚本中的 `--draft-checkpoint` 改为 `UniDraft/work_dirs/train_u/draft_iter_5120.pth`。理解评分需要已配置 GPT-4o judge；只导出预测时删除 `--judge gpt-4o --judge-workers 4`。输出目录需要尚不存在，重复实验请直接修改脚本中的 `--output-dir`；生成脚本同时修改生成和评分两处路径。

## 环境

使用 Harmon 环境（Python 3.10、PyTorch 2.3.0、Transformers 4.45.2），依赖见 `requirements.txt`。从仓库根目录执行：

```bash
export UNIDRAFT_PYTHON=/path/to/harmon/bin/python
export UNIDRAFT_MODEL_ROOT=/path/to/pretrained_assets
export CUDA_VISIBLE_DEVICES=0
export TARGET=/path/to/UniMRG/iter_4000.pth
export DRAFT=/path/to/long_joint2ep/draft_iter_5120.pth
```

模型目录包含 `harmon_1.5b.pth`、`kl16.ckpt`、`Qwen2.5-1.5B-Instruct/`。目标权重支持普通文件和 ZeRO-2 目录；草稿兼容原 V8 U v2 检查点。加载时校验目标完整状态、tokenizer、模板和采样协议。

## 入口

统一通过 `bash UniDraft/run.sh <命令> --help` 查看参数：

```bash
# 理解与图像推理；可用 --branch text 或 image
bash UniDraft/run.sh test --target-checkpoint "$TARGET" --draft-checkpoint "$DRAFT" \
  --image Harmon/assets/image.jpg --output-dir UniDraft/work_dirs/test

# 同卡交替比较原生目标与 U，输出 results.json
bash UniDraft/run.sh speed --target-checkpoint "$TARGET" --draft-checkpoint "$DRAFT" \
  --image Harmon/assets/image.jpg --repetitions 5 --output-dir UniDraft/work_dirs/speed

# 采集教师状态；JSONL 每行包含 split、image、question、prompt
bash UniDraft/run.sh collect --target-checkpoint "$TARGET" --inputs /path/to/train.jsonl \
  --image-root /path/to/images --split train --output-dir UniDraft/work_dirs/teacher

# 默认 5120 microiterations、累积 2 次、文本:图像 4:1
bash UniDraft/run.sh train --target-checkpoint "$TARGET" \
  --manifest UniDraft/work_dirs/teacher/manifest.jsonl --output-dir UniDraft/work_dirs/train
```

追加训练可指定 `--draft-checkpoint "$DRAFT" --allow-protocol-override`；它是参数 warm start。保存的检查点只包含草稿及必要元数据。双卡训练使用：

```bash
CUDA_VISIBLE_DEVICES=0,1 "$UNIDRAFT_PYTHON" -m torch.distributed.run --standalone \
  --nproc_per_node=2 -m UniDraft.cli train --target-checkpoint "$TARGET" \
  --manifest UniDraft/work_dirs/teacher/manifest.jsonl --output-dir UniDraft/work_dirs/train_ddp
```

## 精度评测

理解使用 `test --datasets MMBench_DEV_EN RealWorldQA MMVP HallusionBench VSR-zeroshot`，通过 `LMUData` 指定数据目录；`--judge gpt-4o` 对齐旧评分方式。MMBench 取 Single-Test，Hallusion 主指标只计图像题；judge 不可用时直接报错。

图像使用 `test --benchmark geneval` 或 `dpgbench`，支持 `--prompts`、`--limit`、`--samples-per-prompt` 与分片参数。`--disable-acceleration` 使用旧精度评测的位置索引噪声原生基线；测速分母仍为原版 `target.sample`。评分复用已有实现：

```bash
bash UniDraft/run.sh score --benchmark geneval --experiment u-geneval \
  --image-dir UniDraft/work_dirs/geneval/images
```

输出目录须使用新目录。训练、推理与评测产物保存在 Git 忽略的 `work_dirs/`。

`upstream.py` 仅保留 U 使用的 DFlash/CSpD 定义，许可证位于 `licenses/`。`upstream.lock.json` 记录原始来源与旧检查点身份，所列哈希属于原始上游文件，不是精简后的代码子集。
