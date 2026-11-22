# UniDraft · V8 U

面向非专业读者的完整流程、术语、验证结果与论文写作建议，见 [方案说明与论文写作](方案说明与论文写作.md)。

一个三层、1536 宽的共享草稿主干：理解使用固定预算候选树验证，不增加文本条件打分头，生成使用真实 DDPM 核验证的 Gaussian 仿射提议。目标模型、embedding、LM head、MAR、VAE、DiffLoss 与评分器复用本仓库 Harmon。新增参数占目标模型 4.58%。默认关闭 CUDA Graph；完整推导、正确性范围与已有工作见 [THEORY.md](THEORY.md)。

## 固定参数脚本

从仓库根目录依次运行。五个脚本共用 `env.sh`，在那里选择 GPU、目标权重和本轮运行目录。默认使用 GPU0，产物写入 `UniDraft/work_dirs/v8_run/`。测速时这张卡需要独占。

```bash
bash UniDraft/train.sh                # 冻结旧 U 的共享主干，拟合图像 Gaussian 头
bash UniDraft/test_structure.sh       # 先检查共享主干、因果遮罩、数据类型和参数量
bash UniDraft/test_understanding.sh   # 五项理解全量推理，使用 GPT-4o 评分
bash UniDraft/test_generation.sh      # GenEval、DPGBench 全量生成与评分
bash UniDraft/test_speed.sh           # 同卡交替测原生与本轮训练权重
```

`train.sh` 读取已有的旧 U 联合权重和教师缓存，导出 `train/draft.pth`。四个后续脚本通过 `UNIDRAFT_DRAFT` 加载这个文件。结果分别在 `structure/check.json`、`understanding/evaluation.json`、`geneval/scores/summary.json`、`dpgbench/scores/summary.json` 和 `speed/results.json`。结构检查、评测和测速均记录草稿权重的 SHA-256。需要重跑时，改 `env.sh` 的 `UNIDRAFT_RUN_DIR` 为新目录。若复评历史权重，设置 `UNIDRAFT_DRAFT=UniDraft/work_dirs/verified_v8/draft.pth`，从结构检查开始。

生成使用 512 分辨率、64 轮外层 MAR、100 步内层 DDPM、CFG 3。前 16 轮逐轮更新外层条件，之后按 8 轮一组更新，内层一次最多提议 8 步。理解从原始输入给出第一个 token 后，使用最多 32 节点的候选树。共享草稿每轮预测最多 8 个位置，默认最多输出 1024 token。理解评分从运行环境或 `Benchmark/VLMEvalKit/.env` 读取 GPT-4o 评分配置。只需预测时，从 `test_understanding.sh` 删除 `--judge` 和 `--judge-workers` 参数。生成评分依赖本机已有的 GenEval 和 DPGBench 评分模型。

## 测速与已完成结果

`speed_inputs.jsonl` 包含 10 个不同图文输入及 10 个生成提示。每输入重复 5 次，理解每输入各预热 3 次，生成首输入各预热 3 次。同卡交替、GPU 同步并独占计时 GPU；包含视觉编码、prefill、生成和 VAE，排除模型加载、图片 IO/预处理、预热和保存。

TPS=实际输出 token 总数/总计时时长，计入 EOS，排除输入和被拒绝草稿；1024 只是上限。结果包含逐次时间、实际 token ID、停止原因、P50/P95 和每输入统计。文本完整序列不一致时严格加速字段为空，`raw_*` 保留速度数据，`matched_text_summary` 单列相同输出；质量另看任务评测。图像另报秒/图、图/秒，固定网格的 latent TPS 不是文本 TPS。

正式理解对照使用相同的图像、问题、提示模板和原始预填充张量，也使用相同的输出上限、结束规则与计时范围。采用同卡配对、BF16、批大小为 1、无 CUDA Graph。 2026-11-22 复测 171 输入各 3 次。相对原生，最短组延迟 1.04×，95% 区间 [0.92, 1.14]。9–24 token 延迟 1.38×，自然长描述吞吐 1.98×。 [复测记录](work_dirs/text_speed_20261122/summary.json)

2026-11-13 带文本条件头版本已完成相对原生目标的同轮公平复测；理解结果保留为删头前的历史记录：GPU4–7，每组在同卡内交替，batch1、BF16、SDPA、无 CUDA Graph，计入视觉编码、prefill、条件准备、解码/DDPM 和 VAE。TPS 使用实际输出长度；另有固定长度及相同模型接口的 eager AR 对照。

| 场景 | 相对原生目标的速度倍数 | 95% 提示/输入配对区间 |
|---|---:|---:|
| 五项任务均衡抽样 50 条×5，自然结束，TPS | 1.277× | [1.209, 1.356] |
| 长描述 40 条×5，自然结束，TPS | 1.693× | [1.628, 1.774] |
| 相同 40 条、固定输出 128 token，TPS | 1.297× | [1.218, 1.380] |
| 图像 24 提示×3 种子，当前外层 block8 | 4.932× | [4.903, 4.961] |
| 图像保留原生每轮条件，仅加速内层 DDPM | 1.922× | [1.911, 1.933] |

相对同外层 block-native，当前图像方法为 1.607×，区间 [1.597,1.617]。4.932× 包含外层分块收益，不能全部归为内层方法。相同接口 eager AR 与原版 650 对理解输出全部一致；相对这个更紧凑的 AR，三组理解 TPS 分别为 1.248×、1.643×、1.245×。优化版仍有部分输出差异；固定长度测试忽略 EOS，仅作工作量控制。保留原生每轮条件的图像对照未另做全量质量评测。

完整参数和来源哈希见 [plan.json](work_dirs/method_research_20261112/fair_native_20261113/plan.json)，原始记录与置信区间见 [summary.json](work_dirs/method_research_20261112/fair_native_20261113/summary.json)，历史调试脚本已删除，协议和原始记录保留；当前测速入口为 `test_speed.sh`，重跑需使用新实验目录。

此前带文本条件头版本相对旧 U 的无图实验如下，来自已冻结研究版本：

| 指标 | 旧 U | 当时的优化版 |
|---|---:|---:|
| 理解 40 输入×5，TPS | 115.02 | 129.82（+12.9%） |
| 生成 24 提示×3，秒/图 | 7.245 | 3.708（1.95×） |
| 理解五项全量平均分，7745 题 | 56.574 | 56.619 |
| GenEval 全量，6636 图 | 86.039 | 85.613 |
| DPGBench 全量，4260 图 | 84.465 | 84.427 |

生成分数接近旧 U、略有下降，尚不能宣称严格精度非劣效。内层核保持给定 block-native 条件的 DDPM 分布，不等于完整原生 MAR 的逐轮条件分布。树打包也改变部分 BF16 文本输出。置信区间、消融限制与计时边界见 THEORY.md，原始结果在 `work_dirs/method_research_20261112/`。

## 训练、对照与环境

需要联合训练共享主干时，先使用相容的 v2 教师缓存训练，再把新导出的 `draft_iter_5120.pth` 填到 `env.sh` 的 `UNIDRAFT_BASE_DRAFT`，接着运行上面的五步流程。联合训练默认每个图像微步配四个文本微步，动态抽取 64 个文本起点，每两个微步累积更新一次。

```bash
source UniDraft/env.sh
python -m UniDraft.cli train --target-checkpoint "$UNIDRAFT_TARGET" \
  --manifest "$UNIDRAFT_TEACHER" --output-dir "$UNIDRAFT_RUN_DIR/core"
```
