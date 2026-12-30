# M0.5 与 SFT 待办

更换 GPU 实例时，先按 [克隆实例与 SSH 切换](./AUTODL_SSH.md) 更新 Mac 别名并核对共享盘与环境。

**下一步是同步代码、检查 PEFT，再用 34 条轨迹做 3 步试训。** 项目、权重和 Conda 环境已经存在。按 [AutoDL 环境与进度](./AUTODL_ENV.md) 使用单张 RTX 6000D 和 `gatedfix`。正式数据已在本地构建，直接使用和可选重建命令见[第 5.1 节](#51-构造或直接使用-m05-数据)。

本地命令在仓库根目录执行。AutoDL 代码块使用已初始化 Conda 的 Bash。每次完成实验后，将提交号、实际输出目录、依赖变动和结果写回 [环境记录](./AUTODL_ENV.md#4-完成情况与证据)。

## 已完成

- [x] 记录 AutoDL 的模型与项目路径、GPU、Conda 环境和依赖版本。
- [x] 接入 M0.5 的 JSON 工具协议、旧格式兼容、重复调用反馈和轮次提醒，保留 M0 对照模式。
- [x] 完成 20 项本地测试和 140 条历史轨迹的[离线回放](../outputs/m05_replay/summary.json)。
- [x] 生成 34 条 CWE-502 试训轨迹，共 170 个动作，完成本地数据格式检查。

## 1. 通过 GitHub 同步

- [x] 整合远端 Route 1（XML）和本地 M0.5（JSON）。本页命令使用 M0.5。Route 1 的采集和训练入口见[单独说明](../ROUTE1_CHANGES_AND_NEXT_STEPS.md)，两套示范数据格式不同。
- [ ] 推送本地 `main` 后，在 AutoDL 拉取更新。若新生成的文件还未纳入 Git，请先在 Mac 仓库根目录逐项检查并提交本次数据和脚本。已有提交无需重复提交。

```bash
git status -sb
git add -- data/sft_train.jsonl data/sft_train.report.json scripts/build_sft_train.py \
  scripts/build_sft_pilot.py tests/test_sft.py docs/TODO.md docs/AUTODL_ENV.md AUTODL_M05_SFT.md
git diff --cached --stat
git commit -m "Build verified M0.5 JSON training demonstrations from SecCodePLT+"
git push origin main
git rev-parse --short HEAD
```

- [ ] 确认两端提交号一致，并在 AutoDL 检查单元测试和试训数据。

### AutoDL 同步代码

项目目录已存在。先确认当前分支为 `main`，处理好本地改动后再拉取，避免覆盖 AutoDL 上未提交的工作。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
git status -sb
git pull --ff-only origin main
git rev-parse --short HEAD
python -m unittest discover -s tests -q
python scripts/train_sft.py --check-data --data data/sft_pilot_502.jsonl
```

预期看到 20 项测试通过、34 条轨迹和 170 个动作。

## 2. 核对模型和 M0.5 对照

- [ ] 核对本地权重、实际显存和存储空间。基座已在 AutoDL，无需重新下载。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
MODEL=/root/autodl-fs/models/Qwen3.5-4B
ls -lh "$MODEL"/config.json "$MODEL"/*.safetensors
nvidia-smi
df -h /root/autodl-fs
```

- [ ] 按 [AutoDL 操作手册第 2 节](../AUTODL_M05_SFT.md#2-在训练前跑一次-m05) 跑 8 轮 M0.5 片段评测，与 M0 比较。另跑 5 轮基线，供 M1 同条件复测。只验证训练流程时可先试训。
- [ ] 若 vLLM 正在运行，在启动服务的终端按 Ctrl+C 停止服务，再用 `nvidia-smi` 确认显存已释放。

## 3. 检查 gatedfix 环境并补齐依赖

- [ ] 直接复用 `gatedfix`。提供的 `pip list` 中未见 PEFT。先查看安装计划，确认无需替换现有 torch、vLLM 和 transformers。当前训练脚本需要 CUDA 和 BF16。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
python -V
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
python -m pip install --dry-run -r requirements-sft.txt
```

- [ ] 安装缺少的依赖，不加 `-U`。若有依赖冲突，先核对版本。检查通过后把实际 PEFT 版本写回环境记录。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
python -m pip install -r requirements-sft.txt
python -m pip check
python -c 'import peft, torch, transformers; from transformers import Qwen3_5ForConditionalGeneration; print(peft.__version__, torch.__version__, transformers.__version__)'
```

## 4. 现在执行 3 步 LoRA 试训

- [ ] 在 AutoDL 复制整个代码块。每次创建独立输出目录，日志放在仓库外的数据盘。数据和分词检查通过后才启动训练。

```bash
(
  set -eo pipefail
  cd /root/autodl-fs/work/GatedFix-RL
  conda activate gatedfix
  MODEL=/root/autodl-fs/models/Qwen3.5-4B
  DATA=data/sft_pilot_502.jsonl
  RUN=$(mktemp -d /root/autodl-fs/sft-smoke-XXXXXX)
  echo "本次试训目录 $RUN"
  git rev-parse HEAD > "$RUN/commit.txt"
  python -m pip list --format=columns > "$RUN/environment.txt"
  python scripts/train_sft.py --check-data --data "$DATA"
  python scripts/train_sft.py --check-tokenizer --model "$MODEL" --data "$DATA" --max-length 6144
  CUDA_VISIBLE_DEVICES=0 python -u scripts/train_sft.py --train \
    --model "$MODEL" --data "$DATA" --out "$RUN/model" \
    --rank 16 --epochs 1 --accum 4 --max-steps 3 --lr 3e-5 --max-length 6144 \
    2>&1 | tee "$RUN/train.log"
  test -s "$RUN/model/adapter/adapter_config.json"
  test -s "$RUN/model/adapter/adapter_model.safetensors"
  ls -lh "$RUN/model/adapter/"
)
```

- [ ] 分词输出包含 `Decisions: 170`，日志达到 `step=3`，loss 有限，梯度范数有非零值，两个 adapter 文件都非空。记录终端打印的试训目录。
可另开终端执行 `watch -n 1 nvidia-smi` 观察显存。试训数据仅覆盖 CWE-502 和固定五步路径，不能据此判断修复率提升。

## 5. 正式 SFT 和合并 M1

### 5.1 构造或直接使用 M0.5 数据

- [x] 本地已生成 [data/sft_train.jsonl](../data/sft_train.jsonl)，包含 419 条轨迹、1,853 个动作、12 类 CWE。样本筛选结果和工具路径分布见 [构建报告](../data/sft_train.report.json)。
- [ ] 训练前抽查各类别的描述、局部修改和观察，确认真实分词长度。首版使用单文件参考补丁，后续可以补充长上下文、多次编辑和纠错示范。

**直接使用。** 将数据、报告和构建脚本一起提交到 GitHub。在 AutoDL 同步该提交后，执行以下检查。无需安装 PyArrow、启动 vLLM 或调用教师 API。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
cat data/sft_train.report.json
python scripts/train_sft.py --check-data --data data/sft_train.jsonl
python scripts/train_sft.py --check-tokenizer --data data/sft_train.jsonl \
  --model /root/autodl-fs/models/Qwen3.5-4B --max-length 6144
```

**可选重建。** 在隔离且无密钥的 CPU 环境中运行。生成器会执行数据集里的 Python 代码和功能用例。仓库的轻量子进程只提供资源限制。以下命令使用新目录，不覆盖已验证的文件。重建数量可能随 Python 和可选依赖变化。

```bash
(
  set -eo pipefail
  conda activate gatedfix
  cd /root/autodl-fs/work/GatedFix-RL
  python -m pip install pyarrow
  BUILD=$(mktemp -d data/rebuild-XXXXXX)
  python scripts/build_sft_train.py --out "$BUILD/sft_train.jsonl"
  cat "$BUILD/sft_train.report.json"
  python scripts/train_sft.py --check-data --data "$BUILD/sft_train.jsonl"
)
```

构建流程如下。

1. 从 SecCodePLT+ 的 `train.parquet` 读取原始任务、代码片段、参考修复和功能用例。只读取 `test.parquet` 的 ID 做隔离。试训的 34 条已包含在正式数据中，不要再次拼接。排除 PatchEval、验证集和动态安全测试。
2. 在 12 个候选 CWE 类别内，按任务 CWE 调用 ReaL 辅助筛选，要求原始代码命中目标告警、参考修复后扫描通过。此筛选在离线构建阶段执行。模型收到的工具观察来自 M0.5 环境，可能显示零告警。
3. 原始功能测试需通过。将参考差异转换成能唯一匹配原文的 JSON 编辑，在 `RepairEnv` 回放 4–5 个动作。要求最终功能测试通过、门控奖励为 1、提交非空、补丁能重新应用并精确还原参考代码。按任务 ID 和原始代码 AST 去重。
4. 每行是一条完整轨迹，包含 `task_id`、`source`、`cwe`、`profile`、`messages`。训练时每个动作单独监督。Route 1 的 `collect_sft_trajectories.py` 生成 XML，不能直接改名交给 `train_sft.py`。

### 5.2 训练和合并

- [ ] 在 SecCodePLT+ 留出集上记录 5 轮 M0.5 的 Func-Sec@1。
- [ ] 数据就绪后执行下面的命令。正式训练从原始基座开始，使用 rank 64、2 个 epoch，每 16 个动作更新一次。训练成功后自动加载 adapter 并合并权重。提前为合并模型留出磁盘空间。

```bash
(
  set -eo pipefail
  cd /root/autodl-fs/work/GatedFix-RL
  conda activate gatedfix
  MODEL=/root/autodl-fs/models/Qwen3.5-4B
  DATA=data/sft_train.jsonl
  test -s "$DATA" || { echo "请先准备正式数据 $DATA"; exit 1; }
  python scripts/train_sft.py --check-data --data "$DATA"
  python scripts/train_sft.py --check-tokenizer --model "$MODEL" --data "$DATA" --max-length 6144
  RUN=$(mktemp -d /root/autodl-fs/sft-m1-XXXXXX)
  echo "本次正式训练目录 $RUN"
  git rev-parse HEAD > "$RUN/commit.txt"
  python -m pip list --format=columns > "$RUN/environment.txt"
  CUDA_VISIBLE_DEVICES=0 python -u scripts/train_sft.py --train \
    --model "$MODEL" --data "$DATA" --out "$RUN/model" \
    --rank 64 --epochs 2 --accum 16 --lr 3e-5 --max-length 6144 \
    2>&1 | tee "$RUN/train.log"
  CUDA_VISIBLE_DEVICES=0 python scripts/train_sft.py --model "$MODEL" \
    --merge-adapter "$RUN/model/adapter" --out "$RUN/M1"
  echo "复测时将 vLLM 模型目录设为 $RUN/M1"
)
```

- [ ] 按 [AutoDL 手册](../AUTODL_M05_SFT.md) 使用本次输出的 M1 路径和相同的 5 轮设置复测。分别记录有效提交率、Func-Sec@1 和 PatchEval 全仓库验证结果。

训练脚本不支持断点续训。若只有合并失败，保留已生成的 adapter，单独重跑合并命令，将 `RUN` 设置为终端打印的正式训练目录，并为 `--out` 指定尚不存在的目录。
