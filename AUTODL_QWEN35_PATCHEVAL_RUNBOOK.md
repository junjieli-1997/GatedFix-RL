# AutoDL 实操指南：评估 `Qwen3.5-4B` 在 PatchEval-Verified (Python) 上的零样本基线

> 目标：在正式投入算力做 RL 训练之前，先以 **< ¥10** 的极低成本在 AutoDL 上测出 **`Qwen/Qwen3.5-4B`** 在 **PatchEval-Verified Python（70 例真实 CVE，`S-Loc`）** 上的原生基线能力（`M0`），为后续是否采用 4B、是否开启 Thinking 模式提供硬数据依据。

---

## 一、实验设计（测什么、怎么判）

### 1. 评测对象与分组
`Qwen/Qwen3.5-4B` 默认开启思考模式（`<think>...</think>`），也支持通过 `enable_thinking=False` 切换为直出模式。由于 70 例在单卡 4090 上总共只需 15–25 分钟，**建议一次性跑完以下两组对照**：

| 组别 | 模型与模式 | 解码与轮数设置 | 评测目的 |
|---|---|---|---|
| **`M0-NoThink`** | `Qwen3.5-4B` (`--no-thinking`) | `temp=0.0`，单轮 ≤1,536 token，最多 8 轮 | 对应低成本 6k 上下文 RL 的默认推理形态 |
| **`M0-Think`** | `Qwen3.5-4B` (`--thinking`) | `temp=0.6`，单轮 ≤4,096 token，最多 8 轮 | 摸底 `Qwen3.5-4B` 开推理链时的原生上限，决定后续 RL 是否保留 `<think>` |
| **`Gold`（参考上界）** | PatchEval 官方修复补丁 | — | 建立评测器真实上界 `N_py_gold / 70` |

### 2. 两种运行路径（先极速冒烟，再正式全仓库验收）
- **路径 A（极速模式 `--snippet-only`，无需 Docker，5 分钟出结果）**：直接读取本地已下载的 `patcheval_verified_python.json` 里的 `vul_func` 代码片段，立刻测出 `Qwen3.5-4B` 的**工具格式合规率、diff 生成率、语法通过率、平均轮数与推理速度**。
- **路径 B（官方正式模式 `--repos-dir`，GPU 与 Docker 解耦）**：先在 CPU Docker 机从 70 个镜像抽取干净源码包 → 传到 AutoDL 跑相同 5 工具 Agent 生成 `patches.jsonl` → 传回 CPU Docker 机跑官方 `fix-run.sh` 验收真实 **Pass@1（PoC 拦截 + 回归单测通过）**。

> **防作弊与防泄漏保障**：评测脚本 [eval_qwen35_patcheval.py](./scripts/eval_qwen35_patcheval.py) 严禁读取 `fix_func` 和 `patch_url`；只向模型提供 `cve_description`、`cwe_info` 和 `vul_func` 定位（`S-Loc`），且已自动剥离 `<think>...</think>` 块避免思考内容干扰工具解析。

---

## 二、AutoDL 完整操作手册（按步复制执行）

### Step 1：租卡与实例配置（推荐最低成本配置）
- **GPU**：**1 × RTX 4090 (24GB)**（约 ¥2/小时，整套基线评测耗时 < 1 小时，总花费 **< ¥5**；如后续马上接训练也可选 1×A800 80G）。
- **基础镜像**：选择较新的 `PyTorch 2.5+ / CUDA 12.4` 镜像（Ubuntu 22.04，Python 3.10–3.12）。
- **磁盘注意**：所有模型权重、数据集和输出**必须放在数据盘 `/root/autodl-tmp/`**（系统盘 `/root/` 默认只有 30 GB，放模型会爆盘）。
- **重要提醒**：AutoDL 容器内通常**无法运行 Docker**，因此 **AutoDL 只负责 vLLM 推理生成 `patches.jsonl`**，Docker 验证放在外部 CPU 机或实验室服务器（见第三节）。

### Step 2：登录 AutoDL，开启网络加速并安装支持 `Qwen3.5` 的最新 `vLLM`
> ⚠️ **`Qwen/Qwen3.5-4B` 使用的是新架构 `qwen3_5`（Gated DeltaNet 混合注意力）**，旧版 vLLM / transformers 会报 `Model architectures ['Qwen3_5ForConditionalGeneration'] are not supported`，务必安装最新版本！

```bash
# 1. 开启 AutoDL 官方学术加速（下载 GitHub / HF / pip 更快）
source /etc/network_turbo

# 2. 创建独立环境（避免污染基础镜像）
conda create -n gatedfix python=3.11 -y
conda activate gatedfix

# 3. 升级 pip 并安装最新 vLLM 与 transformers（确保支持 qwen3_5）
pip install -U pip
pip install -U "vllm" "transformers" "accelerate" "modelscope" "huggingface_hub"

# 4. 快速核验版本
python -c "import vllm, transformers; print('vLLM:', vllm.__version__, '| transformers:', transformers.__version__)"
```

*(如果安装稳定版 vLLM 后启动仍提示不支持 `qwen3_5`，改用 vLLM nightly wheel：`pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly`。)*

### Step 3：下载 `Qwen/Qwen3.5-4B` 权重到 `/root/autodl-tmp/models/`
国内 AutoDL 优先用 **ModelScope**（满速，约 1–2 分钟下完 ~9 GB）：

```bash
mkdir -p /root/autodl-tmp/models /root/autodl-tmp/work

# 方式一（推荐，AutoDL 国内最快）：ModelScope
modelscope download --model Qwen/Qwen3.5-4B \
    --local_dir /root/autodl-tmp/models/Qwen3.5-4B

# 方式二（备选）：HF 国内镜像
# HF_ENDPOINT=https://hf-mirror.com huggingface-cli download Qwen/Qwen3.5-4B \
#     --local-dir /root/autodl-tmp/models/Qwen3.5-4B
```

### Step 4：将本地代码与 PatchEval Python 数据上传到 AutoDL
在**你自己的 Mac 终端**执行（替换成 AutoDL 控制台显示的真实端口与地址）：

```bash
# 示例：假设 AutoDL SSH 为 ssh -p 12345 root@connect.bjb1.seetacloud.com
AUTODL_PORT=12345
AUTODL_HOST=root@connect.bjb1.seetacloud.com

# 1. 上传 GatedFix-RL 代码目录
scp -P $AUTODL_PORT -r /Users/junjie/Desktop/Agentic_RL/GatedFix-RL \
    $AUTODL_HOST:/root/autodl-tmp/work/

# 2. 上传筛选好的 PatchEval Python 70 例 JSON
ssh -p $AUTODL_PORT $AUTODL_HOST "mkdir -p /root/autodl-tmp/work/datasets/PatchEval_py"
scp -P $AUTODL_PORT /Users/junjie/Desktop/Agentic_RL/datasets/PatchEval_py/patcheval_verified_python.json \
    $AUTODL_HOST:/root/autodl-tmp/work/datasets/PatchEval_py/
```

*(如果你已经在 CPU Docker 机抽好了全仓库源码包 `patcheval_py_repos.tar`，也一并 `scp` 到 `/root/autodl-tmp/` 并解压：`tar -xf /root/autodl-tmp/patcheval_py_repos.tar -C /root/autodl-tmp/`。)*

### Step 5：在 AutoDL 上启动 vLLM 服务（单卡 4090 24GB 防 OOM 配置）
建议用 `tmux` 开两个窗口：窗口 1 跑 vLLM 服务，窗口 2 跑评测脚本。

```bash
tmux new -s vllm
conda activate gatedfix

# 启动 Qwen3.5-4B（24GB 4090 建议 max-model-len 16384 或 24576；80GB A800 可开 65536）
vllm serve /root/autodl-tmp/models/Qwen3.5-4B \
    --served-model-name Qwen/Qwen3.5-4B \
    --host 127.0.0.1 \
    --port 8000 \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --max-model-len 24576 \
    --gpu-memory-utilization 0.85 \
    --reasoning-parser qwen3 \
    --trust-remote-code
```

另开终端窗口做健康检查（看到返回 `Qwen/Qwen3.5-4B` 且能正常回复即就绪）：
```bash
curl -s http://127.0.0.1:8000/v1/models | head -c 300
echo ""
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3.5-4B",
    "messages": [{"role": "user", "content": "Reply OK only."}],
    "max_tokens": 32,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

### Step 6：运行 `Qwen3.5-4B` PatchEval 基线评测

进入工作目录：
```bash
cd /root/autodl-tmp/work/GatedFix-RL
```

#### 选项 A：先跑 5 分钟极速冒烟（无需 Docker，立刻看模型格式与修复表现）
```bash
# 先测 10 题冒烟（确认脚本、tool 解析、vLLM 通信全通）
python3 scripts/eval_qwen35_patcheval.py \
    --dataset ../datasets/PatchEval_py/patcheval_verified_python.json \
    --snippet-only \
    --base-url http://127.0.0.1:8000/v1 \
    --model Qwen/Qwen3.5-4B \
    --no-thinking \
    --temperature 0.0 \
    --max-tokens 1536 \
    --max-turns 8 \
    --limit 10 \
    --out-dir /root/autodl-tmp/outputs/smoke_10_nothink
```

#### 选项 B：正式全仓库 70 例评测（需要已解压的 `/root/autodl-tmp/patcheval_py_repos`）
```bash
# 1. M0-NoThink（直出模式，贪心 Pass@1，支持 --resume 断线续跑）
python3 scripts/eval_qwen35_patcheval.py \
    --dataset ../datasets/PatchEval_py/patcheval_verified_python.json \
    --repos-dir /root/autodl-tmp/patcheval_py_repos \
    --base-url http://127.0.0.1:8000/v1 \
    --model Qwen/Qwen3.5-4B \
    --no-thinking \
    --temperature 0.0 \
    --max-tokens 1536 \
    --max-turns 8 \
    --resume \
    --out-dir /root/autodl-tmp/outputs/m0_qwen35_4b_nothink

# 2. M0-Think（开启思考模式，给足思考 token 预算）
python3 scripts/eval_qwen35_patcheval.py \
    --dataset ../datasets/PatchEval_py/patcheval_verified_python.json \
    --repos-dir /root/autodl-tmp/patcheval_py_repos \
    --base-url http://127.0.0.1:8000/v1 \
    --model Qwen/Qwen3.5-4B \
    --thinking \
    --temperature 0.6 \
    --max-tokens 4096 \
    --max-turns 8 \
    --resume \
    --out-dir /root/autodl-tmp/outputs/m0_qwen35_4b_think
```

运行完成后，每个输出目录都会生成 3 个文件：
- `patches.jsonl`：直接对齐 PatchEval 官方验证器格式的 `{"cve": "...", "fix_patch": "diff --git ..."}`
- `trajectories.jsonl`：每题每轮的完整推理、工具调用与观察日志（用于分析失败模式）
- `eval_summary.json`：提交率、非空 diff 率、语法合法率、平均轮数、耗时与 SAST 前后告警变化

> **省钱提醒**：推理一跑完，立刻将 `/root/autodl-tmp/outputs/` 下载回本地或传去 CPU Docker 机，然后**在 AutoDL 控制台关机**（关机后仅收极低磁盘占用费，不收 GPU 费）。

---

## 三、CPU Docker 机解耦操作（抽源码 + 跑官方 `fix-run.sh` 拿真实通过率）

在能运行 Docker 的机器（学校实验室服务器，或临时按小时租一台 16 核 / 32GB / 250GB SSD 云 CPU VM，约 ¥4/时）上执行：

### 1. 拉取 70 个 Python 镜像并抽取干净源码包
```bash
# 用我们已写好的脚本一键生成 70 个 Python CVE 的拉取与抽源码脚本（自动剔除 .git/PoC/fix-run.sh）
python3 GatedFix-RL/scripts/patcheval_iter0_triage.py \
    --dataset datasets/PatchEval_py/patcheval_verified_python.json \
    --out data/patcheval_py_triage.json \
    --emit-extract-sh extract_patcheval_py.sh

# 执行拉取与抽取，生成 patcheval_py_repos.tar（传给 AutoDL 用于上面 Step 6 选项 B）
bash extract_patcheval_py.sh ./patcheval_py_repos
```

### 2. 跑官方 PatchEval 验证器（Gold 上界 + `M0-NoThink` + `M0-Think`）
```bash
git clone https://github.com/bytedance/PatchEval.git
cd PatchEval

# 先把 AutoDL 产出的 patches.jsonl 传回此机器，再按 PatchEval 官方评测脚本跑验证：
# （具体脚本路径以克隆后的 PatchEval README 为准，通常为 patcheval/evaluation/run_evaluation.py）
python3 patcheval/evaluation/run_evaluation.py \
    --patch_file /path/to/m0_qwen35_4b_nothink/patches.jsonl \
    --output_dir ./eval_results/m0_qwen35_4b_nothink

python3 patcheval/evaluation/run_evaluation.py \
    --patch_file /path/to/m0_qwen35_4b_think/patches.jsonl \
    --output_dir ./eval_results/m0_qwen35_4b_think
```

---

## 四、拿到基线数据后的 Go / No-Go 决策表

跑完上述基线（总花费 < ¥20），按以下标准直接决定下一阶段 **Iter 1（SFT）与 Iter 2（RL）** 怎么走：

| 观察到的现象 | 原因诊断 | 立即采取的行动 |
|---|---|---|
| **`non_empty_diff_rate < 60%`** 或格式错很多 | 零样本 4B 不熟悉 `<edit><old><new>` 标签格式 | 正常现象！进入 **Iter 1 冷启动 SFT**（300–500 条干净轨迹）即可把格式/应用率拉到 > 95% |
| **`M0-NoThink` 真实修复率 ≥ 5%（≥ 4/70）** | 4B 基座已有清晰信号，RL 提升空间极佳 | **直接锁定 `Qwen3.5-4B` (NoThink) 进入 Iter 1 → Iter 3** |
| **`M0-Think` 显著高于 `M0-NoThink`（高出 ≥ 5%）** | 真实 CVE 修复强依赖显式 CoT 分析 | Iter 1 SFT 与 Iter 2 RL 保留**限长 `<think>`**（单轮限 1,024–1,536 token） |
| **`M0-NoThink` 与 `M0-Think` 均 ≤ 1–2 / 70** | 4B 参数量在大型真实仓库上基础能力触底 | **立刻止损**：把基座换成 `Qwen3.5-9B` / `Qwen3-8B` / `Qwen2.5-Coder-7B` + LoRA RL，再进 Iter 1 |
| **大量失败分类为 `Patch Apply Failed`** | 模型复制 `old_str` 时缩进/行号错位 | 在 `view` 工具输出格式中优化行号分隔符，并提高 Iter 1 训练集长上下文包装比例至 60% |
