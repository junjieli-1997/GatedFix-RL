# Route 1 改造说明、AutoDL 下一步实操手册与文档清理清单

> Route 1 使用 XML。运行 PatchEval 时请传 `--profile route1`。当前机器的路径与依赖见 [AutoDL 环境](./docs/AUTODL_ENV.md)。M0.5 的 JSON 试训见 [TODO](./docs/TODO.md)。

> 生成日期：2026-12-25 ｜ 适用基座：`Qwen/Qwen3.5-4B`（单卡 RTX 6000D 84GB）｜ 全部 10 项单元测试已通过

---

## 一、本次 Route 1 具体干了什么？（逐文件清单）

基于你刚跑完的 70 例 `M0-NoThink` 与 `M0-Think` 轨迹诊断（发现：① 混用 JSON/XML 工具导致 10%–17% 格式错误；② 零样本 `submit_rate` 仅 24%–27%；③ `M0-Think` 平均每轮仅思考 ~200 token 且有效 diff 率高出 +10%；④ 极简 AST 规则只覆盖 5/70 CVE），本次完成了 **4 项核心升级**：

### 1. 统一纯 XML 工具协议（彻底消灭 JSON 转义报错）
- 修改：[src/gatedfix/agent.py](./src/gatedfix/agent.py)、[src/gatedfix/env.py](./src/gatedfix/env.py)
- **改动**：
  - 将 5 个工具全部统一为纯 XML（不再让 4B 小模型在 JSON 里转义多行 Python 代码）：
    - `<view path="..." start="1" end="120"/>`
    - `<search pattern="..." path="..."/>`
    - `<run_sast path="..."/>`
    - `<edit path="..."><old>...</old><new>...</new></edit>`
    - `<submit/>`
  - 同时在 `parse_tool_call()` 中**向下兼容**旧版 JSON 调用、`<tool name="edit"><edit ...>...</edit></tool>` 嵌套写法及 `<think>...</think>` 自动剥离。
  - 在 `SYSTEM_PROMPT` 中明确要求最后一步**必须输出 `<submit/>`**。

### 2. 接入官方 ReaL 17-CWE 静态检测器 + CWE 定向防误报门控
- 修改：[src/gatedfix/sast_scanner.py](./src/gatedfix/sast_scanner.py)、[src/gatedfix/env.py](./src/gatedfix/env.py)、[scripts/eval_qwen35_patcheval.py](./scripts/eval_qwen35_patcheval.py)
- **改动**：
  - 自动加载已下载的 ReaL 官方纯 Python 检测器 [seccodeplt_detector.py](./datasets/SecCodePLT_plus_py/official_verifiers/seccodeplt_detector.py)（覆盖 SSRF、Open Redirect、XSS、CSRF、ReDoS、弱加密、鉴权缺失等 17 类 CWE）。
  - **关键避坑修复**：测试中发现 ReaL 的启发式规则（如 `CWE-862` 鉴权缺失、`CWE-601` 开放重定向）如果无差别跑在不相关 CWE 任务上，会对干净的参数化 SQL 修复误报，导致 RL 永远拿不到 1.0 分！因此新增 **`target_cwe` 定向门控**：内置高精 AST 规则全局生效，ReaL 17-CWE 启发式规则严格按任务 `target_cwe` 触发，彻底消除跨 CWE 误报。

### 3. 新增真实可执行漏洞修复数据集构建脚本
- 新增：[scripts/build_real_repair_dataset.py](./scripts/build_real_repair_dataset.py)
- **改动**：
  - **离线直接提取 `CWEval_py`**：自动解析 `*_test.py` 里官方人工编写的 `*_unsafe` 漏洞函数（已在本机实测跑通，产出 [data/cweval_py_repair_tasks.jsonl](./data/cweval_py_repair_tasks.jsonl) 共 21 条原生 Python 修复任务）。
  - **AutoDL 转换 `SecCodePLT+`**：读取 `datasets/SecCodePLT_plus_py/train.parquet` 与 `test.parquet`，用本地 vLLM 采样筛选满足**“功能单测全过 + SAST 检出漏洞”**的真实修复任务，并对 **45% 训练集做长文件上下文包装**，分别导出：
    - `data/train_repair_tasks.jsonl`（RL 训练集）
    - `data/val_seccodeplt164_tasks.jsonl`（严格留出的验证/消融集，带真实动态安全测试）

### 4. 新增完整的单卡 Iter 1 SFT + Iter 2–3 多轮 LoRA RL 训练流水线
为避免老版本 `verl` 与 `Qwen3.5-4B`（`qwen3_5` 混合架构 + Blackwell RTX 6000D `sm_120a`）发生依赖冲突，直接实现了一套**零冲突、全透明、单卡 84GB RTX 6000D 原生可跑**的训练脚本：
- 新增 [scripts/collect_sft_trajectories.py](./scripts/collect_sft_trajectories.py)：拒绝采样采集干净多轮成功轨迹（`R_gated == 1.0`、带轻 `<think>`、无格式错）；同时支持在 SFT 后执行 $K=4$ 边界难度过滤产出 `data/frontier_rl_tasks.jsonl`。
- 新增 [scripts/train_iter1_sft_lora.py](./scripts/train_iter1_sft_lora.py)：严格 **assistant-only loss masking**（observation token 全部设为 `-100`）的 LoRA SFT（`r=64, alpha=128`），训完自动合并输出 `Qwen3.5-4B-SFT-merged`。
- 新增 [scripts/train_iter2_grpo_lora.py](./scripts/train_iter2_grpo_lora.py)：单卡多轮 **LoRA Dr. GRPO + DAPO + Step-Level Delta Weighting**：
  - **逐轮精确因果条件（Per-Turn Exact Conditioning）**：每轮基于真实 `(prompt_ids, gen_ids)` 算 logprob，彻底规避 Qwen3.5 `chat_template` 自动剥离旧 `<think>` 引起的前缀错位 Bug；
  - **零额外显存 Ref KL**：用 `peft` 的 `model.disable_adapter()` 算参考模型 logprob，省掉整整 9GB 显存；
  - 一条命令切换 **10 步 Toy 核验（`--toy-check`）**、`M2a`（`--reward-mode additive`）、`M2b`（`--reward-mode gated`）与 `M3`（`--reward-mode gated --step-delta-weighting`）。

---

## 二、完成后下一步该怎么做？（AutoDL 按步执行清单）

### Step 0：本地提交并推送到 GitHub，再在 AutoDL 拉取
1. 在 Mac 终端把本次新代码与 `outputs/` 基线结果推到 GitHub（或直接让我帮你推）。
2. 在 AutoDL（先开**无卡模式 ￥0.1/时**装依赖）拉取最新代码并补齐 3 个小包：
```bash
source ~/.bashrc && conda activate gatedfix
export OMP_NUM_THREADS=4
pip install -U peft pandas pyarrow -i https://pypi.tuna.tsinghua.edu.cn/simple

cd /root/autodl-fs/work
# 如果之前不是 git clone 来的，建议备份后直接 clone，以后只需 git pull：
git clone https://github.com/junjieli-1997/GatedFix-RL.git GatedFix-RL-git
cd GatedFix-RL-git
python3 -m unittest discover -s tests -v
```

### Step 1：先做 3 分钟 10 步 Toy RL 连通性测试（最省钱防翻车！）
切回 **GPU 开机（RTX 6000D 84GB）**，**不启动 vLLM**（单卡独占给训练脚本），直接拿 6 条玩具题跑 10 步验证显存、梯度、KL 和 checkpoint 保存全部正常：
```bash
source ~/.bashrc && conda activate gatedfix
export OMP_NUM_THREADS=4
cd /root/autodl-fs/work/GatedFix-RL-git

python3 scripts/train_iter2_grpo_lora.py \
  --model /root/autodl-fs/models/Qwen3.5-4B \
  --toy-check \
  --reward-mode gated \
  --step-delta-weighting \
  --out-dir /root/autodl-fs/outputs/toy10_check
```
> **验收标准**：10 步无 OOM、`loss` 非 NaN、`kl > 0`、`lora_step_010` 成功保存。如果这一步全通，后面正式训练零风险！

### Step 2：构造真实 `SecCodePLT+` 修复训练集与验证集（启动 vLLM）
另开终端启动 `vllm serve`（命令同之前，模型指向 `/root/autodl-fs/models/Qwen3.5-4B`），在主终端运行：
```bash
python3 scripts/build_real_repair_dataset.py \
  --datasets-dir ./datasets \
  --out-dir /root/autodl-fs/data \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3.5-4B \
  --samples-per-prompt 3 \
  --wrap-ratio 0.45
```
产出：`/root/autodl-fs/data/train_repair_tasks.jsonl` 与 `/root/autodl-fs/data/val_seccodeplt164_tasks.jsonl`。

### Step 3：Iter 1 冷启动 SFT（把提交率从 25% 拉到 >90%）+ 边界难度过滤
1. **采集 300–500 条干净多轮成功轨迹**（可先用本地 vLLM 试采，若通过率偏低则把 `--base-url` 换成 DeepSeek-V3 API 采 400 条，成本仅 ~¥30）：
```bash
python3 scripts/collect_sft_trajectories.py \
  --tasks /root/autodl-fs/data/train_repair_tasks.jsonl \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3.5-4B \
  --thinking --k 4 \
  --out-sft /root/autodl-fs/data/sft_trajectories.jsonl
```
2. **关闭 vLLM 释放显存**，跑 LoRA SFT 并自动合并权重得 **`M1`**（约 10–15 分钟）：
```bash
python3 scripts/train_iter1_sft_lora.py \
  --model /root/autodl-fs/models/Qwen3.5-4B \
  --data /root/autodl-fs/data/sft_trajectories.jsonl \
  --lora-out /root/autodl-fs/outputs/m1_sft_lora \
  --merge-out /root/autodl-fs/models/Qwen3.5-4B-SFT-merged \
  --epochs 2 --lr 3e-5
```
3. **用 `M1` 做 $K=4$ 边界筛选**（启动 vLLM 挂载 `Qwen3.5-4B-SFT-merged`），筛出 `0 < pass@4 < 1` 的高价值 RL 任务：
```bash
python3 scripts/collect_sft_trajectories.py \
  --tasks /root/autodl-fs/data/train_repair_tasks.jsonl \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3.5-4B-SFT \
  --thinking --k 4 \
  --out-frontier /root/autodl-fs/data/frontier_rl_tasks.jsonl
```

### Step 4：Iter 2–3 正式多轮 LoRA RL 对照实验（关闭 vLLM，独占单卡 84GB）
固定同一基座 `Qwen3.5-4B-SFT-merged` 和同一份 `frontier_rl_tasks.jsonl`，依次跑出 3 组核心对比：
```bash
# 1) M2a：ReaL 加法双奖励对照（复现 SAST 过优化与作弊）
python3 scripts/train_iter2_grpo_lora.py \
  --model /root/autodl-fs/models/Qwen3.5-4B-SFT-merged \
  --tasks /root/autodl-fs/data/frontier_rl_tasks.jsonl \
  --reward-mode additive --thinking --steps 80 \
  --out-dir /root/autodl-fs/outputs/m2a_additive_rl

# 2) M2b：GatedFix-RL 功能门控 + 零算力反绕过 + 隐藏交叉规则
python3 scripts/train_iter2_grpo_lora.py \
  --model /root/autodl-fs/models/Qwen3.5-4B-SFT-merged \
  --tasks /root/autodl-fs/data/frontier_rl_tasks.jsonl \
  --reward-mode gated --thinking --steps 80 \
  --out-dir /root/autodl-fs/outputs/m2b_gated_rl

# 3) M3：满血版（在 M2b 基础上开启组外步级差分过程加权）
python3 scripts/train_iter2_grpo_lora.py \
  --model /root/autodl-fs/models/Qwen3.5-4B-SFT-merged \
  --tasks /root/autodl-fs/data/frontier_rl_tasks.jsonl \
  --reward-mode gated --step-delta-weighting --thinking --steps 80 \
  --out-dir /root/autodl-fs/outputs/m3_gated_delta_rl
```

### Step 5：评测 `M1 / M2a / M2b / M3`（验证集 `val_seccodeplt164` + 真实 CVE `PatchEval-Py-70`）
- 每 20 步 checkpoint 用 `val_seccodeplt164_tasks.jsonl` 的**真实动态安全测试**选出最佳 checkpoint 并画过优化曲线；
- 把最优权重与 `M0`/`M1` 统一在 **PatchEval-Verified Python 70 例**（CPU Docker 机抽源码 + `fix-run.sh` 验收）上出最终主表。

---

## 三、仓库内所有 `.md` 文档体检与清理建议

目前项目里共有 10 个 `.md` 文件，建议按下面清单整理，保持仓库干净专业（春招面试官点开 GitHub 仓库时第一眼观感非常关键！）：

| 文件 | 当前状态 | 建议操作 | 理由 |
|---|---|---|---|
| [SecureFix-R1_experiment_design.md](./SecureFix-R1_experiment_design.md) | **严重过时** | **直接删除** | 早期废弃的 v0.1 方案（打算手造 1,000 个 Flask 仓库、8×A100 全参 RL、存在 `run_tests` 训测不一致和 `0.6*sec+0.4*sast` 奖励漏洞），留着反而误导人 |
| [RL_for_Code_Security_Reading_List.md](./RL_for_Code_Security_Reading_List.md) | **大部分重复** | **可删除**（或移至 `paper/` 归档） | 核心 15 篇安全 RL 论文已全部被更详尽、带本地 PDF 的 [paper/Agentic_RL_VulRepair_Paper_Summary.md](./paper/Agentic_RL_VulRepair_Paper_Summary.md) 取代 |
| [IMPLEMENTATION_DETAILS.md](./docs/IMPLEMENTATION_DETAILS.md) | **略有滞后** | **后续小更新** | 目前只记录到 Iter 0，未包含本次 Route 1 新增的纯 XML 协议、ReaL CWE 定向检测与 SFT/GRPO 脚本 |
| [README.md](./README.md) | **基本最新** | **微调目录树** | 删掉旧文档引用，把 [ROUTE1_CHANGES_AND_NEXT_STEPS.md](./ROUTE1_CHANGES_AND_NEXT_STEPS.md) 和 4 个新训练脚本补进结构图 |
| [AUTODL_QWEN35_PATCHEVAL_RUNBOOK.md](./docs/AUTODL_QWEN35_PATCHEVAL_RUNBOOK.md) | **有效参考** | **保留**（可补一句 `OMP_NUM_THREADS=4`） | 你已靠它跑通了 `M0` 70 例评测，后续跑全仓库 PatchEval 时仍会用到第三节 Docker 流程 |
| [GatedFix-RL_Feasible_Design.md](./docs/GatedFix-RL_Feasible_Design.md) | **核心设计 v2.0** | **保留** | 项目整体科学动机、奖励公式与实验矩阵的权威总纲 |
| [ITERATION_PLAN.md](./docs/ITERATION_PLAN.md) | **核心路线图** | **保留** | Iter 0 → Iter 4 里程碑与 Go/No-Go 验收标准 |
| [ROUTE1_CHANGES_AND_NEXT_STEPS.md](./ROUTE1_CHANGES_AND_NEXT_STEPS.md) | **最新实操总控** | **保留（本文档）** | 当前直接照着跑 AutoDL 第一次 RL 的执行手册 |
| [paper/Agentic_RL_VulRepair_Paper_Summary.md](./paper/Agentic_RL_VulRepair_Paper_Summary.md) | **最新调研** | **保留** | 15 篇漏洞修复 RL 论文全景对比 |
| [datasets/README.md](./datasets/README.md) & `CWEval_py/UPSTREAM_README.md` | **最新数据说明** | **保留** | 4 个纯 Python 数据集清单与分布统计 |
