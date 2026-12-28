# GatedFix-RL 迭代开发与实验执行计划（Iter 0 → Iter 4）

> 目标：在低成本（~¥1,500–¥2,100）、小模型（`Qwen3-4B-Instruct` / 备选 `Qwen2.5-Coder-7B`）条件下，完成一套**训练与评测工具 100% 一致、GPU 机零 Docker、步步可验收可迭代**的漏洞修复 Agentic RL 系统。

---

## 全局架构约束（所有迭代共享）

1. **统一 5 工具动作空间（Train = Eval）**：
   - `view(path, start, end)` / `search(pattern, path)` / `run_sast(path)` / `edit(path, old_str, new_str)` / `submit()`
   - 编辑后即时执行 `ast.parse` 语法检查，提交时输出标准 `diff --git` 补丁（直接兼容 PatchEval `patches.jsonl`）。
2. **工具与奖励验证器分层**：
   - Agent 在线交互只看到 `run_sast` 与语法检查，**绝不暴露 `unit_tests` 工具**；
   - 训练期由幕后 `Reward Verifier` 执行 `unit_tests` + `Primary/Hidden SAST` + `Anti-Hacking AST` + `Step-Level Delta`。
3. **数据集划分（防泄漏铁律）**：
   - **训练集**：`SecCodePLT+ (train 655)` + `SafeSQL` + `CWEval (Python)` 改装的修复任务（40%–50% 包装进 150–400 行上下文模块）；
   - **独立验证 / 消融集**：`SecCodePLT+ (held-out 164)`（训练全程不可见动态安全测试）；
   - **真实 CVE OOD 评测集**：`PatchEval-Verified (Python 70 例, S-Loc)`，按 `SAST-Detectable` 与 `SAST-Blind` 切片汇报。

---

## Iter 0：基础设施、零 Docker 沙箱、数据管道与基线摸底

### 本轮目标
用最低成本（~¥100，2–3 天）把**全套工程基座**打牢并验证可行性，杜绝后面花大钱跑 RL 才发现环境/模型/数据有硬伤。

### 具体开发与实验任务
1. **核心代码实现（已完成基础版，见 `src/gatedfix/`）**：
   - `sast_scanner.py`：进程内毫秒级主静态分析器（AST/污点规则覆盖 SQLi、CMDi、Path Traversal、Code Injection、Unsafe Deserialization、Weak Crypto、Hardcoded Secret、XSS、SSRF，可选叠加 Bandit API）+ 隐藏辅助交叉规则 + 零算力反绕过检测（`# nosec` / `eval,getattr` 混淆 / >55% AST 节点删除）。
   - `sandbox.py`：零 Docker `subprocess` + `resource.setrlimit` + 超时进程组强杀的功能单测运行器（目标 < 80 ms/次）。
   - `rewards.py`：实现对照加法奖励（`M2a`）、词典序功能门控 + 反绕过奖励（`M2b`）与组外步级差分过程加权（`M3`）。
   - `env.py` & `agent.py`：统一 5 工具多轮环境（含 `str_replace → git diff`、幕后静默 `Δfunc/Δsast` 记录）与 OpenAI/vLLM 兼容多轮推理器。
   - `data_prep.py` & `scripts/patcheval_iter0_triage.py`：SecCodePLT+/SafeSQL/CWEval 修复任务转换器、真实上下文模块包装器、PatchEval Python 70 例筛选与 `SAST-Detectable / SAST-Blind` 分片脚本。
2. **线上摸底实验**：
   - 在 CPU VM 上拉取 PatchEval Python 70 例镜像，跑 `gold patch` 拿到 `N_py_gold`，抽取 `repos_py.tar.zst`（剔除 `.git`、PoC、`fix-run.sh`）。
   - 用 `Qwen3-4B-Instruct`（vLLM）运行 `M0`（零样本 5 工具 Agent）评测 `SecCodePLT+-164` 与 `PatchEval-Py-70 (S-Loc)`。

### Go / No-Go 验收门控
- [ ] `pytest` 单元测试全部通过，单次沙箱验证（SAST + 单测）平均延迟 **< 100 ms**。
- [ ] 离线反作弊测试验证：照抄（0.2）、删代码（0.0）、`# nosec`/混淆（0.1）全部低于真实修复（1.0），且加法奖励成功复现作弊漏洞。
- [ ] `M0` 在 `SecCodePLT+-164` 上有合理基础分，在 `PatchEval-Py-70 (S-Loc)` 上不为全 0（若 4B 接近 0%，立刻以 ¥100 代价切换 `Qwen2.5-Coder-7B` 或 `Qwen3-8B`）。

---

## Iter 1：冷启动 SFT 与能力边界任务筛选（~3 天，~¥120）

### 本轮目标
教会小模型稳定使用 5 工具与 `str_replace` 格式（VulAgentRL 结论：SFT 热启动对小模型多轮 RL 必需），并筛出高梯度价值的训练子集以节省 60% 后续 RL 算力。

### 具体执行细节
1. **轨迹采集（拒绝采样）**：
   - 使用低成本强模型 API（DeepSeek-V3 / Claude Haiku）在训练集上跑多轮 5 工具采样。
   - 仅保留满足 `R_gated == 1.0`、轮数 ≤ 5、无冗余重复调用、diff 干净可应用的 **300–500 条**高质量轨迹。
2. **LoRA SFT 与权重合并**：
   - 仅对 assistant turn 计算 cross-entropy loss（observation token 严禁算 loss）。
   - 超参：`LoRA r=64, alpha=128, all-linear`，`lr=3e-5`，2 epochs，batch=16。
   - 训完后将 LoRA 合并进基座，产出 **`M1 (SFT-merged)`**（避免后续 RL 双 LoRA 叠加问题）。
3. **难度边界过滤（Frontier Filtering）**：
   - 用 `M1` 对全部 ~900–1,100 个训练任务做 $K=4$ 温度采样（`temp=0.7`）。
   - 剔除 4/4 全对（太简单）和 0/4 且毫无进展的极端任务，保留 **350–500 个边界任务**（$0 < \text{pass@4} < 1$，并保留少量 0/4 但单测已过的潜力任务）。

### Go / No-Go 验收门控
- [ ] `M1` 工具格式合规率 **> 95%**，补丁可应用率 **> 95%**。
- [ ] `SecCodePLT+-164` 上 `M1` 的 `Func-Sec@1` 明确高于 `M0`。
- [ ] 获得 350–500 个验证通过、无重复污染的边界 RL 任务 JSONL。

---

## Iter 2：MVP 多轮 LoRA RL（加法对照 `M2a` vs 门控反绕过 `M2b`，~5 天，~¥550）

### 本轮目标
在 `verl`（扩展 `yaof20/ReaL` 代码库）上跑通多轮 LoRA RL，用一组干净的对照实验直接验证核心科学假设：**门控+反绕过能否压制 SAST Reward Overoptimization**。

### 具体执行细节
1. **10 步 Toy RL 健全性核验（必做！）**：
   - 单元测试核验多轮轨迹的 `loss_mask`（observation token 严格为 0）。
   - 打印每步 `mean(|rollout_logp - actor_logp|)`，确保 vLLM 推理端每步正确同步最新 LoRA adapter。
2. **两组平行对照实验（固定相同基座 `M1`、相同边界数据、相同超参）**：
   - **`M2a`（ReaL 加法基线）**：`compute_additive_reward`（$0.5 r_{\text{func}} + 0.5 r_{\text{sast}}$）。
   - **`M2b`（门控+反绕过）**：`compute_gated_reward`（`-0.2 / 0.0 / 0.2 / 1.0 * G_anti_hack`，开启隐藏辅助静态规则）。
3. **核心 RL 超参**：
   - 硬件：`2×A800/A100 80G` 或 `4×RTX 4090`。
   - LoRA：`r=32` 或 `r=64`（`all-linear`），`lr=6e-6`（warmup 5 步）。
   - 算法：**Dr. GRPO**（token-level loss、去 std 归一化）+ **DAPO**（Clip-Higher `0.2 / 0.28`、Dynamic Sampling、超长截断 mask）+ `KL β=0.001`。
   - Rollout：`G=8`，24–32 任务/步，max_turns=5，max_ctx=6144，训 80–100 步。
4. **每 20 步过优化监控**：
   - 在 `SecCodePLT+-164` 上同时记录 `SAST-Clean Rate`、真实动态 `Func-Sec@1` 与 `KL`，挑选 `Func-Sec@1` 最高的 checkpoint 送往 CPU Docker 机评测 `PatchEval-Py-70`。

### Go / No-Go 验收门控
- [ ] `M2a` 暴露出可观测的作弊/过优化趋势（SAST-Clean 高但真 Func-Sec@1 停滞或回落）。
- [ ] `M2b` 在 `SecCodePLT+-164` 与 `PatchEval-Py-70` 上显著优于 `M1` 和 `M2a`。

---

## Iter 3：算法升级（步级差分过程加权）+ 误差驱动定向迭代（~5 天，~¥450）

### 本轮目标
针对 Iter 2 的训练日志与 PatchEval 失败案例做精准升级，产出最终主力模型 **`M3`**。

### 具体执行细节
1. **接入组外步级差分过程加权（`compute_step_delta_weights`）**：
   - 在 `verl` 的 GRPO policy loss 计算处将 `response_mask` 替换为 `step_weighted_mask`（仅改动 ~15 行）。
   - 保持 GRPO 组优势归一化不变，仅按轮次贡献（$\Delta_{\text{sast}} > 0 \Rightarrow 1.5$，$\Delta_{\text{func}} > 0 \Rightarrow 1.3$，空改/重复调用 $\Rightarrow 0.5$）调整每轮 token 更新幅度。
2. **误差驱动定向数据增强（Error-Driven Hard Mining）**：
   - 统计 `M2b` 在验证集和 PatchEval 失败日志中的主要错误模式（例如：长文件 diff 偏移、某几类高频 CWE 如 CWE-22/79/918 修补不彻底）。
   - 将训练集中长上下文包装比例提至 **50%–60%**，并对高频薄弱 CWE 提高采样权重，从 `M2b` 接续训练（或从 `M1` 重训 100 步）得 **`M3`**。

### Go / No-Go 验收门控
- [ ] `M3` 在 `SecCodePLT+-164` 与 `PatchEval-Py-70`（`SAST-Detectable` / `SAST-Blind`）上超越 `M2b`。
- [ ] 相比 `M2b`，`M3` 平均交互轮数下降 **15%–25%**，无效重复工具调用显著减少。

---

## Iter 4：零训练提分（Test-Time Scaling）、消融补齐与交付（~4 天，~¥300）

### 本轮目标
不增加重型训练成本，通过测试时重排进一步拉高真实 CVE 修复率，并补全所有春招面试必问消融与可复现材料。

### 具体执行细节
1. **补齐单轮对照 `M_1T`**：用相同门控奖励跑 1 组单轮 LoRA RL，严格量化多轮工具闭环的净收益。
2. **Pass@1 vs Pass@5 + 零训练重排（`M3 + Bo5`）**：
   - 在 `PatchEval-Py-70` 上采样 5 条候选轨迹（`temp=0.6`），先过滤掉语法错误/空 diff/触发反绕过检查的候选，再按 `SAST 告警数最少 → 修改最小化` 自动重排选 Top-1，汇报 `Pass@1`、`Bo5@1` 和 `Pass@5`。
3. **防退化与人工作弊审计**：
   - 跑 `HumanEval+` 确认通用代码能力未退化。
   - 抽检 `M2a` 与 `M3` 各 50 条“SAST 干净但真安全测试失败”样本，完成作弊分类统计表与 2–3 组前后 diff 对比案例。
4. **交付归档**：
   - 整理开源 GitHub 仓库（一键复现脚本、W&B 曲线、去污染报告）、上传 HuggingFace LoRA 权重、撰写简历 3 行项目描述与面试深挖 FAQ。
