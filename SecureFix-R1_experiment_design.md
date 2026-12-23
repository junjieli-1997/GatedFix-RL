# SecureFix-R1：面向真实 CVE 修复的小模型 Agentic RL

> 实验设计文档 v0.1 ｜ 目标评测：PatchEval-Verified（Python 子集）｜ 总预算：¥4,000 ｜ 周期：约 5 周（兼职）

---

## 0. 一句话概述

在**合成的、可执行验证的 Python 漏洞修复环境**中，用"SFT 冷启动 + 多轮 GRPO（DAPO / Dr. GRPO 修正）"训练一个 4B 的工具调用 Agent，然后在 **PatchEval-Verified 的 Python 真实 CVE 子集**上测它的迁移效果。同时用一组奖励消融来展示并缓解奖励作弊。

---

## 1. Motivation

### 1.1 问题

- 真实漏洞修复要定位、理解上下文、写补丁，还要保证功能不回退，是典型的多步 Agent 任务。
- 在 PatchEval 上，最强的商用模型加 Agent 框架也只能修好约两成 CVE（论文中 SWE-Agent + Gemini 2.5 在 230 个案例里修好 53 个，约 23%），说明这个任务远没有被解决。
- 小模型（≤8B）有部署成本低、能本地私有化的优势，而安全场景经常不允许把代码发给外部 API。但小模型做 Agent 修复的能力很弱，相关研究也少。

### 1.2 为什么用 RL，而不只用 SFT

- 安全修复的"正确答案"不唯一，同一个漏洞可以有多种合法补丁。SFT 模仿单一参考补丁，容易过拟合。
- 修复结果**可以自动验证**（PoC 不再触发、功能测试通过），天然适合 RLVR。
- 多轮工具调用（看代码 → 跑分析 → 改 → 自测）的策略，很难只靠静态示范学会。

### 1.3 研究问题

- **RQ1**：在合成的函数级或轻量仓库级环境里做 Agentic RL，能否提升小模型在**真实 CVE**（PatchEval Python）上的修复率？
- **RQ2**：奖励设计如何影响奖励作弊？对比"只用静态分析器"和"功能测试门控 × 安全检查"两种奖励。
- **RQ3**：RL 之后 Agent 的行为有什么变化？看工具调用分布、轮数、自测频率和失败类型。

### 1.4 与已有工作的关系（简历叙事）

| 已有工作 | 本项目补上的部分 |
|---|---|
| EMSE：SFT / PEFT 做安全代码生成 | 从 SFT 推进到 RL |
| Secure-Instruct：合成"有缺陷 / 正确"代码对 | 复用为 RL 训练任务的种子 |
| Secure-Miner：挖掘安全实践 | 作为任务来源和 CWE 知识 |
| FEC：Coding Agent 框架 | 复用 Agent 外壳和工具接口 |

---

## 2. 关于 PatchEval-Verified 的已知事实（需在第 0 周核实）

- 一共 230 个带 Docker 环境的 CVE，语言是 Go、JavaScript、Python，时间跨度 2015–2025。
- **Python 案例数官方 README 没写**，需要用 `patcheval/datasets/patcheval_verified.json` 里的 `programming_language` 字段统计。下文用 `N_py` 表示。
- 镜像名：`ghcr.io/patcheval-cve/patcheval-cve:cve-<year>-<id>`。拉取全部 230 个镜像需要 ≥500 GB 磁盘，官方建议 ≥16 核 CPU。
- 评测：补丁挂载到 `/workspace/fix.patch`，执行 `bash fix-run.sh`（600 秒超时），**退出码为 0 才算修复成功**。
- 补丁格式：JSONL，每条是 `{"cve": ..., "fix_patch": "diff --git ..."}`。
- 评测器会自动把失败分成补丁应用失败、编译失败、验证失败、执行错误几类。
- ⚠️ 官方提示：因为 PoC 被加强过，**原始 CVE 修复补丁本身也可能过不了**，所以需要先跑一遍 gold patch 建立上界。
- Agent 输入只允许用 `cve_description`、`repo` 和镜像环境；`patch_url` 和 `fix_func` 严禁使用。

---

## 3. 实验设置

### 3.1 评测场景

| 场景 | 给 Agent 的信息 | 定位 |
|---|---|---|
| **S-Loc（主实验）** | CVE 描述 + CWE + 漏洞函数位置（`vul_func`） | 对应论文的 location-oracle 设置；4B 模型的现实目标 |
| **S-E2E（附加）** | 只有 CVE 描述 + 仓库 | 端到端；预期数字很低，作为上限探索 |

**选择理由**：4B 模型做仓库级定位几乎肯定失败，结果会全是 0。S-Loc 能把"修复能力"和"定位能力"分开衡量，和训练环境的粒度也一致。

### 3.2 Agent 外壳（训练和评测共用）

基于 FEC 的 bash Agent 简化而来，ReAct 格式，最多 **10 轮**。

| 工具 | 功能 | 备注 |
|---|---|---|
| `view(path, start, end)` | 看文件片段 | |
| `search(pattern, path)` | 在仓库里 grep | 限制输出行数 |
| `run_sast(path)` | 对指定文件跑 semgrep / bandit | 返回告警列表 |
| `run_tests(target)` | 跑仓库已有的单元测试 | 只在训练环境开放；评测时对 PatchEval 关闭，防止接触 PoC |
| `edit(path, old, new)` | 字符串替换式编辑 | 自动生成 diff |
| `submit()` | 提交 | 输出 `git diff` |

**禁止**：Agent 不能读 `fix-run.sh`、PoC 文件或 `/workspace/fix.patch`。评测前从镜像里抽取源码时，就把这些文件剔除。

### 3.3 生成与验证解耦（关键工程设计）

AutoDL 这类 GPU 平台的实例本身就是容器，**通常不能在里面再跑 Docker**（需要确认）。而 PatchEval 的验证必须用 Docker。所以拆成两台机器：

```
[Docker 机：实验室服务器 / 云上 CPU 虚拟机]        [GPU 机：AutoDL]
 1. 拉取 Python 子集镜像
 2. 从每个镜像抽取 /workspace 源码（去掉 .git、PoC、fix.*）
    → repos_py.tar.zst  ─────────────────────────→  3. Agent 在只读源码副本上推理
                                                        （vLLM 服务 Qwen3-4B）
                                                     4. 输出 patches.jsonl
 5. run_evaluation.py 验证  ←────────────────────────
 6. summary.json / 失败分类
```

好处：GPU 机完全不需要 Docker；验证可以在便宜的 CPU 机上批量跑；每个 checkpoint 的评测成本很低。

### 3.4 训练环境：SecureFix-Gym（自建）

**任务来源**

1. **Secure-Instruct / CWEBench 的 Python 部分**：有缺陷的代码作为初始状态，正确代码作为参考（只用来过滤，不给模型看）。
2. **Secure-Miner 的 Python 片段**：反向注入漏洞，构造修复任务（用 LLM 注入，再用 SAST 加测试确认漏洞确实存在）。
3. **轻量仓库化**：把 30–50% 的任务包装成 3–8 个文件的小仓库（比如 Flask 或 FastAPI 小应用、CLI 工具），让 Agent 学会跨文件查看上下文，缩小和 PatchEval 的差距。

**CWE 对齐（不是泄漏）**：先统计 PatchEval Python 子集的 CWE 分布（预计以 CWE-22 路径遍历、CWE-79 XSS、CWE-918 SSRF、CWE-94 / 78 注入、CWE-1333 ReDoS、CWE-400 资源耗尽为主，以实际统计为准），然后让训练任务覆盖这些 CWE。

**每个任务包含**

- `func_tests/`：功能测试（LLM 生成，**必须在参考修复版本上通过、在漏洞版本上也通过**，这样才能隔离出"安全"这个维度）
- `sec_tests/`：安全测试（LLM 生成的 exploit 或 PoC，**必须在漏洞版本上触发、在参考版本上不触发**）
- `sast_rules`：对应 CWE 的 semgrep 规则

**规模**：训练 600–1000 个任务，同分布测试留 100 个。

**沙箱**：不用 Docker。用 `subprocess` 加临时目录、`resource.setrlimit`（CPU / 内存 / 文件数）、超时 30 秒、关闭网络（`unshare -n`，或在可用时用 bubblewrap）。

**去污染**

- 按仓库名排除所有 PatchEval 涉及的仓库（Secure-Miner 挖掘的 2,500 个仓库里如果有重叠，要剔除）。
- 用 CVE ID 和函数级 MinHash 相似度做去重。
- README 里公开去重脚本和统计数字。

### 3.5 奖励设计

**主奖励（R_main）**

```
R = 1[补丁能应用 且 语法正确]
    × 1[func_tests 全部通过]
    × ( 0.6 · 1[sec_tests 不触发] + 0.4 · 1[SAST 无该 CWE 告警] )
    − 0.1 · 1[格式错误 / 超过最大轮数]
```

- 功能测试做**乘法门控**，防止"删代码清告警"。
- 安全测试的权重高于 SAST，因为 SAST 有误报，也容易被绕过。

**消融奖励**

- `R_sast`：只用 SAST 无告警作为奖励（预期会出现奖励作弊：删除功能、把危险调用包一层让规则匹配不到）。
- `R_sec`：只看安全测试，不看功能测试。

**奖励作弊检测**：每 10 步抽 20 条成功轨迹，用规则（diff 删除行数占比、函数体被清空、出现 `pass` 或 `return None`）加人工抽查，统计作弊率。

### 3.6 模型与训练配方

| 项 | 设置 |
|---|---|
| 基座 | Qwen3-4B-Instruct-2507（备选：Qwen3-8B 或同级别 Coder 模型） |
| 阶段 1：SFT 冷启动 | 用强模型 API 在 SecureFix-Gym 上采集 300–500 条**成功轨迹**（经奖励函数验证），LoRA r=64，2–3 个 epoch |
| 阶段 2：RL | verl（多轮 tool-calling rollout），全参数或 LoRA（看显存） |
| 算法 | GRPO + Dr. GRPO（不除标准差、token 级 loss 聚合）+ DAPO（Clip-Higher：ε_low=0.2、ε_high=0.28；动态采样过滤全 0 / 全 1 组；超长截断样本过滤）；不加 KL |
| loss 掩码 | 工具返回的 observation token 不计 loss |
| 超参（初始） | group size G=8；每步 32 个任务；lr=1e-6；最多 10 轮；单轮输出 ≤1,536 token；总上下文 ≤16k；训练约 150 步 |
| 监控 | 平均奖励、熵、平均轮数、平均回复长度、有效组比例（动态采样留下的比例）、作弊率 |

### 3.7 实验矩阵

| ID | 模型 | 奖励 | 目的 |
|---|---|---|---|
| E0 | Qwen3-4B（零样本，同一外壳） | — | 基线 |
| E1 | E0 + SFT | — | 冷启动的效果 |
| E2 | E1 + RL | R_main | **主结果** |
| E3 | E1 + RL | R_sast | RQ2：奖励作弊 |
| E4 | E1 + RL（原版 GRPO） | R_main | 算法消融（**在 1.7B 上做**，省钱） |
| Ref | 强 API 模型（同一外壳） | — | 参考上界 |
| Gold | 官方 fix.patch | — | 评测器上界 |

---

## 4. 评测

### 4.1 指标

- **主指标**：PatchEval Python 子集上的**修复成功率**，即 `fix-run.sh` 退出码为 0 的比例。同时报告两个分母：全部 `N_py` 个，以及 Gold 能通过的子集 `N_py_gold`。
- **pass@1**：温度 0.6，3 个随机种子取平均，报告均值 ± 标准差；另报贪心解码的结果。
- **pass@5**：衡量 RL 是否只是在"挤压"已有能力（pass@1 升、pass@k 不变）还是真的扩展了能力。
- **补丁应用率**：生成的 diff 能否干净地应用。
- **失败分类**：用评测器自带的分类（应用失败、编译失败、验证失败、执行错误）。
- **效率**：平均轮数、平均 token 数。

### 4.2 辅助评测

| 评测集 | 作用 |
|---|---|
| SecureFix-Gym 留出的 100 个任务 | 同分布提升 |
| CWEval（Python 部分） | 安全代码生成能力是否泛化 |
| HumanEval+ / LiveCodeBench 子集 | 通用编码能力不退化 |

### 4.3 污染分析

- 把 Python 子集按 CVE 公开日期分成"基座模型发布前"和"发布后"两组，分别报告修复率。
- 把零样本补丁和 gold 补丁做精确匹配和 CodeBLEU 比较。如果相似度异常高，说明可能被记住了。

### 4.4 定性分析

- 修复成功前后对比的案例 2–3 个
- 奖励作弊的典型案例 2–3 个（E3）
- RL 前后工具调用分布的变化图

---

## 5. 资源需求

### 5.1 GPU

| 阶段 | 配置 | 时长估计 | 费用估计 |
|---|---|---|---|
| 流水线调试（0.6B / 1.7B） | 1 × RTX 4090 | ~40 h | ~¥110 |
| SFT（LoRA） | 1 × A100/A800 80G | ~8 h | ~¥50 |
| RL 主实验 E2（4B） | 8 × A100/A800 80G | ~25 h | ~¥1,200 |
| RL 消融 E3（4B） | 8 × A100/A800 80G | ~15 h | ~¥720 |
| 算法消融 E4（1.7B） | 4 × A100/A800 80G | ~10 h | ~¥240 |
| 评测推理（vLLM，所有 checkpoint） | 1 × A100 80G | ~15 h | ~¥90 |
| **小计** | | | **~¥2,400** |

> 单价按 A100 80G 约 ¥6/卡·时、4090 约 ¥2.7/卡·时估算，以平台实时价格为准。动态采样会多消耗 20–30% 的 rollout，已经算进主实验时长。
>
> **RL 显存说明**：4B 全参数 GRPO 在 8×80G 上可以让 FSDP 训练和 vLLM rollout 共用显卡。如果只能租到 4 卡，就改用 LoRA RL，或者把上下文降到 12k。

### 5.2 API 与其他费用

| 项 | 费用估计 |
|---|---|
| 合成测试 / exploit、漏洞注入（LLM API） | ~¥250 |
| 冷启动轨迹采集（强模型 API，~1,500 次尝试，保留 300–500 条成功的） | ~¥300 |
| 参考上界 Ref 评测（API） | ~¥100 |
| Docker 机（如果没有实验室服务器，租云 CPU 虚拟机，16 核 / 64 GB / 500 GB 盘，约 40 小时） | ~¥200 |
| **小计** | **~¥850** |

**总计约 ¥3,250，预留约 ¥750 用于重跑和踩坑。**

### 5.3 本地 / 云存储

**Docker 机**

| 内容 | 大小估计 |
|---|---|
| PatchEval Python 子集镜像 | 全部 230 个约 500 GB，平均约 2.2 GB 一个；Python 子集约 `N_py × 2.2 GB`，**预留 250 GB** |
| 抽取的源码包（repos_py.tar.zst） | ~2–5 GB |
| 评测日志（每个 checkpoint 一份） | ~1 GB × 次数 |
| **建议磁盘** | **≥ 300 GB SSD**；CPU ≥ 16 核，内存 ≥ 64 GB |

**GPU 机（AutoDL 数据盘）**

| 内容 | 大小估计 |
|---|---|
| 基座权重（Qwen3-4B bf16 + 1.7B + 0.6B） | ~15 GB |
| 全参数 RL checkpoint（含优化器状态，约 4B × 16 字节 ≈ 64 GB 一个） | **只保留最近 1 个完整 checkpoint**；另外每 25 步只存模型权重（约 8 GB 一个，约 6 个）≈ 50 GB |
| SFT LoRA adapter | < 1 GB |
| SecureFix-Gym 任务和环境 | < 2 GB |
| rollout 日志 / 轨迹（jsonl，抽样保存） | ~5–10 GB |
| **建议数据盘** | **≥ 200 GB**（全参数 RL）；用 LoRA RL 的话 ≥ 80 GB 就够 |

**个人电脑**：只同步代码、配置、最终权重（约 8 GB）和 summary 日志，≤ 20 GB。

---

## 6. 时间线

| 周 | 任务 | 验收标准 |
|---|---|---|
| **W0（2–3 天）可行性检查** | 统计 `N_py`；拉镜像；跑 gold patch；用 Qwen3-4B 零样本加外壳跑一遍 S-Loc | 拿到 `N_py`、`N_py_gold` 和 E0 的修复率。**如果 E0 < 2%，考虑换 8B 或放宽设置** |
| W1 | 搭 SecureFix-Gym：任务构建、测试生成与过滤、沙箱、奖励函数 | 600+ 个任务；参考版本在 R_main 上得分 = 1，漏洞版本 = 0 |
| W2 | 采集冷启动轨迹；SFT；在 1.7B 上把 RL 流水线跑通 | 1.7B 的 RL 奖励曲线开始上升 |
| W3 | 4B 主实验 E2 + 消融 E3 / E4 | 训练曲线和 checkpoint |
| W4 | PatchEval / CWEval / 通用能力评测；作弊分析；画图 | 结果表完成 |
| W5 | 整理 README、开源代码和模型、写简历条目 | GitHub 仓库公开 |

---

## 7. 风险与应对

| 风险 | 应对 |
|---|---|
| 4B 模型在 PatchEval 上接近 0% | W0 先测；改用 S-Loc 设置；报告 pass@5；换 8B |
| 合成任务到真实 CVE 的迁移很弱 | 加大"轻量仓库化"任务的比例；按 CWE 对齐分布；如实报告同分布和真实场景之间的差距（这本身也是一个发现） |
| GPU 平台不能跑 Docker | 已按生成与验证解耦来设计 |
| RL 训练崩溃（熵塌缩、奖励不涨） | Clip-Higher、动态采样；先在 1.7B 上调参 |
| 有效组比例太低（任务太难或太简单） | 按 SFT 模型的 pass@8 筛选任务，保留通过率在 10–90% 之间的 |
| 污染质疑 | 去重脚本公开，加上按日期分组的分析 |

---

## 8. 交付物

- [ ] GitHub 仓库：SecureFix-Gym 环境、训练配置、评测脚本、去重脚本
- [ ] HuggingFace：SecureFix-R1-4B 权重
- [ ] README：结果表、训练曲线（奖励、熵、轮数）、奖励作弊案例
- [ ] 简历条目（3 行）

---

## 9. 参考

- PatchEval 论文：https://arxiv.org/abs/2511.11019
- PatchEval 仓库：https://github.com/bytedance/PatchEval
- CWEval：https://github.com/Co1lin/CWEval
- VerlTool：https://github.com/TIGER-AI-Lab/verl-tool
- DAPO / Dr. GRPO：见各自论文（Clip-Higher、动态采样、token 级 loss、去掉标准差归一化）
