# 代码安全 / 代码任务上的 RL 工作清单（附公开复现包）

> 整理日期：2026-12-11 ｜ 筛选标准：arXiv 上有论文，且作者公开了代码、数据或模型（复现包）
> "受欢迎程度"主要看发表的会议，以及是否被后续工作反复引用或用作基线。GitHub star 数没有逐个核实，所以没有列出。
> 标 ⚠️ 的条目：论文声称会开源或已开源，但我没找到确切的仓库链接，使用前请自己核实。

---

## 目录

- A. 安全代码生成 + RL（和你的项目最相关）
- B. 漏洞检测 / 修复 + RL
- C. 通用代码 / SWE Agent + RL（基础设施和配方参考）
- D. 其他代码任务 + RL（单测、Verilog、CUDA）
- E. 推荐阅读顺序与可借鉴点（针对 SecureFix-R1）

---

## A. 安全代码生成 + RL

### A1. PurpCode: Reasoning for Safer Code Generation
- **发表**：NeurIPS 2025（UIUC 等；Amazon Nova AI Challenge 2025 防守方冠军队伍）
- **arXiv**：https://arxiv.org/abs/2507.19060
- **复现包**：https://github.com/purpcode-uiuc/purpcode （数据、模型、代码全部开源）
- **方法**：两个阶段。先做 Rule Learning，教模型安全编码规则；再做 RL，用多目标奖励同时优化安全性和实用性。训练数据来自内部红队测试合成的大量诱导性提示。
- **模型**：PurpCode-32B
- **可借鉴**：
  - 发现了**奖励作弊**：只用 0/1 安全奖励时，模型会学到"不写代码最安全"。修法是只有"包含代码且代码安全"才给满分，拒答只给 0.8 的部分分。
  - 奖励设计同时考虑安全、实用和过度拒答三个维度。

### A2. ReaL: Training Language Models to Generate Quality Code with Program Analysis Feedback
- **发表**：NeurIPS 2025（UCSD、Microsoft Research）
- **arXiv**：https://arxiv.org/abs/2505.22704
- **复现包**：https://github.com/yaof20/ReaL （基于 **verl**，包含代码和数据集）
- **方法**：混合奖励。静态程序分析检查安全性和可维护性，单元测试检查功能正确性，两者取平均作为奖励。不需要参考答案。
- **评测**：SecCodePLT+、SafeSQL（安全）；APPS+（可维护性）
- **可借鉴**：
  - **和你的设计最接近**（静态分析 + 测试），而且用的是 verl，可以直接参考它的 reward 函数实现。
  - 在 0.5B 规模上 SFT 略优于 RL，作者解释为 RL 需要足够强的基座模型。这可以作为你选 4B 而不是更小模型的依据。

### A3. SecCoderX: Secure Code Generation via Online RL with Vulnerability Reward Model
- **发表**：arXiv 2602.07422（2026-02，NUS 等）
- **复现包**：https://github.com/AndrewWTY/SecCoderX （奖励模型和对齐数据集已上传 HuggingFace）
- **方法**：
  1. 把漏洞检测数据集改造成"会诱发漏洞的编码任务"
  2. 训练一个以 CWE 为条件、基于推理的漏洞奖励模型
  3. 用 GRPO 做在线 RL，同时保住功能正确性
- **可借鉴**：用学习出来的奖励模型代替规则型 SAST，可以作为你奖励消融的另一个对照组。它也明确针对"安全性提升、功能性下降"的矛盾。

### A4. SecureCodeRL: Security-Aware RL for Code Generation with Partial-Credit Rewards
- **发表**：arXiv 2601.01184（2026-01，Penn State）
- **复现包**：https://github.com/SuryanshSS1011/basic-rl-feedback-workflow
- **方法**：在 APPS+ 上，结合语法正确性、测试通过率和 Bandit 无告警来给部分分。
- **说明**：规模和影响力都比较小，但代码简单，适合当入门参考。

### A5. ⚠️ 代码是否开源未确认（仅供了解）
| 工作 | arXiv | 要点 |
|---|---|---|
| SRCode / Vul2Safe：Learning to Generate Secure Code via Token-Level Rewards | 2602.23407 | 从真实漏洞构建 PrimeVul+ 修复对；用 token 级奖励代替序列级奖励 |
| FALCON：Secure Agentic Coding through Counterexample-Grounded Feedback | 2610.25916 | 用攻击者生成反例 + 执行轨迹验证作为奖励；在 Qwen2.5-Coder-3B/7B 上做 GRPO，对比 ReaL、SecCodePRM 等 6 种安全奖励；能缓解奖励过度优化 |
| Tree-like Self-Play for Secure Code LLMs (TSP) | 2606.03489 | 把优化重点放在安全关键的"决策节点"token 上 |
| GoodVibe | 2602.10778 | 安全代码生成训练方法 |

> FALCON 非常值得读：它系统对比了多种安全奖励信号的"可被钻空子"程度，和你的 RQ2（奖励作弊）直接相关。

---

## B. 漏洞检测 / 修复 + RL

### B1. R2Vul: Learning to Reason about Software Vulnerabilities with RL and Structured Reasoning Distillation
- **arXiv**：https://arxiv.org/abs/2504.04699（SMU，David Lo 组）
- **复现包**：https://github.com/martin-wey/R2Vul
- **方法**：用 RLAIF 奖励有充分依据的漏洞解释、惩罚似是而非的解释；再把结构化推理蒸馏到 1.5B 小模型。
- **数据**：构建了 18,000 条多语言（C#、JS、Java、Python、C）偏好数据集。
- **可借鉴**：小模型加 RL 在安全任务上的完整配方；偏好数据的构造方法。

### B2. VulAgentRL: Graph Is the Verifier — Agentic RL for Interprocedural Vulnerability Detection
- **arXiv**：2607.26656（2026-07，SMU，David Lo 组）
- **复现包**：⚠️ 论文声明发布了流水线、数据集和逐步轨迹，但具体仓库链接需要从论文里找
- **方法**：用代码属性图（CPG，Joern 构建）同时作为 Agent 的查询工具和奖励的验证器。奖励只认可那些引用了可被 CPG 验证的证据的判断。
- **关键发现**：**SFT 热启动是必需的**，因为 GRPO 无法学会它从来没采样到过的工具使用行为。这直接支持你方案里"先 SFT 冷启动再 RL"的设计。
- **可借鉴**：Agentic RL 在安全领域的最新范例；"可验证证据"式的奖励设计。

### B3. VulnLLM-R: Specialized Reasoning LLM with Agent Scaffold for Vulnerability Detection
- **arXiv**：https://arxiv.org/abs/2512.07533（UCSB 等）
- **复现包**：https://github.com/ucsb-mlsec/VulnLLM-R
- **方法**：专门做漏洞检测的推理模型，配合 Agent 框架做项目级检测；覆盖 Python、C/C++、Java。
- **说明**：⚠️ 训练流程以推理蒸馏为主，是否包含 RL 阶段请看论文确认。放在这里是因为它的 Agent 框架和推理数据可以参考。

### B4. ⚠️ Vul-R2: A Reasoning LLM for Automated Vulnerability Repair
- **发表**：ASE 2025（腾讯）
- **arXiv**：https://arxiv.org/abs/2510.05480
- **复现包**：未确认
- **方法**：领域推理 SFT，加上按课程学习的 RLVR（简单阶段做多选题问答，困难阶段做字符级匹配）。
- **评测**：PrimeVul（C/C++），并迁移到 SVEN。
- **说明**：奖励依赖与参考补丁的匹配，不是执行验证。这正好可以作为你"用执行验证做奖励"的对比动机。

### B5. ⚠️ VULPO: Context-Aware Vulnerability Detection via On-Policy LLM Optimization
- **arXiv**：2511.11896（UT Dallas、Microsoft）
- **方法**：构建带仓库级上下文的 ContextVul 数据集；多维度奖励（判断、定位、推理质量），按难度自适应缩放，用来缓解奖励作弊。
- **复现包**：未确认。

---

## C. 通用代码 / SWE Agent + RL（基础设施与配方参考）

### C1. SWE-RL: Advancing LLM Reasoning via RL on Open Software Evolution
- **发表**：NeurIPS 2025（Meta FAIR、UIUC）
- **arXiv**：https://arxiv.org/abs/2502.18449
- **复现包**：https://github.com/facebookresearch/swe-rl
- **方法**：在大规模 GitHub PR 数据上，用预测补丁与真实补丁的相似度作为轻量规则奖励来做 GRPO。
- **结果**：Llama3-SWE-RL-70B 在 SWE-bench Verified 上 41.0%；在多个领域外任务上也有提升，而 SFT 基线反而下降。
- **可借鉴**：不需要执行环境的奖励（基于补丁相似度），成本很低，可以作为你的一个廉价基线。

### C2. DeepSWE + rLLM（Agentica × Together AI）
- **博客**：https://together.ai/blog/deepswe
- **复现包**：https://github.com/agentica-project/rllm （已迁移到 rllm-org/rllm）
  - 数据集、代码、训练脚本、W&B 训练日志、评测日志全部开源
- **方法**：从 Qwen3-32B 出发，**纯 RL**（不做 SFT），在 R2E-Gym 的 4.5K 个任务上训练。
- **结果**：SWE-bench Verified Pass@1 42.2%，加上测试时扩展后 59%。
- **可借鉴**：多轮 Agentic RL 训练的完整参考实现；所有消融实验的日志都公开。

### C3. SkyRL / SkyRL-Agent（Berkeley NovaSky × Anyscale）
- **arXiv**：SkyRL-Agent 2511.16108
- **复现包**：https://github.com/NovaSky-AI/SkyRL （skyrl-train、skyrl-gym、skyrl-agent）
- **结果**：
  - SkyRL-v0 只用约 300 个训练样本，7B Agent 在 SWE-bench Verified 上从 11.0% 升到 14.6%
  - SA-SWE-32B 纯 RL 训练，还能泛化到 Terminal-Bench、WebArena 等任务
- **可借鉴**：skyrl-gym 的 Gymnasium 风格环境接口很适合自定义安全修复环境；小数据 RL 的经验。

### C4. DeepCoder-14B-Preview（Agentica × Together AI）
- **复现包**：rLLM 仓库，MIT 协议（权重、代码、数据集、训练日志）
- **方法**：在 24K 个可验证编程题上做 GRPO，加入 DAPO 的若干技巧（超长过滤等），上下文逐步从 16K 扩到 32K。
- **可借鉴**：**GRPO + DAPO 技巧组合**在代码领域的实际配方；结果奖励只在全部测试通过时给分，避免部分奖励被钻空子。

### C5. VerlTool：Agentic RL with Tool Use 框架
- **arXiv**：https://arxiv.org/abs/2509.01055（TIGER-AI-Lab）
- **复现包**：https://github.com/TIGER-AI-Lab/verl-tool
- **说明**：基于 verl，把 RL 训练流程和工具执行解耦；加新工具只需要写轻量的 Python 定义。**这是你项目的候选训练框架之一。**

---

## D. 其他代码任务 + RL

### D1. CURE: Co-Evolving LLM Coder and Unit Tester via RL
- **发表**：NeurIPS 2025（芝加哥大学、普林斯顿、字节 Seed）
- **arXiv**：https://arxiv.org/abs/2506.03136
- **复现包**：https://github.com/Gen-Verse/CURE （模型：ReasonFlux-Coder 系列）
- **方法**：写代码的模型和写测试的模型一起用 RL 训练，不需要标准答案代码，测试生成器直接从写代码模型的错误中学习。
- **可借鉴**：你的环境需要合成功能测试和安全测试，CURE 的"测试质量奖励"思路可以借来过滤或生成 exploit 测试。

### D2. UTRL: Learning to Generate Unit Test via Adversarial RL
- **发表**：ICLR 2026（KAIST、Microsoft Research）
- **arXiv**：https://arxiv.org/abs/2508.21107
- **复现包**：https://github.com/dgjun32/UTRL ｜ 项目页 https://dgjun32.github.io/UTRL
- **结果**：用 UTRL 训练的 Qwen3-4B，生成单测的质量超过 GPT-4.1 和 GPT-4o。
- **可借鉴**：对抗式 RL 的思路可以迁移到"攻击者（exploit 生成）vs 修复者"的安全场景，是一个可能的扩展方向。

### D3. CodeV-R1: Reasoning-Enhanced Verilog Generation
- **发表**：NeurIPS 2025（中科院计算所）
- **arXiv**：https://arxiv.org/abs/2505.24183
- **复现包**：https://iprc-dip.github.io/CodeV-R1 （模型、训练代码、数据集）
- **结果**：CodeV-R1-7B 在 VerilogEval v2 上 pass@1 68.6%，在 RTLLM v1.1 上 72.9%。
- **可借鉴**：在缺少验证环境的领域，"自动生成测试平台 + 往返数据合成"的套路，和你自建 SecureFix-Gym 的思路相通。

### D4. CUDA-L1: Improving CUDA Optimization via Contrastive RL
- **arXiv**：https://arxiv.org/abs/2507.14111（DeepReinforce）
- **复现包**：https://github.com/deepreinforce-ai/CUDA-L1
- **结果**：在 A100 上训练，KernelBench 250 个任务平均加速 3.12 倍。
- **可借鉴**：论文专门讨论了 RL 训练 CUDA 时的奖励作弊方式和应对办法。

### D5. ⚠️ Kevin: Multi-Turn RL for Generating CUDA Kernels
- **arXiv**：https://arxiv.org/abs/2507.11948（Cognition 等）
- **复现包**：未确认
- **结果**：基于 QwQ-32B，正确率从 56% 升到 82%，平均加速从 0.53 倍升到 1.10 倍。
- **可借鉴**：多轮 RL 里跨轮次的奖励分配问题；它是讲"多轮修复式 RL"的经典例子。

---

## E. 推荐阅读顺序与可借鉴点（针对 SecureFix-R1）

| 优先级 | 工作 | 读它是为了 |
|---|---|---|
| ⭐⭐⭐ | **ReaL** (A2) | 直接参考 verl 上 SAST + 单测混合奖励的实现 |
| ⭐⭐⭐ | **PurpCode** (A1) | 奖励作弊案例（不写代码最安全）和部分奖励设计；NeurIPS 级别的完整开源配方 |
| ⭐⭐⭐ | **VulAgentRL** (B2) | 安全领域的 Agentic RL；"SFT 热启动是必需的"这一结论可以引用 |
| ⭐⭐ | **FALCON** (A5) | 多种安全奖励信号的对比，以及奖励过度优化，对应你的 RQ2 |
| ⭐⭐ | **SecCoderX** (A3) | 学习型漏洞奖励模型，可以作为奖励消融的对照 |
| ⭐⭐ | **DeepSWE / rLLM** (C2)、**SkyRL** (C3) | 多轮 Agent RL 的工程参考，训练日志可以对照 |
| ⭐⭐ | **DeepCoder** (C4) | GRPO + DAPO 技巧在代码上的具体超参 |
| ⭐ | **R2Vul** (B1)、**CURE** (D1)、**UTRL** (D2) | 偏好数据构造、测试生成（用于合成环境） |
| ⭐ | **SWE-RL** (C1) | 基于补丁相似度的奖励，可以作为廉价基线 |

### 你的项目可以怎么定位（related work 一句话）

> 已有的安全代码 RL 工作（PurpCode、ReaL、SecCoderX、SRCode）集中在**单轮代码生成**，奖励来自 SAST、学习型奖励模型或测试；漏洞修复方向的 RL（Vul-R2）依赖与参考补丁的匹配；Agentic 安全 RL（VulAgentRL）目前只做检测。**SecureFix-R1 把多轮工具调用 Agent RL 和执行验证（PoC + 功能测试）结合起来，用于真实 CVE 修复（PatchEval），并系统分析了不同安全奖励下的作弊行为。**

---

## 附：检索时没纳入的工作

- **AgenticRepair**（2607.29422）：SEC-bench 上通过率 88.7%，开源了 https://github.com/agentic-ai-sec/agenticrepair ，但它是**上下文工程方法，不涉及 RL**，可以作为强 Agent 基线参考。
- **Signal Reshaping for GRPO in Weak-Feedback Agentic Code Repair**（2605.07276）：主题高度相关（弱反馈下的 GRPO 修复），但复现包未确认，建议去看一下。
- 只用 SFT 或 DPO、没有在线 RL 的安全代码工作（如 SafeCoder、ProSec 等）没有收录。
