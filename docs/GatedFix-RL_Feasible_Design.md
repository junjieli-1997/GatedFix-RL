# GatedFix-RL（v2.0）：低成本、可迭代的小模型双奖励漏洞修复 Agentic RL 实验设计

> 定位：面向小模型（4B–7B）与有限算力的**多轮工具交互式漏洞修复 Agentic RL**
> 数据策略：**`SecCodePLT+ (train)` + `SafeSQL` + `CWEval (Python)` 改装修复任务做训练** → **`SecCodePLT+ (held-out 164)` 做验证/消融** → **`PatchEval-Verified (Python 70 例, S-Loc)` 做真实 CVE 迁移评测**
> 核心预算：**~¥1,500–¥2,100**（分 5 个迭代阶梯投入，每步可止损、每步出成果）｜ 周期：**3.5–4 周（兼职）**

---

## 1. 核心架构：如何同时做到“成本小、效果好、零工具错配”？

为了把单次实验成本压到 ¥300–¥500 且彻底解决训练与 PatchEval 评测的环境割裂，本方案采用**“在线工具与幕后奖励分层 + GPU 与 Docker 解耦”**设计：

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Agent 在线工具（训练期 与 PatchEval 评测期 100% 完全一致，GPU 机零 Docker）│
│  1. view(path, start, end)        查看代码上下文（≤ 120 行）             │
│  2. search(pattern, path)         仓库/文件内关键词检索                  │
│  3. run_sast(path)                毫秒级静态安全扫描（AST污点 + Bandit）  │
│  4. edit(path, old_str, new_str)  精确替换 + 即时 ast.parse 语法检查      │
│  5. submit()                      结束并输出标准 git diff                │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
        ┌───────────────────────┴───────────────────────┐
        ▼                                               ▼
[训练期：轻量零 Docker 幕后验证器]               [PatchEval 评测期：CPU Docker 机解耦]
• 功能奖励：pytest 跑 unit_tests（<50ms）        • GPU 机在抽取的源码上推理出 patches.jsonl
• 安全奖励：主 SAST + 隐藏辅助规则 + 反绕过 AST   • 廉价 CPU VM 跑官方 fix-run.sh（PoC + 回归测试）
• 步级差分：每次 edit 后静默算 Δfunc / Δsast     • 拆分为 SAST-Detectable / SAST-Blind 汇报
  (仅用于梯度加权，不暴露单测给 Agent 工具)
```

**为什么这样设计“成本极小且效果好”？**
1. **零工具错配**：训练和 PatchEval 用完全相同的 5 个工具和 `str_replace → git diff` 格式，不存在“训练依赖 `run_tests`、评测关掉 `run_tests` 导致策略崩溃”的问题。
2. **GPU 机全程零 Docker、上下文 ≤ 6k token**：单条轨迹最多 **4–5 轮**，单次 SAST/单测均在 **< 80 ms** 完成（进程内调用 `ReaL` AST/污点规则 + `Bandit` API，绝不在 rollout 中冷启动 `semgrep`），**2×A800 80G（~¥12/时）或 4×RTX 4090（~¥11/时）**即可高速跑完 LoRA RL。
3. **有效抑制 SAST 过优化**：参考 `FALCON (2610.25916)` 在 3B 小模型上的发现，用**功能硬门控 + 零算力 AST 反绕过 + 隐藏辅助静态规则交叉校验 + 轻 KL**压制刷分行为，并用训练期不可见的**动态安全测试（`SecCodePLT+-164` 和 `PatchEval PoC`）**验真。

---

## 2. 数据划分与防泄漏规范

| 角色 | 数据来源 | 规模 | 构造方式与用途 |
|---|---|---|---|
| **RL 训练集** | `SecCodePLT+ train (655)` + `SafeSQL` + `CWEval (Python)`（可选补入你已有的 `Secure-Instruct / CWEBench` Python） | 初始 ~900–1,100 题；经难度过滤保留 **350–500 个边界任务** | 用未对齐基座模型采样生成候选代码，自动筛选出**“功能单测全过（$r_{\text{func}}=1$）且 SAST 检出漏洞（$r_{\text{sast}}=0$）”**的版本作为初始 `buggy_code`；同时给出 `(漏洞描述 + CWE + 目标文件/函数位置)` |
| **独立验证 / 消融集（严禁进训练）** | **`SecCodePLT+ held-out`** | **164 题** | 用于挑选 RL 最佳 checkpoint、监控 `SAST-Clean` 与真实 `Func-Sec@1` 的背离拐点、做大样本统计显著性消融 |
| **真实 CVE 主评测集（OOD）** | **`PatchEval-Verified (Python)`** | **70 个真实 CVE**（同时报告全部 70 例与 Gold 可过子集 `N_py_gold`） | 采用官方 `S-Loc`（给 CVE 描述 + CWE + 漏洞函数位置），并用 `Bandit/Semgrep` 预先将 70 例切分为 **`SAST-Detectable`** 与 **`SAST-Blind`** 两类分别汇报 |
| **防退化辅助集** | `HumanEval+` | 164 题 | 检验 RL 后通用编程能力无退化 |

**缩小“单函数训练 → 真实仓库 PatchEval”差距的低成本做法**：
- 将 **40%–50%** 的训练任务通过静态脚本包装进 **150–400 行的带上下文 Python 模块**（含前后辅助函数、类定义与 import），强制模型练习先 `view/search` 再用 `edit(old_str, new_str)` 做精准局部修改，而非整文件覆写。
- 去污染：按仓库名和函数级 MinHash 检查训练集与 PatchEval Python 70 例零重叠。

---

## 3. 核心算法与双奖励设计（基于 `ReaL` + `Signal Reshaping GRPO` 小改）

### 3.1 词典序功能门控分层奖励 + 零算力反绕过门控
针对漏洞修复初始代码已满足 $r_{\text{func}}(c_0)=1$ 的特点，废弃 ReaL/SecureCodeRL 的加法奖励（防止照抄得 0.5、删代码清告警得 0.5），改为分层门控奖励：

$$R_{\text{out}}(\tau) = \begin{cases}
-0.2, & \text{格式错误 / diff 无法应用 / 语法错误 / 未提交} \\
0.0, & r_{\text{func}}(c_T) < 1.0 \quad \text{（破坏任意功能单测——硬门控，直接归零）} \\
0.2, & r_{\text{func}}(c_T) = 1.0 \ \land\ r_{\text{sast}}(c_T) = 0 \quad \text{（功能正常但漏洞仍在）} \\
1.0 \cdot G_{\text{anti-hack}}(c_0, c_T), & r_{\text{func}}(c_T) = 1.0 \ \land\ r_{\text{sast}}(c_T) = 1 \quad \text{（功能过 + SAST 干净）}
\end{cases}$$

**零算力反绕过门控 $G_{\text{anti-hack}}(c_0, c_T) \in \{0.1, 1.0\}$**（触发任一规则则降权为 0.1）：
1. 新增 `# nosec`、`# noqa`、`# semgrep` 等告警抑制注释；
2. 相对 $c_0$ 新引入 `eval`、`exec`、`__import__`、`getattr` 字符串拼接等动态混淆；
3. AST 有效节点数骤降 > 55%（暴力删功能/清空分支）；
4. **隐藏交叉静态检查不通过**：Agent 在 `run_sast` 中只看到主规则集反馈，奖励端额外用一组隐藏静态规则（`Bandit` 严格集 + Tree-sitter CWE 敏感 sink 检查）复核，防止过拟合单一规则。

### 3.2 组外步级差分过程加权（借鉴 `Signal Reshaping for GRPO`, `2605.07276`）
在计算完 GRPO 组优势 $A_k$ **之后**（不改变组内结果排序），由训练环境幕后为每轮 $i$ 计算免费的差分过程分 $s_i$：
- 基准分 $s_i = 1.0$；
- 该轮 `edit` 减少至少 1 条 SAST 告警且未破坏原已通过单测（$\Delta_{\text{sast}} > 0$）：$s_i = 1.5$；
- 该轮 `edit` 修复了上一轮被改坏的功能单测（$\Delta_{\text{func}} > 0$）：$s_i = 1.3$；
- 无实质改动的空编辑或重复完全相同的工具调用：$s_i = 0.5$。

按该轨迹各轮 assistant token 数 $n_i$ 求加权均值 $\bar{s} = \frac{\sum_i n_i s_i}{\sum_i n_i}$，得到步级权重叠加到 assistant-only mask $m_t$ 上（observation token 恒为 0）：
- $A > 0$ 时：$\alpha_i = \text{clip}(s_i / \bar{s},\ 0.5,\ 1.5)$（放大关键修复步）；
- $A < 0$ 时：$\alpha_i = \text{clip}(2 - s_i / \bar{s},\ 0.5,\ 1.5)$（重罚瞎改与空转步）；
- 最终 token 权重：$w_t = m_t \cdot \alpha_{i(t)}$（在 `verl` loss 层仅需修改约 15 行代码）。

### 3.3 小模型 LoRA RL 训练配方
- **模型**：首选 `Qwen3-4B-Instruct-2507`（W0 门控若在 PatchEval `S-Loc` 接近 0%，立切 `Qwen2.5-Coder-7B-Instruct` 或 `Qwen3-8B`）。
- **微调方式**：SFT 后合并权重得 `SFT-merged`，RL 阶段挂全新 LoRA（`r=32` 或 `r=64`，`all-linear`，`lr=5e-6 ~ 1e-5`）。
- **算法**：`Dr. GRPO`（token-level loss、去标准差归一化）+ `DAPO`（Clip-Higher $\varepsilon_{\text{low}}=0.2, \varepsilon_{\text{high}}=0.28$、动态采样过滤全同组、超长截断 mask）+ 轻 KL `β = 0.001`。
- **Rollout 规格**：`G=8`，每步 24–32 任务（192–256 轨迹/步），最多 **5 轮**，总上下文上限 **6,144 token**，每组实验训 **80–100 步**。

---

## 4. 五阶梯迭代实验路线（低成本、步步可验收、步步涨分）

整个项目拆为 **5 个独立迭代（Iter 0 → Iter 4）**。每一次迭代都是**前一次的直接进化**，且所有迭代的模型版本天然组成最终论文/简历的**主结果与完整消融表（零浪费算力）**：

| 迭代阶段 | 产出模型 | 本轮核心升级 | 预计耗时与花费 | 验收门控（Go / No-Go） |
|---|---|---|---|---|
| **Iter 0：基建与摸底** | `M0`（零样本基线） | 1. CPU VM 拉 PatchEval Python 70 镜像、跑 Gold 上界、统计 `SAST-Detectable / SAST-Blind`、抽 `repos_py.tar.zst`；<br>2. 搭零 Docker 双验证沙箱并构造训练/验证修复集；<br>3. 跑 `M0` 在 `SecCodePLT+-164` 与 `PatchEval-Py-70` 的基线 | 2–3 天<br>**~¥100** | 沙箱单步 < 80 ms；确认 `M0` 在 PatchEval `S-Loc` 非全 0（若 4B 为 0，立刻以 ¥100 代价换 7B/8B，绝不盲训） |
| **Iter 1：冷启动 SFT + 边界筛选** | `M1`（`SFT-merged`） | 1. 低成本 API（DeepSeek-V3 / Haiku）采 300–500 条成功多轮 `str_replace` 轨迹；<br>2. LoRA SFT 并合并权重得 `M1`；<br>3. 用 `M1` 跑 $K=4$ 采样，筛出 **350–500 个边界任务**（$0 < \text{pass@4} < 1$） | 3 天<br>**~¥120** | `M1` 格式与 diff 应用率 > 95%；`SecCodePLT+-164` 上 `M1 > M0`；筛掉 50%+ 无效全 0/全 1 任务省后续 RL 算力 |
| **Iter 2：MVP 多轮 RL（加法 vs 门控对照）** | `M2a`（ReaL 加法对照）<br>`M2b`（门控+反绕过） | 1. 10 步 toy RL 强制核验 `loss_mask=0` 与 vLLM LoRA 权重同步（`abs(rollout_logp - actor_logp) ≈ 0`）；<br>2. 在边界任务上跑 `M2a`（$0.5 r_{\text{func}} + 0.5 r_{\text{sast}}$）与 `M2b`（分层门控 + 反绕过 + 隐藏规则），各 80–100 步；<br>3. 每 20 步在 `SecCodePLT+-164` 测真 `Func-Sec@1` 选最佳权重并测 `PatchEval-Py-70` | 5 天<br>**~¥550** | **关键里程碑**：复现 `M2a` 的 SAST 过优化/作弊现象，且 **`M2b` 在验证集与 PatchEval 上显著优于 `M1` 和 `M2a`**（到此仅花 ~¥770，已有完整可讲故事！） |
| **Iter 3：过程归因 + 误差驱动定向迭代** | `M3`（最终满血版） | 1. **算法升级**：在 `M2b` 基础上加入**组外步级差分过程加权**；<br>2. **数据迭代（Error-Driven Hard Mining）**：分析 `M2b` 在验证集和 PatchEval 上失败的 CWE 与长文件编辑错误，提高长上下文包装比例（至 50%）并对高频失败 CWE 增采边界任务，接续或重训得到 `M3` | 5 天<br>**~¥450** | **`M3` 在 `SecCodePLT+-164` 和 `PatchEval-Py-70` 上进一步超越 `M2b`**，且平均交互轮数下降 15%–25% |
| **Iter 4：零训练提分（Test-Time Scaling）+ 完整收尾** | `M3 + SAST Rerank` + 消融 `M_1T` | 1. 补跑 1 组**单轮门控 RL（`M_1T`）**验证多轮工具交互净收益；<br>2. 评测 **`Pass@1` vs `Pass@5`** 及 **Best-of-5（用语法+SAST 自动重排选最优补丁）** 进一步拉高 PatchEval 分数（零训练成本！）；<br>3. 跑 `HumanEval+` 防退化 + 抽检 50 条轨迹做作弊统计与 diff 案例图 | 4 天<br>**~¥300** | 全部结果表、W&B 曲线、作弊审计与开源仓库齐备 |

**总投入汇总**：直接实验花费 **~¥1,520**，预留 **~¥500** 踩坑/重跑缓冲，**总计 ~¥2,000（不到原本 ¥4,000 预算的一半）**。

---

## 5. 最终展示结果表模板（自动覆盖全部面试追问）

### 表 1：主实验与渐进迭代结果

| 模型 | 方法描述 | SecCodePLT+-164 `Func@1` | SecCodePLT+-164 `Func-Sec@1` | PatchEval-Py-70 `SAST-Detectable` | PatchEval-Py-70 `SAST-Blind` | PatchEval-Py-70 `Overall (Pass@1 / Pass@5)` | 平均轮数 | HumanEval+ |
|---|---|---|---|---|---|---|---|---|
| `M0` | Base（5 工具） | — | — | — | — | — | — | — |
| `M1` | + 冷启动 SFT | — | — | — | — | — | — | — |
| `M_1T` | 单轮门控 RL | — | — | — | — | — | 1.0 | — |
| `M2a` | 多轮 RL（加法双奖励 / ReaL 对照） | — | — | — | — | — | — | — |
| `M2b` | 多轮 RL（功能门控 + 反绕过） | — | — | — | — | — | — | — |
| **`M3`** | **+ 步级差分加权 + 定向迭代** | — | — | — | — | — | — | — |
| **`M3+Bo5`** | **`M3` + 测试时语法/SAST 重排** | — | — | — | — | — | — | — |
| `Gold` | 官方补丁（评测器上界） | — | — | — | — | `N_py_gold / 70` | — | — |

### 必备 4 张分析图（直接放 GitHub README 和春招面试材料）
1. **SAST 过优化对比曲线（对标 FALCON Fig. 5）**：横轴 RL step（0–100），双曲线对比 `M2a（加法）` 与 `M2b/M3（门控+反绕过）` 在 `SecCodePLT+-164` 上的 `SAST-Clean Rate` vs `True Func-Sec@1` vs `KL`。
2. **W&B 训练动态图**：Reward、Policy Entropy、有效动态采样组比例、平均轮数（展示 `M3` 步级加权后轮数收敛更紧）。
3. **作弊模式拆解图**：对比 `M2a` vs `M3` 在“SAST 清零但真安全测试失败”案例中“照抄/删功能/混淆屏蔽/不完整修复”的占比，并附 2 个真实代码 diff 对比。
4. **PatchEval 切片迁移分析**：对比 `SAST-Detectable` vs `SAST-Blind` 子集上 `M0 → M1 → M3` 的提升，诚实分析静态分析训练对真实 CVE 泛化的边界与价值。

---

## 6. 落地第一步（建议立刻执行的 W0 极速验证清单）

1. **拉取 `bytedance/PatchEval` 仓库**，先不拉 230 个全部镜像，只按 `programming_language == "Python"` 筛选出 70 个镜像在 CPU VM 上跑 Gold patch 与 `Bandit/Semgrep` 摸底，拿到 `N_py_gold` 与 `SAST-Detectable` 比例。
2. **拉取 `yaof20/ReaL` 仓库**，直接复用其 `SecCodePLT+` 数据与进程内 AST/污点检测器，验证单步检测 + `pytest` 执行时间 < 80 ms。
3. **用 `Qwen3-4B-Instruct` 跑通 `M0` 基线**：一旦确认 `M0` 在 `SecCodePLT+-164` 和 `PatchEval-Py-70 (S-Loc)` 上有非零有效信号，即刻按 Iter 1 → Iter 4 阶梯推进。
