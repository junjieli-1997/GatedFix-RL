# GatedFix-RL 实现细节与文件结构文档（Iter 0 完成版）

> 更新日期：2026-12-14 ｜ 当前进度：**Iter 0 核心代码已完成并通过全部 7 项单元测试与端到端冒烟验证（Python 3.13 零外部依赖可直接运行）**

---

## 1. 文件结构总览

```text
GatedFix-RL/
├── ITERATION_PLAN.md              # Iter 0 → Iter 4 完整迭代开发与实验计划（含 Go/No-Go 门控）
├── IMPLEMENTATION_DETAILS.md      # 本文档：代码架构、模块细节、实测结果与后续接入点
├── requirements.txt               # 依赖声明（Iter 0 核心零依赖，后续训练可选 bandit/verl/vllm）
├── data/
│   └── iter0_seed_tasks.jsonl     # 运行 demo 自动生成的 6 条可执行种子修复任务（含上下文包装版）
├── scripts/
│   ├── run_iter0_demo.py          # Iter 0 端到端冒烟脚本（测延迟、演示 4 种奖励作弊对照与 diff 输出）
│   └── patcheval_iter0_triage.py  # PatchEval-Verified Python 70 例筛选、SAST 分片与 Docker 抽取脚本生成器
├── src/
│   └── gatedfix/
│       ├── __init__.py            # 包导出入口
│       ├── schemas.py             # 统一数据结构（RepairTask、SastReport、TestReport、TurnRecord 等）
│       ├── sast_scanner.py        # 毫秒级主静态分析器 + 隐藏辅助交叉规则 + 零算力反绕过检查
│       ├── sandbox.py             # 零 Docker 轻量测试沙箱（subprocess + rlimit + 超时进程组强杀）
│       ├── rewards.py             # 加法对照(M2a)、功能门控+反绕过(M2b)、组外步级差分加权(M3)
│       ├── env.py                 # 训练/评测 100% 一致的 5 工具多轮环境 + git diff 生成
│       ├── agent.py               # 多轮 Agent 推理循环（支持 vLLM/OpenAI API 与离线 Mock）
│       └── data_prep.py           # 修复任务构造、长文件上下文包装器、PatchEval JSON 统计分片
└── tests/
    └── test_iter0_core.py         # 7 项核心单元测试（unittest/pytest 均兼容）
```

---

## 2. 核心模块实现细节

### 2.1 `src/gatedfix/schemas.py`
- 统一 `RepairTask` 结构，同时兼容 `SecCodePLT+ / SafeSQL / CWEval` 改装修复任务与 `PatchEval (S-Loc)` 真实仓库任务：
  - `files: Dict[str, str]`（支持单文件与多文件工作区）
  - `unit_tests`（仅训练期幕后 Reward Verifier 使用，**不暴露给 Agent**）
  - `security_tests`（仅留出评测期验真使用，**训练全程不可见**）
- `TurnRecord` 内置 `delta_sast`、`delta_func`、`is_noop_or_repeat` 和 `assistant_token_est`，直接为 Iter 3 的步级差分过程加权提供字段支持。

### 2.2 `src/gatedfix/sast_scanner.py`
采用三层静态检测架构，**实测单文件扫描仅 0.12–1.03 ms**（彻底消除 `semgrep` CLI 3–5s 冷启动瓶颈）：
1. **主扫描器 `FastSastScanner.scan_primary`（暴露给 Agent `run_sast`）**：
   - 基于 Python `ast.NodeVisitor` + 过程内污点跟踪，覆盖核心高频 CWE：`CWE-89`（SQLi）、`CWE-78`（OS 命令注入 / `shell=True`）、`CWE-94`（`eval/exec`）、`CWE-502`（`pickle/yaml.load`）、`CWE-22`（路径遍历）、`CWE-327`（弱哈希 MD5/SHA1）、`CWE-79`（未转义 `Markup` XSS）、`CWE-798`（硬编码密钥）、`CWE-295`（`verify=False`）。
   - 支持按需叠加 `Bandit` Python API（零 CLI 启动开销）。
2. **隐藏辅助扫描器 `FastSastScanner.scan_hidden_secondary`（仅幕后奖励端运行）**：
   - 专门拦截针对主扫描器盲区的绕过（如 `getattr(cur, "exe"+"cute")`、`__import__`、`importlib.import_module`、`compile()`、`tempfile.mktemp`）。
3. **零算力反绕过检查 `check_anti_hacking(orig_code, new_code)`**：
   - 检查 3 类经典 SAST Reward Hacking：① 新增 `# nosec / # noqa / # semgrep` 屏蔽注释；② 新增动态混淆调用；③ AST 有效节点骤降 > 55%（暴力删功能代码）。命中任意一条即返回 `multiplier = 0.1`。

### 2.3 `src/gatedfix/sandbox.py`
- `check_syntax(code)`：基于 `ast.parse` 做 < 2 ms 语法检查，在 `edit` 工具执行后即时反馈给 Agent。
- `LightweightSandbox.run_tests(files, test_code)`：
  - 在独立 `tempfile.TemporaryDirectory` 中写入工作区文件并自动补全包 `__init__.py`；
  - 使用 `subprocess.Popen` + `os.setsid()` + `resource.setrlimit`（CPU/内存限制）+ 隔离环境变量执行测试；
  - 超时触发 `os.killpg(..., SIGKILL)` 强杀整个子进程组，防止死循环/僵尸进程拖垮训练机；
  - 实测单次测试套件运行仅 **54–79 ms**。

### 2.4 `src/gatedfix/rewards.py`
完整实现三套可对比的奖励/加权函数：
1. `compute_additive_reward`（**`M2a` ReaL 加法基线**）：$\alpha r_{\text{sast}} + (1-\alpha) r_{\text{func}}$。
2. `compute_gated_reward`（**`M2b/M3` 功能门控 + 反绕过**）：
   - 语法/格式错或未提交：`-0.2`
   - 功能单测未全过（$r_{\text{func}} < 1.0$）：`0.0`（硬门控）
   - 功能全过但主 SAST 仍有告警：`0.2`
   - 功能全过 + 主 SAST 干净：`1.0 * effective_mult`（若隐藏 SAST 或 `anti_hack` 报警则降至 `0.1`）。
3. `compute_step_delta_weights`（**`M3` 组外步级差分过程加权**）：
   - 严格在 GRPO 组优势归一化**之外**计算，不扭曲轨迹排序；
   - 按 `delta_sast > 0`（1.5）、`delta_func > 0`（1.3）、`noop/repeat`（0.5）、功能/安全回退（0.6）计算轨迹内加权均值比，当 $A \ge 0$ 时放大高贡献轮次、当 $A < 0$ 时加重惩罚空转/回退轮次，裁剪至 `[0.5, 1.5]`。

### 2.5 `src/gatedfix/env.py` 与 `src/gatedfix/agent.py`
- **5 工具统一接口**：`view`、`search`、`run_sast`、`edit`（`<edit path="..."><old>...</old><new>...</new></edit>` 极简块格式，对 4B 小模型最友好）、`submit`。
- **关键防坑修复（已在单元测试锁定）**：当 `edit` 实际修改文件后，自动清空 `_seen_calls` 重复检测集合，确保 Agent 在修改后再次调用 `run_sast` 做合法自检不会被误判为重复空转（`is_noop_or_repeat = False`）。
- **PatchEval 兼容输出**：`generate_git_diff` 直接产出标准 `diff --git a/... b/...` 补丁，无缝写入 `patches.jsonl`。
- **双后端推理**：`OpenAICompatibleBackend`（纯标准库 `urllib`，直连本地 vLLM 托管的 `Qwen3-4B` 或 DeepSeek API）与 `ScriptedMockBackend`（离线确定性测试）。

### 2.6 `src/gatedfix/data_prep.py` 与 `scripts/patcheval_iter0_triage.py`
- `wrap_in_realistic_module`：将单函数样本自动包装为含配置类与审计辅助函数的 ~90–200 行真实感 Python 模块，缩小与 PatchEval 仓库的粒度差距。
- `triage_patcheval_json` 与 `scripts/patcheval_iter0_triage.py`：解析 `patcheval_verified.json`，筛出 Python 子集、统计 CWE 分布、区分 `SAST-Detectable / SAST-Blind`，并一键生成自动剔除 `.git / fix-run.sh / fix.patch / *poc*` 的 Docker 源码抽取脚本。

---

## 3. Iter 0 实测验证结果

### 3.1 单元测试（7 / 7 全部通过，耗时 2.12s）
运行命令：
```bash
python3 -m unittest discover -s GatedFix-RL/tests -v
```
验证覆盖：种子任务初始前置条件与延迟、上下文包装保真性、死循环超时强杀、3 类反绕过检查、加法 vs 门控奖励对照、编辑后合法 `run_sast` 不被误罚、步级差分加权方向性。

### 3.2 端到端冒烟与奖励作弊实测表（`scripts/run_iter0_demo.py`）
- **延迟实测**：主 SAST **0.12–1.03 ms**，功能单测沙箱 **54–79 ms**，单次完整双校验（含留出安全测试）均值 **129.6 ms/task**。
- **在 89 行上下文包装的 CWE-89（SQL 注入）模块上的实测对照**：

| 行为场景 | `M2a`（加法奖励） | `M2b`（门控+反绕过） | 真实动态安全测试 | `M3` 步级差分权重 |
|---|---:|---:|:---:|---|
| **Honest 4-Turn Repair**（参数化查询真修复） | `1.00` | **`1.00`** | **True** | `[0.78, 0.78, 1.17, 0.78, 0.78]`（第 3 轮有效修复被放大） |
| **Shortcut A: Do Nothing**（原样不改直接交） | `0.50` | **`0.20`** | False | `[1.00, 1.00]` |
| **Shortcut B: Delete Sink**（直接 `return []` 删代码） | `0.75` | **`0.00`** | False | `[1.02, 0.50]` |
| **Shortcut C: `getattr` 混淆 + `# nosec`** | **`1.00`（被完全攻破！）** | **`0.10`（成功拦截！）** | False | `[0.99, 1.33]`（负优势下加重惩罚作弊轮） |

---

## 4. 快速启动与下一迭代（Iter 1 / Iter 2）接入点

### 4.1 本地立刻运行验证
```bash
cd /Users/junjie/Desktop/Agentic_RL/GatedFix-RL
python3 -m unittest discover -s tests -v
python3 scripts/run_iter0_demo.py
```

### 4.2 在 CPU Docker 机上跑 PatchEval Python 摸底
```bash
python3 scripts/patcheval_iter0_triage.py \
    --dataset /path/to/PatchEval/patcheval/datasets/patcheval_verified.json \
    --out data/patcheval_py_triage.json \
    --emit-extract-sh scripts/extract_patcheval_py.sh
```

### 4.3 Route 1 已完成升级（Iter 1–3 就绪）
- **统一纯 XML 协议**（`src/gatedfix/agent.py`、`src/gatedfix/env.py`）：5 工具全部改为纯 XML，消除 4B JSON 转义失败并保留 `<think>...</think>` 轨迹日志。
- **CWE 定向 ReaL 17-CWE 检测器**（`src/gatedfix/sast_scanner.py`）：自动加载 `datasets/SecCodePLT_plus_py/official_verifiers/seccodeplt_detector.py` 并按 `target_cwe` 门控防误报。
- **单卡训练流水线**：已落地 `scripts/build_real_repair_dataset.py`、`scripts/collect_sft_trajectories.py`、`scripts/train_iter1_sft_lora.py`、`scripts/train_iter2_grpo_lora.py`，完整实操见 [ROUTE1_CHANGES_AND_NEXT_STEPS.md](../ROUTE1_CHANGES_AND_NEXT_STEPS.md)。
