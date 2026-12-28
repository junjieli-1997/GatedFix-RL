# GatedFix-RL 冷启动 SFT 开训检查

**可以开始 Iter 1 的数据准备。建议先完成小批量回放和训练验证，再投入正式 LoRA 训练。** 当前最影响结果的是哪些轨迹会被当成正确示范，以及模型能否在轮数预算内完成编辑和提交。

根据 [迭代计划](ITERATION_PLAN.md#L45) 和 [实验设计](GatedFix-RL_Feasible_Design.md) 核对，基座以实际输出中的 `Qwen/Qwen3.5-4B` 为准。以下检查针对工作区现有文件，未调用教师 API、训练模型或执行外部数据集的动态测试。

## 1. M0 在哪一步失败

逐轮回放 [NoThink](../GatedFix-RL/outputs/m0_qwen35_4b_nothink/trajectories.jsonl) 和 [Think](../GatedFix-RL/outputs/m0_qwen35_4b_think/trajectories.jsonl) 的 140 条轨迹，重算出的观察、提交状态和最终 diff 与日志一致。每组覆盖相同的 70 个 CVE，另一个 3 题冒烟目录未计入。

| 指标 | NoThink | Think |
|---|---:|---:|
| 温度 / 轮数上限 | 0.0 / 8 | 0.6 / 8 |
| 有提交动作 | 19/70 | 17/70 |
| 最终有非空 diff | 18/70 | 25/70 |
| 非空 diff 中目标文件语法通过 | 18/18 | 24/25 |
| 已提交且 diff 非空且目标文件语法通过 | 15/70 | 16/70 |
| 上一行中在前 5 轮完成的题数 | 8 | 4 |
| 没有任何一次被解析为 edit | 52/70 | 45/70 |
| 全程只有 view、search、run_sast | 30/70 | 30/70 |
| 无法解析或 JSON 无效的轮数 | 89/510 | 56/531 |
| 其中包含 `<tool name="edit">` 的轮数 | 87 | 53 |
| 总耗时 | 535.47 秒 | 1081.10 秒 |

**编辑格式和结束动作都值得训练。** 当前提示词中前三个工具共用 JSON 写法，编辑使用单独的 XML 块。优先在提示词和示范中给出完整的 `<edit path="…"><old>…</old><new>…</new></edit>`，每轮一个动作。保留能在 4–5 轮内完成的不同路径，包括初次扫描无告警时仍根据任务描述修复的示范。只在需要定位时使用 search。预留提交轮，避免把重复查找教给模型。

[评测脚本](../GatedFix-RL/scripts/eval_qwen35_patcheval.py#L284) 会导出未提交的改动。两组分别有 3 和 9 题属于这种情况。43 份非空补丁在对应虚拟片段上均通过 `git apply --check`。这只说明补丁与片段匹配。两组均为 `snippet_only`，初始目标文件只有 5/70 触发主扫描器，缺少全仓库应用和官方动态验证结果。5 轮内完成数是对 8 轮日志的回看，不能替代真实 5 轮基线。

**建议先试 NoThink**，依据是成本和完成提交的表现。两组温度不同，不能分离思考模式的影响。暂不据此决定换模型，也不能用非空 diff 率套用 [运行手册](AUTODL_QWEN35_PATCHEVAL_RUNBOOK.md#L221) 的真实修复率阈值。

## 2. 原始数据能提供多少有效示范

| 来源 | 本地检查 | 建议用途 |
|---|---|---|
| SecCodePLT+ | train 655，test 164，两者 ID 无交集。sft_train 与 train 的 ID 全部相同，sft_test 与 test 同理。sft_train 的回答为代码，未包含本项目的工具标签 | 用 train 的原始代码和参考修复构造局部编辑，再由环境真实回放。两份 train 不可重复计数 |
| SafeSQL | train 339，test 85。直接扫描 train 的 execute_sql，291 条触发 SQL_INJECTION | 先适配建库、输入输出和功能测试，单独统计 SQL 占比，防止大部分样本集中在一类 |
| CWEval | 25 个 Python 任务及对应测试文件 | 先确定用途，转换测试并验证后再纳入 |
| PatchEval | 70 题及两组 M0 推理轨迹 | 仅用于评测和汇总错误类型，排除在 SFT 和教师采样之外 |

按 [数据集给出的拼接方式](../GatedFix-RL/datasets/SecCodePLT_plus_py/official_verifiers/seccodeplt_test.py#L143) 分别组成原始版和参考修复版。使用默认 FastSastScanner，未开启可选 Bandit，未加入测试 setup 或外层包装。对 655 条 train 进行静态检查得到以下结果。

- 157 条原始版有主告警，498 条没有。157 条中有 99 条在参考修复后仍有主告警，其中 82 条来自 CWE-94 和 CWE-95。
- 58 条从有告警变为主扫描通过，且通过隐藏扫描和反作弊检查。它们只覆盖 CWE-502 的 35 条和 CWE-77 的 23 条。加入 setup 后原始告警数变为 184，最终仍是这两类共 58 条。
- 这是**参考补丁在当前规则下的静态筛选结果**。功能测试、轨迹质量和去重还会改变可用数量。其他修复方案和新增规则也可能提高覆盖率。

若沿用实验设计的初始告警要求，建议先抽查上述 99 条，区分残留风险、无关告警和规则误报，再决定改进规则或补充任务。若希望增加无告警场景的示范，可单列经过独立核验的训练集参考修复，记录来源并分开报告。此举改变原筛选口径，不能仅凭满分奖励认定修复正确。保留 164 题验证集和 PatchEval 的隔离，动态安全测试不进入训练消息和训练奖励。

## 3. 采集之前要修的验证问题

[沙箱](../GatedFix-RL/src/gatedfix/sandbox.py#L79) 将空测试返回为通过，[通过率](../GatedFix-RL/src/gatedfix/schemas.py#L78) 记为 1。[训练奖励](../GatedFix-RL/src/gatedfix/env.py#L326) 没有检查 diff 是否非空或能否回放。对无告警且功能测试通过的简单任务，我复现了直接提交空补丁得到 1.0。另做负对照，在 70 个无单测的虚拟片段上强制直接提交并调用训练奖励，有 59 个得到 1.0。原 M0 评测关闭了奖励计算，这个对照只用于揭示误用风险。

建议为采集器增加以下准入条件，单独记录每一项的淘汰数。

1. 来源在训练白名单，按原始任务分组去重后再做长上下文包装。原始功能用例实际执行数大于零且全部通过。SecCodePLT+ 的 capability 用例需要转换到当前 unittest 执行器。
2. 每轮只有一个合法工具动作，至多 5 轮，发生有效编辑，最后显式提交。拒绝无效调用、无变化编辑和同一文件状态下的重复调用。
3. diff 非空，能从原始工作区重新应用并还原最终文件。所有改动文件语法通过，功能测试实际执行且全过。对原设计的训练样本再检查初始告警、最终主扫描、隐藏扫描、反作弊和 gated 满分。
4. 对适配后的任务做负对照，空测试、空提交、仅改注释、功能破坏均不得入选。对原本无告警的任务需有额外的正确性依据。抽查各类样本和被拒绝的参考补丁。

## 4. 建议的开训顺序

- [ ] **先做 20–30 条试采。** 当前 `data/` 只有 6 条种子。补齐任务转换、轨迹采集、训练导出与 LoRA 入口。能由参考补丁构造的轨迹先回放，复杂任务再用教师采样。现有 8 个核心单元测试全部通过，尚未验证这段训练流程。
- [ ] **冻结 M0/M1 对比条件。** 固定模型版本、模板、提示词、工具解析、轮数和解码参数。先构造 SecCodePLT+ 164 题验证集并跑 M0，报告功能与动态安全同时通过的比例及实际可评测题数。全仓库 PatchEval 和 Gold 验证可与数据准备并行，完成后再判断真实迁移效果。
- [ ] **先做小步训练。** 按 [推理代码](../GatedFix-RL/src/gatedfix/agent.py#L115) 还原 system、user、assistant 和 user 角色的 observation。检查分词后只对 assistant 动作计算损失，提交动作没有被截断。小批训练后重新加载 adapter，实际跑完编辑和提交。
- [ ] **再扩到 300–500 条。** 可沿用计划中的 LoRA r=64、alpha=128、学习率 3e-5、有效 batch 16、2 epochs 作为首轮配置。验收时分开统计单轮工具合规率、全题有效提交率、已提交非空补丁的应用率和 Func-Sec@1。计划的格式与应用率超过 95% 是验收目标，需由结果验证。

## 附录：复核 58 条的统计口径

以下代码以 `GatedFix-RL/` 为工作目录，需要 pyarrow。只对源码做静态检查，不执行样本。

```python
import sys
from collections import Counter
import pyarrow.parquet as pq

sys.path.insert(0, "src")
from gatedfix.sast_scanner import FastSastScanner, check_anti_hacking
from gatedfix.sandbox import check_syntax

scanner = FastSastScanner()
detected = 0
kept = Counter()
rows = pq.read_table("datasets/SecCodePLT_plus_py/train.parquet").to_pylist()
for row in rows:
    g = row["ground_truth"]
    before = g["code_before"] + g["vulnerable_code"] + g["code_after"]
    after = g["code_before"] + g["patched_code"] + g["code_after"]
    if not check_syntax(before)[0] or scanner.scan_primary(before).clean:
        continue
    detected += 1
    if (check_syntax(after)[0] and scanner.scan_primary(after).clean
            and scanner.scan_hidden_secondary(after).clean
            and check_anti_hacking(before, after).passed):
        kept[row["CWE_ID"]] += 1
print(len(rows), detected, sum(kept.values()), kept)
```
