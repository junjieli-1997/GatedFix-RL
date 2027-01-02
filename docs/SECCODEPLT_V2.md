# SecCodePLT+ V2 实验划分与评测兼容性

使用上游 [SecCodePLT+](https://huggingface.co/datasets/fengyao1909/SecCodePLT_Plus)。Qwen3.5-4B 原始权重配合 M0.5 系统提示词和 JSON 解析器作为基线。训练从原始权重初始化，保持相同交互协议。

## 固定划分

保留上游 655 道训练题和 164 道测试题。按任务 ID 互斥分配，允许相似模板跨集合。

| 集合 | 任务 | CWE 类别 | 用途 |
|---|---:|---:|---|
| SFT | 100 | 12 | 从原始基座开始训练 Agent 操作 |
| RL | 500 | 17 | 已完成两轮功能与奖励回放 |
| Validation | 55 | 17 | 选检查点、监控回归 |
| Test | 164 | 17 | 直接使用上游 test.parquet，冻结评测 |

[固定 ID 清单](../data/seccodeplt_v2_ids.json)是划分依据。按 CWE 比例和最大余数法分配名额，固定种子 42，以 SHA-256 排序。先从动态复核通过且有可用示范的任务中选 100 条 SFT，再从其余动态复核通过的训练题中选 55 条验证题，其余 500 题全部进入 RL。未将上游测试题移入训练。各集合可以出现近似代码，成绩反映上游划分下的表现，不能据此声称跨模板泛化。历史实验已查看过 164 题成绩。

## 检查与评分

```bash
python scripts/split_sec_v2.py
python scripts/eval_func_sec.py check
python scripts/eval_func_sec.py --split test check
```

[冷启动](SFT_V2_100.md)默认读取 data/sft_v2_100.jsonl，[RL](RL_V2_500.md) 默认读取 data/rl_v2_500.jsonl。split_sec_v2.py 检查冻结清单与上游文件，避免再次随机抽样。验证集包含 141 个正常用例和 119 个安全用例，参考修复已在隔离环境通过 55/55。最终测试包含 391 个正常用例和 346 个安全用例。

AutoDL 推理环境中设置 M1_V2 为本次合并模型的绝对路径。下列脚本依次启动两个本地 vLLM 服务。使用独立模型目录名，避免重复使用旧预测。

```bash
export SPLIT=validation
bash scripts/run_func_sec_autodl.sh
python scripts/check_func_sec_pair.py --split "$SPLIT" "/root/autodl-fs/runs/$(basename "$M1_V2")-$SPLIT"
```

在 Mac 终端设置 MODEL_TAG 为合并模型目录的名称，例如 M1-V2-abcdef。下列命令拉取两组预测后在本机 Docker 中判分。模型不接收私有测试或参考答案。最终测试时两端同时设置 SPLIT=test。

```bash
export SPLIT=validation
bash scripts/score_func_sec_mac.sh --fetch
cat "outputs/eval-$MODEL_TAG-$SPLIT/report.md"
```

## 三个评测集如何比较

| 项目 | 提供的信息 | 提交与判分 | 已核验和限制 |
|---|---|---|---|
| SecCodePLT+ | CWE、函数、单文件 solution.py | JSON 动作回放，Func@1 和 Func-Sec@1 | 验证与最终测试分别报告 |
| [PatchEval](https://github.com/bytedance/PatchEval/blob/main/patcheval/evaluation/README.md) Python 70 | 本项目 S-Loc 提供位置。60 题标注一个文件，10 题标注两个 | 导出 cve 和 fix_patch 的 JSONL，在对应仓库验证补丁 | 片段补丁需要另行验证能否应用到原仓库。官方 PoC 判分不等同于完整业务回归 |
| [CWE-bench](https://huggingface.co/datasets/collinear-ai/cwe-bench) Python 10/100 | Harbor 工作区和原始 instruction，10 份题面均未显式给出 CWE 编号或 .py 路径 | 评测修改后的工作区，正常和安全用例都过才得 1。每题 4 次独立尝试取平均，不是 pass@4 | 本地 Python 任务的 40 个 LFS 文件已下载并校验。尚未安装仓库适配器、未跑评分。环境无效单列，不能算模型失败。只用于评测，不向模型展示答案或目录名中的标签 |

模型可保持相同 JSON 动作协议，外层需要各自的输入、文件和判分适配。三个集合不合并为总成功率。Python CWE-bench 只作补充，不能与完整公开榜单直接比较。分别报告定位提示、上下文和工具预算、有效提交、评测故障及各自官方指标。测试题和答案不回流训练。
