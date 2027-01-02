# GatedFix-RL

使用 Qwen3.5-4B 和 M0.5 的 JSON 工具协议，比较继续监督学习和带功能约束的强化学习在 Python 修复任务上的效果。模型从原始基座开始。当前阶段是 **100 条 SFT 冷启动**。

## 从这里开始

1. [环境与协作](docs/AUTODL_ENV.md) · [双 Mac 同步](docs/GIT_SYNC.md) · [换机](docs/AUTODL_SSH.md)
2. [数据划分与评测](docs/SECCODEPLT_V2.md) · [M0.5 基座记录](docs/M05_5T_ANALYSIS.md)
3. [100 条 SFT 训练、合并与对照设计](docs/SFT_V2_100.md)
4. [500 题 RL 奖励与回放](docs/RL_V2_500.md) · [执行清单](docs/TODO.md)

## 本地检查

在仓库根目录使用带 pyarrow 的 Python 3.11+ 环境。以下检查不需要 GPU。

```bash
python3 -m unittest discover -s tests -q
python3 scripts/split_sec_v2.py
python3 scripts/train_sft.py --check-data
python3 scripts/eval_func_sec.py check
```

固定任务 ID 见 [划分清单](data/seccodeplt_v2_ids.json)。训练默认读取 100 条示范和 500 道 RL 任务。验证默认用 55 题，最终测试保留上游 164 题。PatchEval 和 CWE-bench 单独报告。实验日志、预测、权重和缓存按运行目录保存在 Git 外。
