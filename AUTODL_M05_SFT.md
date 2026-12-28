# AutoDL 上复测 M0.5 并试训 Qwen3.5-4B

## 1. 准备工作

本实例使用单张 RTX 6000D 和已有的 `gatedfix` 环境。项目与基座均位于 `/root/autodl-fs`。先阅读 [环境与进度记录](./docs/AUTODL_ENV.md)，再按 [TODO 第 1 节](./docs/TODO.md#1-通过-github-同步) 同步 GitHub 代码并检查数据。现有实例无需再次克隆仓库、创建虚拟环境或下载权重。

## 2. 在训练前跑一次 M0.5

原 M0 的两组结果来自 8 轮片段评测。用同一模型、同一模式和解码设置做对照。M0.5 的变化包括统一 JSON、兼容旧协议、限制歧义操作、无告警时的修复提示、重复调用和剩余轮数反馈。所有动作仍由模型选择。原协议可通过 `--profile m0` 调用。旧的 json-edit-recovery.patch 无需应用。

终端 A 激活已有的推理环境并启动服务。

```bash
conda activate gatedfix
vllm serve /root/autodl-fs/models/Qwen3.5-4B \
  --served-model-name Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 24576 --gpu-memory-utilization 0.85 \
  --reasoning-parser qwen3
```

终端 B 先测 3 题，确认服务健康后续跑至全部 70 题。数据文件在仓库内，脚本默认读取它。不要使用 `--mock` 生成实验结论。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
curl -fsS http://127.0.0.1:8000/v1/models
eval_args=(--profile m0.5 --snippet-only --no-thinking --temperature 0 \
  --max-tokens 1536 --max-turns 8 --out-dir outputs/m05_8t)
python scripts/eval_qwen35_patcheval.py "${eval_args[@]}" --limit 3
python scripts/eval_qwen35_patcheval.py "${eval_args[@]}" --resume
cat outputs/m05_8t/eval_summary.json
```

准备将来与 M1 做 5 轮对照时，再单独运行下条命令。不要直接拿 8 轮结果与 5 轮结果比较。

```bash
python scripts/eval_qwen35_patcheval.py --profile m0.5 --snippet-only \
  --no-thinking --temperature 0 --max-turns 5 --max-tokens 1536 --out-dir outputs/m05_5t
```

重点看 `total_attempted=70`、`errors=0`、`parse_errors`、`canonical_json_rate`、`recovered_calls`、`valid_submit_rate`。最后一项要求显式提交、非空补丁、目标文件和所有改动文件语法通过。M0.5 的 patches.jsonl 只保留有效提交的补丁，其他条目的补丁为空。历史 M0 的 8 轮 NoThink 有效提交为 15/70。片段评测不能证明真实修复成功，正式评测需另外做全仓库验证。

`python scripts/replay_m05.py` 仅回放历史动作，无需推理服务。回放统计见 `outputs/m05_replay/summary.json`。本次 145 个错误有 78 个可重新解析，67 个能在原始状态上编辑并通过语法检查。旧版还接受过 1 个包含多段编辑的歧义调用，新版拒绝执行。回放不会模拟提示词变化后的新选择。

## 3. 检查依赖并试训

停止终端 A 的 vLLM，释放单卡显存。按 [TODO 第 3 节](./docs/TODO.md#3-检查-gatedfix-环境并补齐依赖) 检查 PEFT，再运行 [第 4 节的 3 步试训](./docs/TODO.md#4-现在执行-3-步-lora-试训)。训练和合并时显式传入 `--model /root/autodl-fs/models/Qwen3.5-4B`，避免沿用脚本旧默认值。

分词检查应打印 170 个决策和最长长度。每个样本以历史对话和当前生成前缀为输入，历史、系统指令、用户任务和工具观察的标签均为 -100。仅当前 assistant JSON 和结束标记参与损失。这里采用 [Qwen 官方 NoThink 模板](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/chat_template.jinja) 和 [Transformers 的 Qwen3.5 模型类](https://huggingface.co/docs/transformers/model_doc/qwen3_5)。超长输入会中止，避免截断动作。

## 4. 正式 SFT 和复测

试训数据来自 SecCodePLT+ train。仅比较 test 的任务 ID 做隔离。生成时检查原始功能、参考修复后的功能、静态告警变化、隐藏扫描、反作弊、编辑回放和 git apply。功能测试使用 capability 分组，未执行 safety 分组。按本地实测，44 条候选中 9 条未通过静态筛选，1 条未通过原始功能测试，34 条入选。系统依赖变化可能影响数量。

可选重建命令为 `python -m pip install pyarrow` 和 `python scripts/build_sft_pilot.py --cwe 502 --out data/rebuilt.jsonl`。仅在隔离、无密钥的环境运行已审查过的数据，生成器会执行数据集代码。训练使用现成 JSONL 时无需执行此步骤。

正式训练另备 300–500 条多样化、通过验证的训练轨迹。覆盖不同 CWE、文件布局、工具组合及长度，补充 search 和纠错示范。先划分任务、去重、审查功能测试和参考修复。禁止使用 PatchEval、SecCodePLT+ test、sft_test 或安全测试内容作为示范。现有生成器仅支持部分 SecCodePLT+ 数据，其他来源需先转换并独立验真。训练脚本检查格式和来源标签，无法替代样本验真。另在固定 SecCodePLT+ 留出集上建立 5 轮 M0.5 的 Func-Sec@1 基线。

正式数据就绪后，执行 [TODO 第 5 节的训练和合并命令](./docs/TODO.md#5-正式-sft-和合并-m1)。梯度累积以动作决策为单位，LoRA 只覆盖文本解码器线性层，alpha 为 rank 的两倍。

合并后重新启动推理服务，把终端 A 命令里的模型目录改为训练终端打印的实际 `M1` 目录，服务名改为 `M1`。复用第 2 节的 5 轮评测命令，加 `--model M1` 并改用新目录 `outputs/m1_5t`。保留 M0.5 的提示词和解析器，比较合规率、有效提交率及独立动态验证结果。
