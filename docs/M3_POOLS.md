# M3 动态采样与 CWE 对照

目标是比较两种采样策略的训练效率和留出集效果。两组都从相同的 M1 权重出发，共享同一份初始化结果。保留原训练器默认的 uniform 模式，直接运行时仍按外层步数存档。

## AutoDL 操作

在已同步本次代码的项目根目录执行。确认同卡没有占用大量显存的 vLLM 服务。训练直接调用 Transformers，无需启动推理服务。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
export RUN_ROOT=/root/autodl-tmp/m3-pools-v1
export M1=/root/autodl-fs/models/M1-akvaQe
export BATCH=4
nvidia-smi
python -m unittest discover -s tests -q
bash scripts/run_m3_pools.sh init
```

init 使用冻结的初始策略对训练集每题采样 4 次。默认 429 题，共 1,716 条轨迹，成本另计。只用训练侧测试及奖励，禁止传入留出集。旧日志只有组均值，164 题的 M1 评测属于留出集，两者均不能作为初始池。初始化每题原子写入一次 `$RUN_ROOT/init/m1_pools.json`，中断后用相同配置重跑 init 即可跳过已完成的题。输入文件摘要、模型路径和采样设置必须匹配。不要在原路径替换权重，换模型或数据时使用新的 RUN_ROOT。

```bash
bash scripts/run_m3_pools.sh pool
bash scripts/run_m3_pools.sh pool-cwe
bash scripts/run_m3_pools.sh compare
```

同一终端依次运行。默认每组实验最多 30 次尝试、160 个训练题组，达到 10 次更新即停。可在两组启动前统一设置 UPDATES、ATTEMPTS、GROUPS_CAP。每次尝试内按当前策略补采，凑够 2 个可训练组或抽到 16 个候选组即结束，候选题不重复。只有 1 组可用时依然更新，0 组时跳过。若训练中断，已有 LoRA 仅用于评测，不能恢复优化器；用新的训练输出目录重新开始，保留初始化结果。脚本不会自动覆盖已有训练日志。

## 调度规则

- 同题最大和最小奖励差至少为 1e-6 属于 boundary，同分满分属于 easy，其余同分属于 hard。每次按最新观测迁移。抽样权重依次为 boundary 70%、hard 20%、easy 10%。按每次抽取的概率执行，空池或本次已抽完的池移除后重新归一化。全截断组不参与更新。
- pool 在池内按 1/(1+访问次数) 选题。pool-cwe 先选 CWE，再用相同规则选题。每个 CWE 的掌握度估计为 (当前 easy 题数+1)/(当前总题数+2)，跨三个池统计。候选类别的权重为 (1−0.8×掌握度)/(1+本次已抽该类次数)。掌握度折扣最低为 0.2，仍然有机会抽到，实际抽样概率取决于池内其他候选类别。两组奖励验证都使用相同的 CWE 信息。
- BATCH 控制同题同时生成的轨迹数，最大为组大小 4。每条轨迹独立处理工具交互，按相同生成预算分批，提前结束的轨迹退出。显存不足可降至 2 或 1。旧策略和参考策略的概率只给可训练轨迹计算，全部在更新前完成。批量生成会改变随机数消耗，不能预期与串行采样逐条一致。

## 如何比较

检查两个目录中的 train_metrics.jsonl、groups.jsonl 和 run_summary.json。每个候选组都记录任务、CWE、奖励、补丁摘要、截断、提交、功能、主规则和隐藏规则结果及池迁移。update_step 只在优化器调用成功后增加。对照实验每 5 次更新保存一次 lora_update_005 等权重，结束时补存未保存的更新。零更新不产生新权重。

compare 输出全程可训练组比例、更新吞吐、活跃 token、任务和 CWE 覆盖、显存峰值。若两组实际更新数不同，优先比较双方都有的相同更新编号，再报告实际采样成本。按相同推理和 Docker 判分设置评估 164 题 Func-Sec@1、Func@1、逐题新增与退化。避免用训练奖励直接判断泛化。单个种子仅供试跑。
