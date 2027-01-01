# AutoDL 环境、目录与实验进度

[首次迁移、保存镜像和新实例挂载检查](./AUTODL_STORAGE.md)

更新于 2027-01-01。写训练脚本、评测命令和实验报告前，先核对本页。路径、显卡和文末的 `pip list` 来自用户提供的 AutoDL 信息。实验进度依据本地仓库记录、Mac 本地 Docker 判分结果和用户提供的 AutoDL 终端输出。

[克隆实例与 SSH 切换](./AUTODL_SSH.md) · [下一步与 SFT 命令](./TODO.md) · [M0.5 推理操作手册](../AUTODL_M05_SFT.md)

## 换 Mac 时从这里开始

**2026-12-31 交接。** 用户确认 `scripts/run_func_sec_autodl.sh` 已结束。当前断点是取回两份预测、在另一台 Mac 上用 Docker 判分。原 Mac 的 Docker 引擎未连接成功，尚无参考修复或双模型动态分数。先按 [TODO 的关机前检查和新 Mac 续接步骤](./TODO.md)操作。通过检查后不需要重新训练、合并或推理。

| 位置 | 换机后如何取得 |
|---|---|
| GitHub 的 `main` | 克隆代码、文档、SecCodePLT+ 题集、训练数据和两组 PatchEval 片段评测结果 |
| AutoDL 的 `/root/autodl-fs/` | 基座、LoRA、合并模型、两份留出集预测和服务日志。它们位于仓库外，Git 不同步。再次连接时核对挂载和目录 |
| AutoDL 的 `/root/autodl-tmp/` | 本实例的训练和合并工作目录。日后判分只需两份预测，M1 已另存并校验到共享盘 |
| 新 Mac 的项目目录 | 自行选择路径。Docker 镜像、Python 虚拟环境、SSH 别名和判分结果需要在新机准备。两份预测可通过私有介质转交，也可在实例开机时用 SCP 下载 |

## 1. 当前实例

| 项目 | 已知信息 |
|---|---|
| 本轮容器 | `autodl-container-dzzg56jhs5-2d52b946`，变更实例后重新核对挂载和 SSH 连接信息 |
| 文件存储 | `/root/autodl-fs` → `/autodl-fs/data`，`fuse.autofs`，2026-12-31 15:30 总量 200G，已用 18G，可用 183G |
| 实例数据盘 | `/root/autodl-tmp`，XFS，总量 50G，已用 18G，可用 33G |
| GPU | 新实例 NVIDIA RTX 6000D × 1，85,651 MiB，驱动 595.71.05 |
| Conda 环境 | 新实例已列出 `/root/miniconda3/envs/gatedfix`，正式训练结束时终端已激活 `gatedfix`，版本以本次 environment.txt 为准 |
| 项目根目录 | `/root/autodl-fs/work/GatedFix-RL` |
| 基座权重目录 | `/root/autodl-fs/models/Qwen3.5-4B` |
| 推理服务名 | 基座为 `Qwen/Qwen3.5-4B`，合并模型为 `M1`，当前服务以 `/v1/models` 为准 |
| 代码同步 | GitHub 仓库 `junjieli-1997/GatedFix-RL`，分支 `main`。评测入口始于 `ca32403`，动态端口修复为 `684f31a`。交接后以两端 `git rev-parse HEAD` 为准 |
| 本次试训容器 | `autodl-container-djwyj4ty9l-6c8dd286`，Python 3.11，环境路径 `/root/miniconda3/envs/gatedfix` |
| 环境快照来源 | 容器 `autodl-container-6n4ajh571g-f8adde2e` 中的 `gatedfix` 环境。容器名可能随实例变化 |

[核对中转备份与共享盘内容](AUTODL_STORAGE.md#只读复查)后再执行下列命令。训练脚本的 `--model` 传本地模型目录，评测脚本的 `--model` 传 vLLM 服务名。基座路径沿用上表，训练与合并的输出目录要分别核对挂载点。所有仓库相对路径均从项目根目录解析。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
export MODEL=/root/autodl-fs/models/Qwen3.5-4B
pwd
git status -sb
git rev-parse --short HEAD
ls -lh "$MODEL"/config.json "$MODEL"/*.safetensors
```

## 2. 文件结构

以下按本轮已确认的路径、仓库和脚本输出约定整理。用户已报告推理完成，两个 JSON 的完整性以关机前的 `PAIR_CHECK_OK` 为准。日志文件名由启动脚本指定。标注「计划」的目录尚未确认生成。

```text
/root/autodl-fs/
├── models/
│   ├── Qwen3.5-4B/                     基座权重、配置和分词器，8.8G
│   └── M1-akvaQe/                      合并模型，8.5G，已校验
├── runs/
│   ├── sft-m1-akvaQe/                   正式训练备份
│   │   └── model/adapter/              LoRA 权重 496M 和 adapter_config.json
│   └── func-sec-164-akvaQe/            本次交接重点，位于 Git 仓库外
│       ├── m1.json                     M1 的预测，目标 164 条
│       ├── m05.json                    基座的预测，目标 164 条
│       ├── m1.vllm.log                 M1 服务日志，追加写入
│       └── m05.vllm.log                基座服务日志，追加写入
├── work/
│   └── GatedFix-RL/
│       ├── README.md
│       ├── AUTODL_M05_SFT.md           M0.5 推理服务与复测
│       ├── requirements-sft.txt         LoRA 依赖范围
│       ├── docs/
│       │   ├── AUTODL_ENV.md            当前环境快照
│       │   ├── FUNC_SEC_164.md          独立评测口径和完整命令
│       │   └── TODO.md                  当前断点与交接命令
│       ├── docker/func-sec.Dockerfile   Mac 判分镜像
│       ├── src/gatedfix/                工具协议、交互环境、验证和奖励
│       ├── scripts/
│       │   ├── run_func_sec_autodl.sh   AutoDL 依次推理 M1 和 M0.5
│       │   ├── check_func_sec_pair.py   只读校验两份预测
│       │   ├── score_func_sec_mac.sh     Mac 下载与容器判分
│       │   ├── func_sec_worker.py        容器内运行测试
│       │   ├── eval_func_sec.py          SecCodePLT+ 同题对照
│       │   ├── eval_qwen35_patcheval.py
│       │   ├── replay_m05.py
│       │   ├── build_sft_pilot.py
│       │   ├── build_sft_train.py           M0.5 参考修复轨迹生成器
│       │   ├── build_real_repair_dataset.py
│       │   ├── collect_sft_trajectories.py  Route 1 XML
│       │   ├── train_iter1_sft_lora.py      Route 1 XML
│       │   ├── train_iter2_grpo_lora.py     Route 1 XML
│       │   └── train_sft.py                 M0.5 JSON
│       ├── data/
│       │   ├── iter0_seed_tasks.jsonl   6 条玩具任务
│       │   ├── cweval_py_repair_tasks.jsonl  21 条修复任务
│       │   ├── sft_pilot_502.jsonl      34 条试训轨迹
│       │   ├── sft_train.jsonl          本地已构建 419 条轨迹
│       │   └── sft_train.report.json    类别、工具路径与淘汰统计
│       ├── datasets/                    SecCodePLT+、SafeSQL、CWEval、PatchEval
│       ├── tests/                       本地单元测试
│       └── outputs/
│           ├── m0_qwen35_4b_nothink/    M0 片段评测
│           ├── m0_qwen35_4b_think/      M0 片段评测
│           ├── m05_replay/              历史轨迹离线回放
│           ├── m05_8t/                  计划，8 轮复测
│           ├── m05_5t/                  基座五轮对照已完成 70/70 题
│           └── m1_5t/                   M1 五轮对照已完成 70/70 题
├── sft-smoke-er1G7w/                    首次试训，缺少 PEFT，未执行训练步
├── sft-smoke-NqVJ63/                    第二次试训，Hub 内核联网失败
└── sft-smoke-6VdkaO/                    第三次试训完成 3 步
    └── model/adapter/                   试训 LoRA，权重 124M

/root/autodl-tmp/                        新实例 /dev/md0，XFS，50G，剩余 33G
├── gatedfix-before-fs/                  迁移时使用的中转目录，当前是否保留待核对
├── sft-m1-akvaQe/                       已完成，正式训练日志及 adapter
└── merged-KLBDGi/M1/                    合并权重 model.safetensors，8.5G
```

[TODO](./TODO.md) 使用 `mktemp` 生成每次训练的唯一目录。记录终端打印的实际目录名。目录下的 `train.log` 保存日志，`model/run.json` 保存参数，`model/adapter/` 保存 LoRA。合并单独执行，完整模型保存在所选父目录下的 `merged-XXXXXX/M1/`，路径写入训练目录的 `merged_paths.txt`。GitHub 同步代码、文档和选定的小型数据文件，另行保留权重和训练产物。

### 新 Mac 的判分目录

以下是运行后会出现的本地文件。目录名使用下划线，AutoDL 的运行目录使用连字符。整个 `outputs/func_sec_164_akvaQe/` 已被 Git 忽略，克隆仓库不会生成它。

```text
GatedFix-RL/
├── .venv/func-sec/                      判分脚本创建的 Python 环境
└── outputs/func_sec_164_akvaQe/
    ├── m1.json                          从 AutoDL 取回
    ├── m05.json                         从 AutoDL 取回
    ├── reference.scores.json            参考修复判分进度
    ├── m1.scores.json                   两组逐题判分进度
    ├── m05.scores.json
    ├── summary.json                     数值、题号、判分镜像 ID 和配置
    └── report.md                        最终对照表
```

## 3. 关键依赖与待核实项

**2026-12-31 15:30 新实例实测。** `python -m pip check` 通过。已导入 torch 2.14.0+cu130、transformers 5.25.1、peft 0.22.0、accelerate 1.16.0、pyarrow 27.0.0。PyTorch 构建使用 CUDA 13.0，驱动显示 CUDA 13.2。Torch 识别 RTX 6000D 并报告支持 BF16。

当时 `VLLM::EngineCore` 占用 69,804 MiB，PyTorch 报告可用显存 14.42 GiB。训练前重新执行 `nvidia-smi`。若仍在做推理评测，保留服务，等评测结束后再释放显存。

| 用途 | 原试训环境版本，待在新实例复核 |
|---|---|
| PyTorch | torch 2.14.0，torchvision 0.29.2，torchaudio 2.11.1 |
| 推理 | vllm 0.35.0，triton 3.8.0，flashinfer-python 0.7.6.post1 |
| 模型与分词 | transformers 5.25.1，tokenizers 0.23.3，huggingface_hub 2.8.0 |
| 训练与权重 | peft 0.22.0，accelerate 1.16.0，safetensors 0.8.0 |
| GPU 相关 Python 包 | cuda-toolkit 13.0.3.0，nvidia-cuda-runtime 13.0.96，nvidia-cudnn-cu13 9.24.0.43 |
| 数据与接口 | numpy 2.3.5，openai 3.74.1，pip 26.2.2 |

**2026-12-31 新实例依赖变更。** 在 `gatedfix` 中通过清华镜像安装 `pyarrow==27.0.0`，已成功读取 SecCodePLT+ 的 `train.parquet` 和 `test.parquet`。下方历史 pip 清单保留原样。

**2026-12-31 10:56 新实例快照。** `conda env list` 已确认环境目录存在。`/root/autodl-tmp` 总计 50G，已用 8.9G，可用 42G，可用于正式训练和单独合并。GPU 0 当时使用 0 MiB，进程列表为空，单次利用率读数为 100%。运行 [TODO 第 5.2 节](./TODO.md#52-训练和合并) 时复查利用率、依赖和 BF16 运算。新实例的 CUDA 13.2 为驱动显示值，PyTorch 构建版本待确认。

**2026-12-30 依赖变更。** 原试训容器已通过清华镜像安装 PEFT 0.22.0，后续日志确认导入成功。安装日志显示 torch 2.14.0、transformers 5.25.1 和 kernels 0.19.3 已存在。若重建环境，见 [TODO 第 3 节](./TODO.md#3-检查-gatedfix-环境并补齐依赖)。使用现成 JSONL 和本地权重时无需重建 Parquet 数据或重新下载模型。

**2026-12-30 14:32 资源快照。** RTX 6000D 总显存 85,651 MiB，已用 69,815 MiB，其中 `VLLM::EngineCore` 占 69,804 MiB。驱动 595.71.05，`nvidia-smi` 显示 CUDA 13.2。PyTorch 编译使用的 CUDA 版本另查 `torch.version.cuda`。试训已验证 CUDA 和 BF16。

旧实例上的 `df -h /root/autodl-fs` 返回挂载点 `/`、文件系统 `overlay`、总计 30G、已用 26G、可用 4.6G。`findmnt` 已确认 `/root/autodl-fs` 位于根分区，原始模型占用 8.8G。`/root/autodl-tmp` 单独挂载为可读写 XFS 卷，使用 `df -hT /root/autodl-tmp` 单独核对容量。`/init` 的 150M 和 `/usr/bin/nvidia-smi` 的 426G 可用空间均不能代替该目录的实测值。空间允许时优先将训练输出和合并模型写入 XFS 卷。原始模型与项目路径保持不变。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
python -V
python -m pip --version
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
df -hT /root/autodl-fs /root/autodl-tmp
python - <<'PY'
import sys, torch
from importlib.metadata import PackageNotFoundError, version
print("Python", sys.executable)
print("PyTorch CUDA", torch.version.cuda, "GPU count", torch.cuda.device_count())
print("BF16", torch.cuda.is_available() and torch.cuda.is_bf16_supported())
for pkg in ("torch", "vllm", "transformers", "accelerate", "safetensors", "peft", "pyarrow"):
    try:
        print(pkg, version(pkg))
    except PackageNotFoundError:
        print(pkg, "missing")
PY
python -m pip check
```

## 4. 完成情况与证据

| 阶段 | 状态 | 核验依据或下一步 |
|---|---|---|
| 共享盘迁移 | 2026-12-31 文件已可见 | 共享盘模型目录 8.8G（权重分片 5.0G、3.8G），work 13M，成功试训目录 124M。与中转目录总量吻合，尚未收到 SHARED_COPY_OK |
| M0 片段评测 | 已有结果 | [NoThink](../outputs/m0_qwen35_4b_nothink/eval_summary.json) 和 [Think](../outputs/m0_qwen35_4b_think/eval_summary.json) 各 70 题。按提交、非空补丁、语法通过统计分别为 15 和 16 题 |
| M0.5 工程与本地验证 | 已完成 | 22 项测试通过。[离线回放](../outputs/m05_replay/summary.json) 覆盖 140 条轨迹。145 次历史解析错误中恢复 78 次，67 次编辑通过语法检查，另有 1 次旧调用被拒绝 |
| SFT 试训数据 | 本地已生成 | [34 条 CWE-502 轨迹](../data/sft_pilot_502.jsonl)，共 170 个动作，仅用于验证训练流程 |
| M0.5 五轮 PatchEval 片段评测 | 2026-12-30 已完成 70/70 | 31 题有效提交，推理异常 0，跳过 0。详见[五轮片段基线](#五轮片段基线) |
| M0.5 八轮 PatchEval 片段评测 | 待确认 | 记录 AutoDL Git 提交号及 `outputs/m05_8t/eval_summary.json`，与历史 M0 对比 |
| 试训数据和分词 | 2026-12-30 AutoDL 已通过 | 34 条轨迹，170 个动作，最长 939 tokens，低于上限 6144 |
| 3 步 LoRA 试训 | 2026-12-30 首次尝试中断 | 用户提供的日志显示 `/root/autodl-fs/sft-smoke-er1G7w` 在导入 `peft` 时失败，未加载模型权重，未执行优化步骤。随后已补装 PEFT 0.22.0 |
| 3 步 LoRA 试训 | 2026-12-30 第二次尝试中断 | `/root/autodl-fs/sft-smoke-NqVJ63` 已读取 723/723 个权重项。验证 `kernels-community/activation` 时网络不可达，未执行优化步骤。 |
| 3 步 LoRA 试训 | **2026-12-30 第三次通过** | `/root/autodl-fs/sft-smoke-6VdkaO/model/adapter/` 已保存 `adapter_config.json`（1.3K）和 `adapter_model.safetensors`（124M）。尚未验证重新加载和合并 |
| M0.5 训练数据 | 2026-12-30 本地已构建 | [419 条轨迹](../data/sft_train.jsonl)，12 个 CWE 类别、1,853 个动作。已核验参考补丁和功能测试，未用动态安全用例。[构建报告](../data/sft_train.report.json) |
| 正式数据与分词 | 2026-12-30 AutoDL 已通过 | 419 条轨迹，1,853 个动作，最长 1,380 tokens。search 78、view 419、edit 419、run_sast 518、submit 419 |
| 新实例资源 | 2026-12-31 已确认 | 已确认 gatedfix 路径、GPU 型号与本地盘容量，正式训练已完成 |
| 终端工具 | 2026-12-31 | 此前 shell 提示 `tmux: command not found`。[TODO 第 5.2 节](./TODO.md#52-训练和合并) 提供安装和 nohup 备选命令 |
| 正式 SFT | 2026-12-31 已完成 | 第 2 轮第 232 步结束，已保存 [LoRA 训练产物](#正式-sft-训练记录) |
| M1 备份与合并 | 2026-12-31 用户确认完成 | 训练目录 `/root/autodl-tmp/sft-m1-akvaQe`，本次合并目录 `/root/autodl-tmp/merged-KLBDGi/M1`，用户日志显示单文件权重 8.5G |
| M1 服务首次启动 | 2026-12-31 12:12 中断，后续推理已完成 | vLLM 0.35.0 已识别 Qwen3_5ForConditionalGeneration，加载图像处理器失败。保留[补齐处理器配置](./TODO.md#修复现有-m1-的处理器配置)步骤供旧导出目录使用 |
| M1 五轮推理 | 2026-12-31 已完成 70/70 | [M1 汇总](../outputs/m1_5t/eval_summary.json)与 317 轮回放一致。有效提交 50 题，规范 JSON 98.42%，解析拒绝 5 次。详见[五轮对照](./M1_5T_ANALYSIS.md) |
| 实验后同步 | 2026-12-31 已核对 | Mac、GitHub 和 AutoDL 对齐到 `f110e5d`。AutoDL 工作区干净，22 项测试通过。HTTPS 抓取曾卡住，切换为 SSH 后成功 |
| 共享盘权重 | 2026-12-31 已校验 | `runs/sft-m1-akvaQe/model/adapter/` 已有 496M 权重。共享盘 `/root/autodl-fs/models/M1-akvaQe/` 占用 8.5G，与合并源目录执行 `rsync -rlnci` 后无差异，用户确认 `BACKUP_OK` |
| SecCodePLT+ 划分 | 2026-12-31 ID 检查通过 | AutoDL 输出 `DATA_CHECK_OK`。原始训练集、留出集和 SFT 集分别有 655、164、419 个唯一 ID。两份训练集各自与留出集的 ID 交集均为 0。尚未检查内容近重复或测量 Func-Sec@1 |
| AutoDL 轨迹复核 | 2026-12-31 通过 | 两次回放的 `observation_mismatch_cases` 均为空。有效提交分别为 31 和 50，拒绝次数分别为 36 和 5，与 [Mac 分析](./M1_5T_ANALYSIS.md)一致 |
| GRPO 环境检查 | 2027-01-01 协议已对齐 M0.5 JSON | `train_iter2_grpo_lora.py` 已对齐 M0.5 JSON、强化功能失败惩罚并内置 `--smoke-test`；下一步在 AutoDL 执行 3 步冒烟测试记录耗时与显存峰值 |
| SecCodePLT+ 独立评测 | **2027-01-01 Docker 隔离判分已完成** | 提交 `e1c918c`，镜像 `sha256:a81857ad...`，`complete_164=true`，`provisional=false`，Reference 164/164；**M0.5**：有效提交 145/164、Func@1 68.90%（113/164）、Func-Sec@1 57.32%（94/164）；**M1**：有效提交 151/164、Func@1 71.95%（118/164）、Func-Sec@1 66.46%（109/164，**+9.15 pp**）；详见 [FUNC_SEC_164.md](./FUNC_SEC_164.md) |

### 正式 SFT 训练记录

2026-12-31，AutoDL 终端显示 `/root/autodl-tmp/sft-m1-akvaQe/train.log` 最后一步为 `epoch=2 step=232 loss=0.00696 grad_norm=0.2431`，随后打印 `Saved LoRA to /root/autodl-tmp/sft-m1-akvaQe/model/adapter`。目录中有 `adapter_config.json`（1.3K）、`adapter_model.safetensors`（496M）和 `README.md`（5.1K）。实际参数、环境及代码版本待对照该目录下的 `model/run.json`、`environment.txt` 和 `commit.txt`。

用户提供的日志覆盖第 204–232 步，共 29 步。按打印值等权计算，loss 均值为 0.00475，中位数 0.00359，范围 0.00010–0.01470。梯度范数范围 0.0061–0.3720。当前训练循环按每个动作计算损失并在累积批次中取平均。最后一个批次较短。以上只描述训练尾段。是否泛化需看 M1 复测和独立验证结果。

### 五轮片段基线

依据用户提供的 AutoDL `outputs/m05_5t/eval_summary.json`。原始 Qwen3.5-4B 使用 M0.5 协议，PatchEval Python 片段模式，NoThink，温度 0，每题最多 5 轮，每轮最多 1536 tokens。70 题共 310 轮，平均 4.43 轮，耗时 160.1 秒。

| 指标 | M0.5 |
|---|---:|
| 显式提交 | 34/70（48.57%） |
| 产生非空补丁 | 35/70（50.00%） |
| 非空补丁中目标文件语法通过 | 34/35（97.14%） |
| 有效提交 | 31/70（44.29%） |
| 标准 JSON 调用 | 274/310（88.39%） |
| 解析错误 | 36/310（11.61%） |
| 兼容恢复调用 | 0 |
| 初始静态扫描检出，最终告警清零 | 检出 5/70，清零 0/5 |

39 题未形成有效提交，其中 35 题最终没有非空补丁，4 题有非空补丁但未满足有效提交条件。本地已[逐题回放并核对补丁](M05_5T_ANALYSIS.md)。36 次拒绝涉及 13 题，其中 18 次是非法 JSON，18 次是新旧文本相同的编辑。另有 19 题全程只读。片段评测未运行功能和动态安全测试。M1 复测时保持题目和推理配置一致，用独立目录保存结果。

### 2026-12-30 试训结果

在 `gatedfix` 环境设置 `USE_HUB_KERNELS=0` 和 `HF_HUB_OFFLINE=1` 后，Qwen3.5-4B 成功完成 3 步更新。[复现命令](./TODO.md#4-3-步-lora-试训已通过)使用 `data/sft_pilot_502.jsonl`，rank 16，学习率 3e-5，长度上限 6144，1 个 epoch 上限，每 4 个动作累积一次梯度。共 4,571,730,432 个参数，其中 32,464,896 个可训练（0.7101%）。

| 优化步 | loss | 裁剪前梯度范数 |
|---|---:|---:|
| 1 | 0.33419 | 4.0250 |
| 2 | 0.17547 | 2.7647 |
| 3 | 0.15051 | 2.2752 |

本次只用 12 个动作更新参数。各步使用不同样本，不能据此判断收敛或修复率提升。日志提示 `causal_conv1d_fn` 和 `chunk_gated_delta_rule` 回退到 PyTorch 参考实现，可能降低吞吐。`gradient_checkpointing_enable` 的弃用提示未中断本次运行。提交号待从 AutoDL 的 `/root/autodl-fs/sft-smoke-6VdkaO/commit.txt` 核对。

每次切换实例或更新依赖后重新核对前三节并刷新附录。每次完成实验后更新此表和 [TODO](./TODO.md)，记录日期、提交号、模型版本、命令参数、数据文件、输出目录及关键指标。未见实验产物时保留「待确认」。

## 5. 完整 pip list 快照

以下为用户提供的 2026-12-28 清单，保留原包名与版本。可在激活 `gatedfix` 后运行 `python -m pip list --format=columns` 更新。该快照早于 PEFT 安装，后续变更见第 3 节。此清单用于比对环境，不作为批量安装命令。

<details>
<summary>展开完整依赖列表</summary>

```text
Package                                  Version
---------------------------------------- -------------------
accelerate                               1.16.0
agent-detector                           2.0.0
aiohappyeyeballs                         2.7.1
aiohttp                                  3.14.5
aiosignal                                1.4.0
annotated-doc                            0.0.7
annotated-types                          0.8.0
anthropic                                2.23.0
anyio                                    4.16.0
apache-tvm-ffi                           0.1.11
astor                                    0.8.1
attrs                                    26.1.0
blake3                                   1.0.12
cachetools                               8.0.5
cbor2                                    6.3.0
certifi                                  2026.11.20
cffi                                     2.1.1
charset-normalizer                       3.5.3
click                                    8.5.1
cloudpickle                              3.1.3
compressed-tensors                       0.20.1
cryptography                             51.0.1
cuda-bindings                            13.5.1
cuda-core                                1.3.1
cuda-pathfinder                          1.10.1
cuda-python                              13.5.1
cuda-tile                                1.9.0
cuda-toolkit                             13.0.3.0
depyf                                    0.20.0
detect-installer                         0.2.1
dill                                     0.4.1
dnspython                                2.9.2
docstring_parser                         0.18.0
einops                                   0.8.2
email-validator                          2.4.0
fastapi                                  0.136.3
fastapi-cli                              0.0.34
fastapi-cloud-cli                        0.29.3
fastar                                   0.12.0
fastsafetensors                          0.5.0
filelock                                 4.7.0
flashinfer-python                        0.7.6.post1
frozenlist                               1.8.0
fsspec                                   2026.9.0
googleapis-common-protos                 1.76.0
grpcio                                   1.86.1
h11                                      0.16.0
hf-xet                                   1.8.2
httpcore                                 1.0.9
httpcore2                                2.18.1
httptools                                0.9.0
httpx                                    0.29.0
httpx2                                   2.18.1
huggingface_hub                          2.8.0
humming-kernels                          0.1.20
idna                                     3.22
ijson                                    3.6.0
instanttensor                            0.2.3
Jinja2                                   3.1.6
jiter                                    0.21.0
jmespath                                 1.1.0
jsonschema                               4.26.0
jsonschema-specifications                2025.9.1
kernels                                  0.19.3
lark                                     1.2.2
llguidance                               1.7.6
llvmlite                                 0.47.0
loguru                                   0.8.0
markdown-it-py                           4.4.0
MarkupSafe                               3.0.4
mcp                                      2.4.0
mcp-types                                2.4.0
mdurl                                    0.1.2
mistral_common                           1.13.1
ml_dtypes                                0.7.0
model-hosting-container-standards        0.1.17
mpmath                                   1.3.0
msgspec                                  0.23.0
multidict                                7.3.0
nccl-extensions                          0.3.0
nccl4py                                  0.7.0
networkx                                 3.6.1
ninja                                    1.13.2
numba                                    0.65.0
numpy                                    2.3.5
nvidia-cublas                            13.1.1.3
nvidia-cuda-cccl                         13.0.85
nvidia-cuda-crt                          13.0.88
nvidia-cuda-cupti                        13.0.85
nvidia-cuda-nvcc                         13.0.88
nvidia-cuda-nvrtc                        13.0.88
nvidia-cuda-runtime                      13.0.96
nvidia-cudnn-cu13                        9.24.0.43
nvidia-cudnn-frontend                    1.35.1
nvidia-cufft                             12.0.0.61
nvidia-cufile                            1.15.1.6
nvidia-curand                            10.4.0.35
nvidia-cusolver                          12.0.4.66
nvidia-cusparse                          12.6.3.3
nvidia-cusparselt-cu13                   0.8.1
nvidia-cutlass-dsl                       4.8.0
nvidia-cutlass-dsl-libs-base             4.8.0
nvidia-cutlass-dsl-libs-core             4.8.0
nvidia-cutlass-dsl-libs-cu12             4.8.0
nvidia-cutlass-dsl-libs-cu13             4.8.0
nvidia-ml-py                             13.620.70
nvidia-nccl-cu13                         2.30.7
nvidia-nvjitlink                         13.5.79
nvidia-nvshmem-cu13                      3.4.5
nvidia-nvtx                              13.0.85
nvidia-nvvm                              13.0.88
nvtx                                     0.2.15
openai                                   3.74.1
opencv-python-headless                   5.1.0.95
opentelemetry-api                        1.46.2
opentelemetry-exporter-http-transport    0.67b2
opentelemetry-exporter-otlp              1.46.2
opentelemetry-exporter-otlp-proto-common 1.46.2
opentelemetry-exporter-otlp-proto-grpc   1.46.2
opentelemetry-exporter-otlp-proto-http   1.46.2
opentelemetry-proto                      1.46.2
opentelemetry-sdk                        1.46.2
opentelemetry-semantic-conventions       0.67b2
opentelemetry-semantic-conventions-ai    0.5.1
orjson                                   3.13.0
oss-harmony                              0.0.12
outlines_core                            0.2.14
packaging                                26.3
partial-json-parser                      0.2.1.1.post7
pillow                                   13.0.0
pip                                      26.2.2
portalocker                              4.5.0
prometheus_client                        0.27.0
prometheus-fastapi-instrumentator        8.1.1
propcache                                0.5.4
protobuf                                 7.37.1
psutil                                   7.2.2
py-cpuinfo                               9.0.0
pybase64                                 1.5.3
pycountry                                26.2.16
pycparser                                3.12
pydantic                                 2.14.4
pydantic_core                            2.50.5
pydantic-extra-types                     2.11.1
pydantic-settings                        2.16.4
Pygments                                 2.21.0
PyJWT                                    2.15.1
pynvvideocodec                           3.0.0
python-dotenv                            1.2.4
python-json-logger                       4.2.0
python-multipart                         0.0.37
PyYAML                                   6.0.5
pyzmq                                    27.3.0
quack-kernels                            0.6.5
referencing                              0.37.0
regex                                    2026.12.10
requests                                 2.34.2
rich                                     15.0.0
rich-toolkit                             0.20.6
rignore                                  0.8.1
rpds-py                                  2026.9.1
safetensors                              0.8.0
sentencepiece                            0.2.3
sentry-sdk                               3.1.0
setproctitle                             1.3.8
setuptools                               84.2.1
shellingham                              1.5.4
sniffio                                  1.3.1
sse-starlette                            4.0.1
starlette                                1.11.1
supervisor                               4.3.0
sympy                                    1.14.0
tabulate                                 0.10.0
tiktoken                                 0.14.0
tilelang                                 0.1.12
tokenizers                               0.23.3
tokenspeed-mla                           2.0.3
tokenspeed-triton                        3.9.10.post20261216
tomlkit                                  0.15.3
torch                                    2.14.0
torch_c_dlpack_ext                       0.1.5
torchaudio                               2.11.1
torchcodec                               1.0.0
torchvision                              0.29.2
tqdm                                     4.70.2
transformers                             5.25.1
triton                                   3.8.0
truststore                               0.10.5
typer                                    0.29.5
typing_extensions                        4.16.0
typing-inspection                        0.4.5
urllib3                                  2.8.1
uvicorn                                  0.58.0
uvloop                                   0.24.0
vllm                                     0.35.0
watchfiles                               1.3.0
websockets                               17.4
wheel                                    0.48.0
xgrammar                                 0.2.9
yarl                                     1.25.1
z3-solver                                4.15.4.0
```

</details>
