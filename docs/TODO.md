# GatedFix-RL 待办与换机交接

## 当前断点（2027-01-01）

**M0.5 与 M1 的 SecCodePLT+ 164 题 Docker 隔离判分已完成，对照基线已建立。下一步是：推送 M0.5 对齐后的 GRPO 代码与强化功能惩罚奖励，在 AutoDL 执行 3 步 GRPO 冒烟测试，核实实际耗时与显存峰值后再启动正式 RL。**

- [x] 已用 419 条轨迹、1,853 个动作完成 2 轮 LoRA SFT，共 232 步。M1 合并权重已在共享盘校验通过（`/root/autodl-fs/models/M1-akvaQe`）。
- [x] [PatchEval 五轮片段对照](./M1_5T_ANALYSIS.md)中，M0.5 基座有效提交 31/70，M1 为 50/70。这组数字衡量提交情况，不能用来填写 Func-Sec@1。
- [x] `bash scripts/run_func_sec_autodl.sh` 已完成，两份 164 条预测（`m05.json`、`m1.json`）已取回本地并回放通过。
- [x] 本地 Mac 已完成 Docker 隔离判分（`gatedfix-verifier:1`，`complete_164=true`，`provisional=false`，Reference 164/164）：**M0.5 Func@1=68.90% / Func-Sec@1=57.32%（94/164）**，**M1 Func@1=71.95% / Func-Sec@1=66.46%（109/164，+9.15 pp）**。详见 [FUNC_SEC_164.md](./FUNC_SEC_164.md)。
- [x] 失败归因显示 M1 的 20 个退化中有 **12/20（60%）为 `func_fail_sec_pass`**（过度防御破坏功能），55 个总失败中有 19 个为此类。
- [ ] 完成 `rewards.py` 功能失败强惩罚更新 + `train_iter2_grpo_lora.py` 的 M0.5 JSON 协议对齐，并在 AutoDL 执行 **3 步 GRPO 冒烟测试**（验证耗时、显存峰值、有效组率与 LoRA 保存/合并）。

[路径与环境](./AUTODL_ENV.md) · [完整评测说明](./FUNC_SEC_164.md) · [RL 奖励验证指南](./RL_REWARD_VALIDATION.md) · [SSH 设置](./AUTODL_SSH.md) · [共享盘与换实例](./AUTODL_STORAGE.md)

### A. 今天关机前

**1. 当前 Mac 推送交接提交。** 在仓库根目录执行，记下最后的短提交号。

```bash
git status -sb
git push origin main && git rev-parse --short HEAD
```

**2. AutoDL 拉取并只读校验。** 下面的检查复用判分器，核对模型名、配置、题号顺序、动作和最终文件摘要。不会调用模型、执行候选代码或启动 Docker。

```bash
(
  set -e
  conda activate gatedfix
  cd /root/autodl-fs/work/GatedFix-RL
  test "$(findmnt -n -o FSTYPE -T /root/autodl-fs)" = fuse.autofs
  test "$(git branch --show-current)" = main
  git status -sb
  git pull --ff-only origin main
  git rev-parse --short HEAD
  python scripts/check_func_sec_pair.py
)
```

确认与 Mac 提交号相同，并看到以下三行。若有错误，先保留原文件，记录错误以及 `git status -sb`，不要删除或覆盖已有预测。旧日志可能包含早先 8000 端口冲突的记录，核对本次结果以两份 JSON 为准。

```text
m05.json 164/164 replay OK
m1.json 164/164 replay OK
PAIR_CHECK_OK /root/autodl-fs/runs/func-sec-164-akvaQe
```

**3. 选择取回方式。** 如果希望新 Mac 全程无需启动实例，建议现在在旧 Mac 执行下面的命令，把打印出的目录通过自己的加密移动盘等私有方式带到新 Mac。只需两份 JSON，不需要 8.5G 权重。若来不及，保留共享盘原件，直接走 B2。GitHub 不会同步这两个文件。

```bash
(
  set -e
  SAVE=$(mktemp -d "$HOME/Downloads/func-sec-164-XXXXXX")
  for name in m05 m1; do
    scp -o ForwardAgent=no "autodl:/root/autodl-fs/runs/func-sec-164-akvaQe/$name.json" "$SAVE/"
  done
  echo "带走此目录 $SAVE"
  ls -lh "$SAVE"
)
```

**确认检查通过后，可以在 AutoDL 控制台选择「关机」，保留实例与文件存储，不点「释放实例」。** 若要用移动盘，确认已复制到盘上再关闭旧 Mac。没有带走预测时，下次只需开启能访问同一共享盘的实例用于下载，无需启动推理服务。

### B. 新 Mac 从这里继续

准备 Git、Python 3.13 和 Docker Desktop。新机无需安装 CUDA、vLLM、PyTorch，也不用复制旧 Mac 的 Conda 环境或私钥。以下命令使用 HTTPS 克隆，私有仓库需先在新机完成 GitHub 认证。已有仓库就直接进入项目并执行 `git pull --ff-only origin main`。

```bash
mkdir -p ~/Desktop/rl_projects
cd ~/Desktop/rl_projects
git clone https://github.com/junjieli-1997/GatedFix-RL.git
cd GatedFix-RL
git log -1 --oneline
python3.13 --version
open /Applications/Docker.app
```

若缺少 Python 3.13，已安装 Homebrew 的 Mac 可执行 `brew install python@3.13`。完成 Docker Desktop 首次初始化，等引擎就绪。在仓库根目录执行以下参考修复预检。预检无需启动 AutoDL，首次安装依赖和构建镜像需要联网。若时间紧可跳过，正式判分会自动补跑。

```bash
bash scripts/score_func_sec_mac.sh --reference-only
```

等预检结束后，**B1 和 B2 二选一**。不要同时启动两个判分进程。

#### B1. 已带走两份预测

在访达中将带来的目录改名为 `func-sec-164`，放在新 Mac 的「下载」目录下。下列命令从仓库根目录执行。已有不同预测时会停止。

```bash
(
  set -e
  OUT=outputs/func_sec_164_akvaQe
  mkdir -p "$OUT"
  for name in m05 m1; do
    SRC="$HOME/Downloads/func-sec-164/$name.json"
    test -s "$SRC"
    cp -n "$SRC" "$OUT/"
    cmp "$SRC" "$OUT/$name.json"
  done
  bash scripts/score_func_sec_mac.sh
)
```

#### B2. 两份预测仍在共享盘

在 AutoDL 控制台开机。用新 Mac 的 SSH 密钥或控制台提供的登录方式配置 `Host autodl`，按 [SSH 指南第 2、3 节](./AUTODL_SSH.md)填写当前主机名、端口和本机密钥路径。若没有现成密钥，可先用 `ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_autodl` 创建新密钥，确保不覆盖已有文件，只将公钥交给 AutoDL。代码仓库认证与 AutoDL 登录相互独立。

```bash
ssh -a autodl 'findmnt -T /root/autodl-fs && ls -lh /root/autodl-fs/runs/func-sec-164-akvaQe/m05.json /root/autodl-fs/runs/func-sec-164-akvaQe/m1.json'
bash scripts/score_func_sec_mac.sh --fetch
```

`--fetch` 会先下载两份预测再调用本机 Docker。下载成功后即使 Docker 初始化失败，也可从本地直接续跑。若新机尚未配置 SSH，也可从共享盘下载这两个文件后走 B1。

### C. 验收与后续任务

判分进度保存在新 Mac 的 `outputs/func_sec_164_akvaQe/`。若中断，在相同版本下执行 `bash scripts/score_func_sec_mac.sh`，已有完整记录会跳过。保留本轮推理用的评测代码，判分结束前避免修改 `eval_func_sec.py` 和 agent、env、protocol、sast_scanner、schemas 等参与配置摘要的文件。

```bash
cat outputs/func_sec_164_akvaQe/report.md
cat outputs/func_sec_164_akvaQe/summary.json
```

- [x] 核对 `complete_164=true`、`provisional=false`（Reference 164/164 全通过，`reference_failed=[]`）。
- [x] 把两组 Func@1、Func-Sec@1、增减百分点、失败归因及新增/退化题号写回 [对照表](./FUNC_SEC_164.md)。本地判分目录被 Git 忽略，Git 仅归档已审核的汇总文档。留出集预测不加入训练。
- [x] 已完成功能退化与安全用例失败分析（60% 退化来自 `func_fail_sec_pass`），确定进入 RL 阶段并加强功能失败惩罚；同步完成 GRPO 向 M0.5 JSON 的协议对齐与冒烟测试脚本。

### D. GRPO 冒烟测试（M0.5 对齐 + 强化功能惩罚）

在 Mac 推送代码后，在 AutoDL 停止旧的 vLLM 服务（`nvidia-smi` 确认显存释放），执行以下 3 步冒烟测试（使用 `M1-akvaQe` 权重与 `data/rl_train_tasks.jsonl` 429 题）：

```bash
(
  set -eo pipefail
  conda activate gatedfix
  cd /root/autodl-fs/work/GatedFix-RL
  git pull --ff-only origin main
  export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1
  MODEL=/root/autodl-fs/models/M1-akvaQe
  RUN=$(mktemp -d /root/autodl-tmp/grpo-smoke-XXXXXX)
  echo "本次 GRPO 冒烟目录 $RUN"
  python -m unittest discover -s tests -q
  python scripts/train_iter2_grpo_lora.py --check-only --model "$MODEL" --tasks data/rl_train_tasks.jsonl
  python -u scripts/train_iter2_grpo_lora.py --smoke-test \
    --model "$MODEL" --tasks data/rl_train_tasks.jsonl \
    --out-dir "$RUN" --reward-mode gated --step-delta-weighting \
    2>&1 | tee "$RUN/smoke.log"
  cat "$RUN/run_summary.json"
)
```

验收项：`CHECK_OK`、3 步无 NaN/OOM、`canonical_json_rate > 0.90`、`lora_step_003` 非空，并依据 `run_summary.json` 的实测 `sec_per_rollout` 与 `global_peak_reserved_gib` 校准正式 RL 步数与预算。详细的奖励体检指标与调参速查见 [RL 奖励验证指南](./RL_REWARD_VALIDATION.md)。

---

以下内容保留训练历史和复现命令。常规换机无需从头执行。

## M1 评测后的五步检查

1. [x] 共享盘 `/root/autodl-fs/models/M1-akvaQe/` 已有 8.5G。用户确认 `rsync -rlnci` 校验无差异并输出 `BACKUP_OK`。
2. [x] AutoDL 已安装 pyarrow 27.0.0。SecCodePLT+ 的 164 个留出 ID 与原始训练集 655 个 ID、SFT 集 419 个 ID 分别无交集。双模型推理已结束，动态判分待运行。
3. [x] 在 AutoDL 分别回放 `outputs/m05_5t` 和 `outputs/m1_5t`，两组均无工具反馈差异。
4. [x] 2026-12-31 15:30，GPU、BF16、依赖和 GRPO 命令行入口检查通过。[环境记录](./AUTODL_ENV.md#3-关键依赖与待核实项)中可用显存为 14.42 GiB，当时 vLLM 仍在运行。尚未实际加载 GRPO 模型。
5. [x] 试训前核对协议。已将 `scripts/train_iter2_grpo_lora.py` 默认对齐至 M0.5 JSON（`--profile m0.5`、`--no-thinking`、`max_turns=5`、与 `train_sft.py` 相同的 `Qwen3_5ForConditionalGeneration` 本地加载及文本解码器 LoRA 目标），并加强功能失败惩罚；下一步在 AutoDL 运行 `--smoke-test` 验证。

**第 4 步复查。** 在 AutoDL 的 `gatedfix` 环境中运行。准备试训时，先确认推理评测已结束，在启动 vLLM 的终端按 Ctrl+C 正常退出服务，再用 `nvidia-smi` 确认显存已释放。以下检查无需退出服务。

```bash
cd /root/autodl-fs/work/GatedFix-RL
nvidia-smi
df -hT /root/autodl-fs /root/autodl-tmp
python -m pip check
python -c 'import torch, transformers, peft, accelerate, pyarrow; print(torch.__version__, transformers.__version__, peft.__version__, accelerate.__version__, pyarrow.__version__); print("CUDA", torch.version.cuda, "available", torch.cuda.is_available()); print("BF16", torch.cuda.is_available() and torch.cuda.is_bf16_supported())'
wc -l data/*.jsonl
python scripts/train_iter2_grpo_lora.py --help >/dev/null && echo GRPO_CLI_OK
```

**第 1 步只读校验。** 确认复制进程已结束。下面的命令会读取两份约 8.5 GB 的模型，不写入文件。只有出现 `BACKUP_OK` 才表示源目录中的文件都已匹配。

```bash
(
  set -e
  SRC=/root/autodl-tmp/merged-KLBDGi/M1
  DST=/root/autodl-fs/models/M1-akvaQe
  test "$(findmnt -n -o FSTYPE -T /root/autodl-fs)" = fuse.autofs
  for name in model.safetensors config.json preprocessor_config.json tokenizer.json; do
    test -s "$SRC/$name" || { echo "源文件缺失或为空 $SRC/$name"; exit 1; }
  done
  echo "正在校验 M1 备份，读取文件可能需要几分钟"
  CHECK=$(rsync -rlnci "$SRC/" "$DST/")
  test -z "$CHECK" || { printf '%s\n' "$CHECK"; exit 1; }
  echo "BACKUP_OK $DST"
)
```

本地命令在仓库根目录执行。AutoDL 代码块使用已初始化 Conda 的 Bash。每次完成实验后，将提交号、实际输出目录、依赖变动和结果写回 [环境记录](./AUTODL_ENV.md#4-完成情况与证据)。

## 已完成

- [x] 记录 AutoDL 的模型与项目路径、GPU、Conda 环境和依赖版本。
- [x] 接入 M0.5 的 JSON 工具协议、旧格式兼容、重复调用反馈和轮次提醒，保留 M0 对照模式。
- [x] 完成 22 项本地测试和 140 条历史轨迹的[离线回放](../outputs/m05_replay/summary.json)。
- [x] 生成 34 条 CWE-502 试训轨迹，共 170 个动作，完成本地数据格式检查。
- [x] AutoDL 完成 3 步更新并保存 LoRA，详见[试训记录](./AUTODL_ENV.md#4-完成情况与证据)。
- [x] 正式 LoRA 训练已完成 232 步，[尾段指标和权重记录](./AUTODL_ENV.md#正式-sft-训练记录)已归档。

## 1. 通过 GitHub 同步

- [x] 本次 8 个评测文件已随 `f110e5d` 同步到 AutoDL。保留[同步指南 A 到 C](./GIT_SYNC.md#本次-m1-同步)供以后遇到同名未跟踪文件时参考。

- [x] 整合远端 Route 1（XML）和本地 M0.5（JSON）。本页命令使用 M0.5。Route 1 的采集和训练入口见[单独说明](../ROUTE1_CHANGES_AND_NEXT_STEPS.md)，两套示范数据格式不同。
- [x] 正式数据和关闭 Hub 内核的脚本改动已纳入本地 `main` 和 `origin/main`（`7567788`）。在 Mac 核对当前提交时运行以下命令。

```bash
git status -sb
git rev-parse --short HEAD
```

- [x] 两端已对齐到 `f110e5d`，AutoDL 通过 22 项单元测试，试训数据为 34 条轨迹。

### AutoDL 同步代码

项目目录已存在。先确认当前分支为 `main`，处理好本地改动后再拉取，避免覆盖 AutoDL 上未提交的工作。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
git status -sb
git pull --ff-only origin main
git rev-parse --short HEAD
python -m unittest discover -s tests -q
python scripts/train_sft.py --check-data --data data/sft_pilot_502.jsonl
```

预期看到单元测试通过、34 条轨迹和 170 个动作。

## 2. 核对模型和 M0.5 对照

- [x] 2026-12-31 10:56 新实例未见 GPU 进程，已用显存 0 MiB，单次利用率 100%。`/root/autodl-tmp` 为独立 XFS 数据盘，剩余 42G。
- [x] 2026-12-30 14:32 原实例的快照显示显存总计 85,651 MiB，vLLM 占用 69,804 MiB，系统盘剩余 4.6G。用下列命令复查实时状态和挂载点。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
MODEL=/root/autodl-fs/models/Qwen3.5-4B
ls -lh "$MODEL"/config.json "$MODEL"/*.safetensors
nvidia-smi
for dir in /root/autodl-fs /root/autodl-tmp; do
  if test -d "$dir"; then
    df -hT "$dir"
    findmnt -T "$dir"
  fi
done
```

- [x] [M0.5 五轮片段基线](./AUTODL_ENV.md#五轮片段基线)完成 70/70 题，推理异常和跳过题目均为 0。保留 `outputs/m05_5t/`，M1 用 `outputs/m1_5t/`。
- [x] 本地回放 70 题、310 轮，核对导出补丁并分析 39 个失败案例。见[五轮分析与 SFT 决策](M05_5T_ANALYSIS.md)和[逐题 CSV](m05_5t_cases.csv)。
- [ ] 若要与历史 M0 比较，单独跑 8 轮 M0.5 片段评测，使用 `outputs/m05_8t`。
- [ ] 在启动 vLLM 的终端按 Ctrl+C 后，复查显存和服务进程。评测脚本所在终端与推理服务所在终端可能不同。

### 退出后仍占显存

在 AutoDL 实例内执行以下只读检查。上次记录的 PID 9391 仅是历史快照。

```bash
nvidia-smi
ps -eo pid,ppid,stat,etime,args | grep -Ei '[v]llm|[E]ngineCore'
df -hT /root/autodl-tmp
```

若仍有服务主进程，核对它是本次评测启动的 `vllm serve /root/autodl-fs/models/Qwen3.5-4B`，优先停止主进程。若主进程已退出，仅剩本次占用 GPU 的 `VLLM::EngineCore`，核对 PID 与命令行后再停止该子进程。以下命令每次只针对一个手动确认的进程，先请求正常退出。

```bash
(
  read -r -p "本次评测服务或残留引擎的当前 PID " pid
  [[ "$pid" =~ ^[1-9][0-9]*$ && "$pid" != 1 ]] || exit 1
  ps -p "$pid" -o pid,ppid,stat,etime,args || exit 1
  read -r -p "确认属于本次评测，输入 STOP 发送 TERM " confirm
  [[ "$confirm" == STOP ]] || exit 1
  kill -TERM "$pid" || exit 1
  sleep 10
  nvidia-smi
)
```

若 PID 变化，先查父进程。若 GPU 上的 PID 在容器内不可见，暂停发送信号，保留实例和输出，联系平台排查。不要批量结束 Python 进程或重置整张 GPU。

## 3. 检查 gatedfix 环境并补齐依赖

- [x] 原试训实例的 `gatedfix` 已通过清华镜像安装 PEFT 0.22.0，CUDA 和 BF16 检查已通过。新实例先检查依赖。
- [ ] 更换环境时，先查看安装计划，确认无需替换现有 torch、vLLM 和 transformers。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
python -V
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
python -m pip install --dry-run -r requirements-sft.txt -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
```

- [ ] 仅在新环境缺包时安装缺少的依赖，不加 `-U`。若有依赖冲突，先核对版本。检查通过后把实际 PEFT 版本写回环境记录。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
python -m pip install -r requirements-sft.txt -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
python -m pip check
python -c 'import peft, torch, transformers; from peft import LoraConfig, PeftModel, get_peft_model; from transformers import Qwen3_5ForConditionalGeneration; print(peft.__version__, torch.__version__, transformers.__version__)'
```

## 4. 3 步 LoRA 试训（已通过）

第二次试训在 `/root/autodl-fs/sft-smoke-NqVJ63` 中断。Transformers 读取本地权重后仍尝试联网验证 `kernels-community/activation`。[Transformers 5.25.1 的内核开关](https://github.com/huggingface/transformers/blob/v5.25.1/src/transformers/integrations/hub_kernels.py) 支持 `USE_HUB_KERNELS=0`。下方命令在子 shell 中临时禁用 Hub 内核，旧版训练脚本也可直接重试。新版脚本在训练与合并时都指定了 `use_kernels=False`。无需启用 `trust_remote_code=True`。

- [x] 原试训实例已通过。更换环境需要复现时，在 AutoDL 复制整个代码块。每次创建独立输出目录，日志放在仓库外的数据盘。数据和分词检查通过后才启动训练。

```bash
(
  set -eo pipefail
  cd /root/autodl-fs/work/GatedFix-RL
  conda activate gatedfix
  export USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1
  MODEL=/root/autodl-fs/models/Qwen3.5-4B
  DATA=data/sft_pilot_502.jsonl
  RUN=$(mktemp -d /root/autodl-fs/sft-smoke-XXXXXX)
  echo "本次试训目录 $RUN"
  git rev-parse HEAD > "$RUN/commit.txt"
  python -m pip list --format=columns > "$RUN/environment.txt"
  python scripts/train_sft.py --check-data --data "$DATA"
  python scripts/train_sft.py --check-tokenizer --model "$MODEL" --data "$DATA" --max-length 6144
  CUDA_VISIBLE_DEVICES=0 python -u scripts/train_sft.py --train \
    --model "$MODEL" --data "$DATA" --out "$RUN/model" \
    --rank 16 --epochs 1 --accum 4 --max-steps 3 --lr 3e-5 --max-length 6144 \
    2>&1 | tee "$RUN/train.log"
  test -s "$RUN/model/adapter/adapter_config.json"
  test -s "$RUN/model/adapter/adapter_model.safetensors"
  ls -lh "$RUN/model/adapter/"
)
```

- [x] AutoDL 已验证 34 条试训轨迹，分词输出为 `Decisions: 170 longest: 939`。首次目录为 `/root/autodl-fs/sft-smoke-er1G7w`，未进入训练循环。
- [x] 第三次试训达到 `step=3`，loss 和梯度范数均有限且非零。`/root/autodl-fs/sft-smoke-6VdkaO/model/adapter/` 已保存配置与 124M 权重。

可另开终端执行 `watch -n 1 nvidia-smi` 观察显存。试训数据仅覆盖 CWE-502 和固定五步路径，不能据此判断修复率提升。

## 5. 正式 SFT 和合并 M1

### 5.1 构造或直接使用 M0.5 数据

- [x] 本地已生成 [data/sft_train.jsonl](../data/sft_train.jsonl)，包含 419 条轨迹、1,853 个动作、12 类 CWE。样本筛选结果和工具路径分布见 [构建报告](../data/sft_train.report.json)。
- [x] AutoDL 使用本地 Qwen3.5-4B 完成正式数据和分词检查，`Decisions: 1853 longest: 1380`，低于 6144。
- [ ] 训练前抽查各类别的描述、局部修改和观察。首版使用单文件参考补丁，后续可以补充长上下文、多次编辑和纠错示范。

**需要复查时**，在 AutoDL 执行以下命令。预期看到 `419 episodes` 和 `Decisions: 1853`，记录实际的 `longest`。若长度超过 6144，脚本会报错，应先排查超长样本。无需安装 PyArrow、启动 vLLM 或调用教师 API。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
nvidia-smi
df -h /root/autodl-fs
cat data/sft_train.report.json
python scripts/train_sft.py --check-data --data data/sft_train.jsonl
python scripts/train_sft.py --check-tokenizer --data data/sft_train.jsonl \
  --model /root/autodl-fs/models/Qwen3.5-4B --max-length 6144
```

**可选重建。** 在隔离且无密钥的 CPU 环境中运行。生成器会执行数据集里的 Python 代码和功能用例。仓库的轻量子进程只提供资源限制。以下命令使用新目录，不覆盖已验证的文件。重建数量可能随 Python 和可选依赖变化。

```bash
(
  set -eo pipefail
  conda activate gatedfix
  cd /root/autodl-fs/work/GatedFix-RL
  python -m pip install pyarrow
  BUILD=$(mktemp -d data/rebuild-XXXXXX)
  python scripts/build_sft_train.py --out "$BUILD/sft_train.jsonl"
  cat "$BUILD/sft_train.report.json"
  python scripts/train_sft.py --check-data --data "$BUILD/sft_train.jsonl"
)
```

构建流程如下。

1. 从 SecCodePLT+ 的 `train.parquet` 读取原始任务、代码片段、参考修复和功能用例。只读取 `test.parquet` 的 ID 做隔离。试训的 34 条已包含在正式数据中，不要再次拼接。排除 PatchEval、验证集和动态安全测试。
2. 在 12 个候选 CWE 类别内，按任务 CWE 调用 ReaL 辅助筛选，要求原始代码命中目标告警、参考修复后扫描通过。此筛选在离线构建阶段执行。模型收到的工具观察来自 M0.5 环境，可能显示零告警。
3. 原始功能测试需通过。将参考差异转换成能唯一匹配原文的 JSON 编辑，在 `RepairEnv` 回放 4–5 个动作。要求最终功能测试通过、门控奖励为 1、提交非空、补丁能重新应用并精确还原参考代码。按任务 ID 和原始代码 AST 去重。
4. 每行是一条完整轨迹，包含 `task_id`、`source`、`cwe`、`profile`、`messages`。训练时每个动作单独监督。Route 1 的 `collect_sft_trajectories.py` 生成 XML，不能直接改名交给 `train_sft.py`。

### 5.2 训练和合并

- [x] 在 SecCodePLT+ 留出集上记录 [M0.5 和 M1 的 5 轮 Func-Sec@1](./FUNC_SEC_164.md)（M0.5=57.32%，M1=66.46%，+9.15 pp）。第 2 节的 PatchEval 片段评测仅用于比较提交情况。
- [x] 已完成。下方训练命令供复现实验使用。正式训练从原始基座开始，不加载试训 adapter。使用 rank 64、2 个 epoch，每 16 个动作更新一次，轮末剩余动作单独更新。按 1,853 个动作计算，每轮 116 步，合计 232 步。本步仅保存 adapter。

**第一步，复查 GPU 并训练。** 启动前连续采样。如果多次看到利用率 100%、显存为 0 且进程列表为空，先保留输出向平台核实。不要根据旧实例 PID 停进程。

```bash
for i in 1 2 3 4 5; do
  nvidia-smi -i 0 --query-gpu=timestamp,utilization.gpu,memory.used,memory.free --format=csv,noheader
  sleep 1
done
```

**选择一种运行方式，只启动一次训练。** 在 Debian/Ubuntu 的 root 终端，如果 `tmux new -s gatedfix-sft` 提示找不到命令，可用系统包管理器安装。无需修改 Conda 依赖。

```bash
apt-get update && apt-get install -y tmux && tmux new -s gatedfix-sft
```

进入会话后执行下方训练块。开始训练后按 Ctrl+B，松开再按 D 即可离开会话。重连后用 `tmux attach -t gatedfix-sft` 返回。若会话已存在，先连接查看原任务。断开 SSH 可以保留任务，实例关机或释放会中止训练。

GPU 空闲后执行以下训练命令。按 rank 16 的 124 MiB 权重估算，rank 64 约 496 MiB，另给日志和缓存预留空间。默认使用本实例的 `/root/autodl-tmp`，先核实可用空间，必要时改成其他已确认的可写目录。保留终端打印的 RUN 绝对路径。

```bash
(
  set -eo pipefail
  cd /root/autodl-fs/work/GatedFix-RL
  conda activate gatedfix
  export CUDA_VISIBLE_DEVICES=0 USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1
  MODEL=/root/autodl-fs/models/Qwen3.5-4B
  DATA=data/sft_train.jsonl
  test -s "$DATA" || { echo "请先准备正式数据 $DATA"; exit 1; }
  python scripts/train_sft.py --check-data --data "$DATA"
  python scripts/train_sft.py --check-tokenizer --model "$MODEL" --data "$DATA" --max-length 6144
  TRAIN_ROOT=/root/autodl-tmp
  if [[ "$TRAIN_ROOT" == /root/autodl-tmp ]] && ! mountpoint -q "$TRAIN_ROOT"; then
    echo "请核实训练输出盘挂载状态"
    exit 1
  fi
  GPU_JOBS=$(nvidia-smi -i 0 --query-compute-apps=process_name --format=csv,noheader)
  if grep -qi vllm <<< "$GPU_JOBS"; then
    echo "请先停止 vLLM，等待显存释放"
    exit 1
  fi
  python - <<'PYGPU'
import torch, peft, transformers, accelerate
from transformers import Qwen3_5ForConditionalGeneration
print("torch, peft, transformers, accelerate", torch.__version__, peft.__version__,
      transformers.__version__, accelerate.__version__)
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA or BF16 unavailable")
x = torch.ones((256, 256), dtype=torch.bfloat16, device="cuda")
if not (x @ x).eq(256).all().item():
    raise SystemExit("BF16 check failed")
print(torch.cuda.get_device_name(0), torch.version.cuda, "BF16_OK")
PYGPU
  df -hT "$TRAIN_ROOT"
  FREE=$(df -B1 --output=avail "$TRAIN_ROOT" | tail -n 1)
  if (( FREE < 2 * 1024 * 1024 * 1024 )); then
    echo "本命令为 adapter、日志和余量预留 2 GiB，请另选输出盘"
    exit 1
  fi
  RUN=$(mktemp -d "$TRAIN_ROOT/sft-m1-XXXXXX")
  echo "本次正式训练目录 $RUN"
  git rev-parse HEAD > "$RUN/commit.txt"
  python -m pip list --format=columns > "$RUN/environment.txt"
  CUDA_VISIBLE_DEVICES=0 python -u scripts/train_sft.py --train \
    --model "$MODEL" --data "$DATA" --out "$RUN/model" \
    --rank 64 --epochs 2 --accum 16 --lr 3e-5 --max-length 6144 \
    2>&1 | tee "$RUN/train.log"
  test -s "$RUN/model/adapter/adapter_config.json"
  test -s "$RUN/model/adapter/adapter_model.safetensors"
  ls -lh "$RUN/model/adapter/"
  echo "已保存 LoRA，训练目录 $RUN"
)
```

**备选方式，使用 nohup。** 仅在没有运行上方训练块时使用。将上方训练代码块从左括号到右括号的完整内容保存为 `/root/autodl-tmp/train-m1.sh`。用以下命令启动，先在子 shell 中加载 Conda 函数，使脚本能执行 `conda activate gatedfix`。

```bash
(
  set -e
  SCRIPT=/root/autodl-tmp/train-m1.sh
  test -s "$SCRIPT"
  bash -n "$SCRIPT"
  INIT="$(conda info --base)/etc/profile.d/conda.sh"
  test -r "$INIT"
  LOG=$(mktemp /root/autodl-tmp/sft-launch-XXXXXX)
  nohup bash -c 'source "$1" && source "$2"' bash "$INIT" "$SCRIPT" > "$LOG" 2>&1 </dev/null &
  echo "启动进程 PID=$!，日志 $LOG"
  tail -f "$LOG"
)
```

按 Ctrl+C 只退出日志查看。日志中的正式训练目录包含 `train.log`、环境记录和 adapter。后台进程启动并不代表训练已经完成。

- [x] 已核对 `epoch=2 step=232`、`Saved LoRA to` 和两份非空 adapter 文件。训练正常退出后再合并，因为第一轮结束也会在同一目录保存 adapter。

### 备份本次正式训练

- [x] 在 AutoDL 备份本次训练目录，包含 adapter、日志、配置和环境记录。下方命令跳过已有文件并重新校验内容，校验有差异时保留两份数据并停止。可用 [通用备份命令](./AUTODL_STORAGE.md#5-后续每次训练完成后) 备份其他实验。

```bash
(
  set -eo pipefail
  RUN=/root/autodl-tmp/sft-m1-akvaQe
  BACKUP=/root/autodl-fs/runs/sft-m1-akvaQe
  test "$(findmnt -n -o FSTYPE -T /root/autodl-fs)" = fuse.autofs
  test -s "$RUN/model/adapter/adapter_config.json"
  test -s "$RUN/model/adapter/adapter_model.safetensors"
  mkdir -p "$BACKUP"
  rsync -rl --ignore-existing --info=progress2 "$RUN/" "$BACKUP/"
  CHECK=$(rsync -rlnci "$RUN/" "$BACKUP/")
  test -z "$CHECK" || { printf '%s\n' "$CHECK"; exit 1; }
  echo "BACKUP_OK $BACKUP"
)
```

**第二步，单独合并。** 基座约 45.4 亿参数，仅 BF16 权重约 8.46 GiB。建议给完整模型预留 12 GiB 或更多，包含保存余量。先按第 2 节确认挂载点和剩余容量，以新实例实际容量为准。以下命令使用本次训练目录，在数据盘新建独立子目录保存完整模型。保留基座、adapter 和训练日志。

```bash
(
  set -eo pipefail
  cd /root/autodl-fs/work/GatedFix-RL
  conda activate gatedfix
  export USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1
  MODEL=/root/autodl-fs/models/Qwen3.5-4B
  RUN=/root/autodl-tmp/sft-m1-akvaQe
  MERGE_ROOT=/root/autodl-tmp
  mountpoint -q "$MERGE_ROOT"
  test -s "$RUN/model/adapter/adapter_model.safetensors"
  test -s "$RUN/model/adapter/adapter_config.json"
  grep -q '^epoch=2 step=232 ' "$RUN/train.log"
  grep -q '^Saved LoRA to ' "$RUN/train.log"
  df -hT "$MERGE_ROOT"
  FREE=$(df -B1 --output=avail "$MERGE_ROOT" | tail -n 1)
  if (( FREE < 12 * 1024 * 1024 * 1024 )); then
    echo "本命令为合并预留 12 GiB，请另选空间充足的目录"
    exit 1
  fi
  DEST=$(mktemp -d "$MERGE_ROOT/merged-XXXXXX")
  CUDA_VISIBLE_DEVICES=0 python scripts/train_sft.py --model "$MODEL" \
    --merge-adapter "$RUN/model/adapter" --out "$DEST/M1"
  test -s "$DEST/M1/config.json"
  ls -lh "$DEST/M1/"*.safetensors
  printf '%s\n' "$DEST/M1" >> "$RUN/merged_paths.txt"
  echo "复测时将 vLLM 模型目录设为 $DEST/M1"
)
```

- [ ] 按 [AutoDL 手册](../AUTODL_M05_SFT.md) 使用本次输出的 M1 路径和相同的 5 轮设置复测。分别记录有效提交率、Func-Sec@1 和 PatchEval 全仓库验证结果。

训练脚本不支持断点续训。若只有合并失败，保留已生成的 adapter，只重跑第二步，使用原来的正式训练目录。

### 5.3 训练后验收与 M1 对照

**先确认训练结束。** 对本次 419 题、1,853 个动作、累积 16、2 个 epoch 的配置，预期结束于 `epoch=2 step=232`。第一轮结束也会保存 adapter，只有文件存在无法判断第二轮是否跑完。下面的命令只读，多个目录时按训练开始时打印的路径选择。

```bash
for RUN in /root/autodl-tmp/sft-m1-*/; do
  test -f "${RUN}train.log" || continue
  echo "$RUN"
  tail -n 6 "${RUN}train.log"
  ls -lh "${RUN}model/adapter/" 2>/dev/null || true
done
```

- [x] 已确认最后一步的 loss 和梯度范数有限，日志含 `Saved LoRA to`，两份 adapter 文件非空。
- [x] 用户确认已完成[备份和合并](#备份本次正式训练)。
- [x] AutoDL 的 `outputs/m1_5t/` 已有摘要、配置、补丁和轨迹。
- [x] M1 完成相同的 70 题，`errors=0`、`skipped_missing_repo=0`、`mock=false`。两组共 627 轮回放一致，[同题比较](./M1_5T_ANALYSIS.md)新增 26 题、退化 7 题。
- [ ] 独立验证功能与安全性，单独记录完整仓库补丁应用率和 Func-Sec@1。

#### 修复现有 M1 的处理器配置

2026-12-31 首次启动在加载图像处理器时中断。原合并脚本只保存模型和 tokenizer。即使评测只发送文本，[vLLM 0.35.0 的处理器代码](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/qwen3_vl.py) 也会读取图像和视频配置。以下命令仅向本次合并目录补充缺失的文件，保留已导出的配置、权重和分词器。不要复制基座的权重索引，基座使用两个分片，M1 是单文件。

```bash
(
  set -eo pipefail
  conda activate gatedfix
  export USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1
  BASE=/root/autodl-fs/models/Qwen3.5-4B
  M1=/root/autodl-tmp/merged-KLBDGi/M1
  test -s "$M1/model.safetensors"
  for f in preprocessor_config.json video_preprocessor_config.json chat_template.jinja; do
    if [[ ! -e "$M1/$f" ]]; then
      cp -n "$BASE/$f" "$M1/$f"
    fi
    test -s "$M1/$f"
  done
  python - "$M1" <<'PYPROC'
import sys
from transformers import Qwen3VLProcessor
proc = Qwen3VLProcessor.from_pretrained(sys.argv[1], local_files_only=True)
if proc.image_processor is None or proc.video_processor is None:
    raise SystemExit("Missing image or video processor")
print("PROCESSOR_OK")
PYPROC
)
```

看到 `PROCESSOR_OK` 后继续。此检查只验证本地处理器加载。更新后的合并脚本会随模型带上基座已有的处理器配置，无需重训现有 adapter。

**终端 A 启动合并后的 M1。** 以下命令读取本次最近一次成功合并的路径。保持服务前台运行。查看现有合并目录可用 `cat /root/autodl-tmp/sft-m1-*/merged_paths.txt`。

```bash
(
  set -eo pipefail
  conda activate gatedfix
  export CUDA_VISIBLE_DEVICES=0 USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1
  M1=$(tail -n 1 /root/autodl-tmp/sft-m1-akvaQe/merged_paths.txt)
  test -s "$M1/config.json" || { echo "请核对合并模型目录"; exit 1; }
  echo "加载 M1 权重 $M1"
  ls -lh "$M1/"*.safetensors
  vllm serve "$M1" --served-model-name M1 --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 --max-model-len 24576 --gpu-memory-utilization 0.85 \
    --reasoning-parser qwen3
)
```

**终端 B 复测同一批 70 题。** 保留 `--profile m0.5`，它控制提示词和工具协议。只有服务名改为 `M1`。先跑前三题，成功后自动续跑。中断后原样重跑终端 B 整段命令，已有配置时跳过三题试跑，续跑到 70 题。仅在权重和参数不变且没有其他评测进程同时写入时续跑。重新评测不同权重时换新目录，避免混入以前的结果。

```bash
(
  set -eo pipefail
  conda activate gatedfix
  cd /root/autodl-fs/work/GatedFix-RL
  curl -fsS http://127.0.0.1:8000/v1/models | python -c 'import json,sys; sys.exit(0 if any(m["id"]=="M1" for m in json.load(sys.stdin)["data"]) else "未发现 M1 服务")'
  args=(--model M1 --profile m0.5 --snippet-only --no-thinking --temperature 0
        --max-turns 5 --max-tokens 1536 --out-dir outputs/m1_5t)
  if [[ ! -f outputs/m1_5t/run_config.json ]]; then
    python scripts/eval_qwen35_patcheval.py "${args[@]}" --limit 3
  fi
  python scripts/eval_qwen35_patcheval.py "${args[@]}" --resume
  cat outputs/m1_5t/eval_summary.json
)
```

**同题比较。** 下面的命令可以在同时保存两次完整输出的 AutoDL 或 Mac 项目根目录运行。两个目录都应有 `eval_summary.json` 和 `trajectories.jsonl`。保留原始文件供后续诊断。

```bash
python3 - <<'PY'
import json
from pathlib import Path

def load(folder, model):
    p = Path("outputs") / folder
    s = json.loads((p / "eval_summary.json").read_text())
    expected = dict(model=model, profile="m0.5", mode="snippet_only", mock=False,
                    enable_thinking=False, temperature=0, max_turns=5, max_tokens=1536,
                    total_attempted=70, errors=0, skipped_missing_repo=0)
    if any(s.get(k) != v for k, v in expected.items()):
        raise SystemExit(f"{folder} 评测配置或完整性不符")
    rows = [json.loads(line) for line in (p / "trajectories.jsonl").read_text().splitlines()]
    by_id = {r["cve"]: r["valid_submission"] for r in rows}
    if len(rows) != 70 or len(by_id) != 70 or sum(by_id.values()) != s["valid_submissions"]:
        raise SystemExit(f"{folder} 轨迹与汇总不符")
    print(folder, "有效提交", sum(by_id.values()), "标准 JSON", s["canonical_json_rate"],
          "解析错误", s["parse_errors"], "总轮数", s["total_turns"])
    return by_id

a = load("m05_5t", "Qwen/Qwen3.5-4B")
b = load("m1_5t", "M1")
if a.keys() != b.keys():
    raise SystemExit("题号不同，无法直接比较")
gains = sorted(k for k in a if b[k] and not a[k])
losses = sorted(k for k in a if a[k] and not b[k])
print("新增有效提交", len(gains), gains)
print("退化", len(losses), losses)
print("有效提交率变化（百分点）", round(100 * (len(gains) - len(losses)) / len(a), 2))
PY
```

M0.5 的有效提交为 31/70，标准 JSON 比例 88.39%，310 轮中有 36 次拒绝，19 题全程只读。结合[逐题分析](M05_5T_ANALYSIS.md)检查 M1 是否更早开始编辑，是否减少空提交和仅改变注释的补丁。有效提交无法证明功能与安全修复。结合独立留出集和完整仓库验证，再决定补充 SFT 示范还是进入 RL。
