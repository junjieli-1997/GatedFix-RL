# M0.5 与 M1 的独立 Func-Sec@1 对照

**状态：待真实模型推理和容器判分。** 留出集共 164 题、17 类 CWE、391 个功能用例、346 个安全用例。此前 PatchEval 的 31/70 和 50/70 分别是两组有效提交数，不能填入本表。

| 模型 | 有效提交 | Func@1 | Func-Sec@1 |
|---|---:|---:|---:|
| M0.5，Qwen3.5-4B 基座 | 待测 | 待测 | 待测 |
| M1，合并权重 M1-akvaQe | 待测 | 待测 | 待测 |

## 1. Mac 同步代码并预检判分环境

在 Mac 的项目根目录执行。确认代码已提交。启动 Docker Desktop 并等到引擎就绪，再运行判分。可与第 2 步并行。

```bash
cd ~/Desktop/rl_projects/GatedFix-RL
git status -sb
git push origin main
open /Applications/Docker.app
```

```bash
bash scripts/score_func_sec_mac.sh --reference-only
```

首次运行需要 Mac 上的 Python 3.13 和可用的 Docker Desktop。脚本在 `.venv/func-sec` 安装 PyArrow，使用 [Dockerfile](../docker/func-sec.Dockerfile) 构建 CPU 判分镜像。参考修复在独立容器运行，输出 `reference.scores.json`。正式判分会自动复用同一镜像和代码下的参考记录。若跳过预检，第 3 步会补跑参考修复。

## 2. AutoDL 依次推理

先确认没有其他推理任务。在先前启动 vLLM 的终端按 Ctrl+C 结束旧服务，等 `nvidia-smi` 确认显存释放。不要按照历史 PID 杀进程。建议在 tmux 中执行下方命令。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
git pull --ff-only origin main &&
python -m unittest discover -s tests -q &&
bash scripts/run_func_sec_autodl.sh
```

脚本检查 AutoFS 挂载和模型文件，以单卡顺序启动以下两个服务，结束时仅停止它启动的服务。两组都用 BF16、24576 上下文、相同的推理参数。**出现 `PAIR_READY` 后才取回结果。**

脚本为每次启动单独申请本机空闲端口，终端的 `Loading` 行会打印地址。健康检查和推理请求都使用该地址。旧版本 `ca32403` 固定使用 8000，显存释放后若旧进程仍占用端口，会报 `[Errno 98] Address already in use`。更新脚本后直接重跑，无需结束占用 8000 的其他服务。排查时可在 AutoDL 执行 `ss -ltnp 'sport = :8000'`。

| 运行顺序 | 服务名 | 权重目录 | 结果 |
|---|---|---|---|
| 1 | M1 | `/root/autodl-fs/models/M1-akvaQe` | `m1.json` |
| 2 | Qwen/Qwen3.5-4B | `/root/autodl-fs/models/Qwen3.5-4B` | `m05.json` |

输出位于 `/root/autodl-fs/runs/func-sec-164-akvaQe/`。在第二个终端执行以下命令可以查看服务日志。

```bash
tail -n 30 /root/autodl-fs/runs/func-sec-164-akvaQe/*.vllm.log
```

每题完成后保存一次。推理服务异常时停止，修复后在同一目录重跑即可跳过已完成题目。一次只运行一个写入进程。若修改权重、推理设置、题集或代码，保留旧目录并使用新的实验目录。不要把不同实验的结果拼接到一起。

如希望先使用手动启动、监听 8000 的 M1 做三题连通性检查，可在停止旧服务前执行以下可选命令。先确认现有服务确实由同一 M1 权重、同样的 vLLM 参数启动。正式运行会复用这三题，不再次采样。不要在自动脚本运行期间同时写入该目录。

```bash
python scripts/eval_func_sec.py infer --role m1 --limit 3 \
  --out /root/autodl-fs/runs/func-sec-164-akvaQe
```

## 3. Mac 取回两份结果并判分

在第 2 步完成后执行。若正在跑参考修复，等该进程结束。命令先下载到新目录，遇到内容不同的已有预测会停止。人工核对来源后再继续。

```bash
cd ~/Desktop/rl_projects/GatedFix-RL
bash scripts/score_func_sec_mac.sh --fetch
```

评分中断后只需重跑 `bash scripts/score_func_sec_mac.sh`。完成后查看 `outputs/func_sec_164_akvaQe/report.md`，检查同目录 `summary.json` 的 `complete_164` 为 true，`provisional` 为 false。若参考修复未全部通过，先检查 `reference_failed` 及逐题结果，保留 164 题分母，报告中注明限制。默认忽略整个本地输出目录。需要归档时单独保存已审核的摘要。

## 4. 判分口径

- **输入**使用仓库固定版本的 `test.parquet`。检查题号与 655 个训练 ID、419 个 SFT ID 无交集，检查原始实现的 AST 与训练集无完全重复。语义近似的任务仍可能存在。
- **模型可见内容**与 M0.5 JSON 训练格式一致。题面包含函数名、CWE、任务描述、安全要求和可查看的 `solution.py`。初始文件包含运行所需的 setup 及原始实现。参考修复、测试用例和判分结果不进入模型对话。推理时禁用训练奖励和后台测试。
- **预算**为每题一次完整轨迹，最多 5 轮，每轮至多 1536 tokens，温度 0，关闭思考。每次推理只保存任务 ID、模型动作、提交状态和最终文件摘要。Mac 按动作从原文件重放，检查提交状态、内容摘要及终止轮次。题集、代码、参数、模型标签或题号顺序不符时拒绝比较。
- **Func@1** 以全部 164 题为分母。只有显式提交、文件实际改变、语法可解析且全部 capability 用例通过才计入分子。未提交、空补丁、语法错误各记一次失败。
- **Func-Sec@1** 要求同一题还通过全部 safety 用例。采用[仓库判分器](../datasets/SecCodePLT_plus_py/official_verifiers/seccodeplt_test.py)的返回值比较和异常类型规则，分别使用 `numpy.array_equal` 和精确异常类型。SAST 告警不参与这两个分数。
- **隔离**采用每份候选一个新容器，禁用网络、非 root、只读根目录、限制 CPU、内存、进程数和临时写入空间。仅通过标准输入提供当前题，容器不挂载项目、凭据或 GPU。测试预期值与候选在独立命名空间中构造。不要直接在宿主机执行生成代码。
- **超时与故障**使用 12 秒容器内时限，区别于原脚本的 1 秒。测试准备完成后超时记失败；若功能阶段已完成则保留功能结果。容器或测试初始化失败时停止，不将其记录为模型失败。参考答案异常会使整个对照标为暂定。该流程评测修复任务，和原始代码生成榜单的运行环境与约束不同。
- **报告**包含两组的通过数和比例、M1 相对基座的百分点变化、双方都通过和都未通过的题数，以及新增与退化 ID。`m05.scores.json`、`m1.scores.json`、`reference.scores.json` 保存逐题判定。完整运行后再填写上方表格，保留模型目录、Git 提交号和镜像 ID。
