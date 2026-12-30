# AutoDL 环境、目录与实验进度

更新于 2026-12-30。写训练脚本、评测命令和实验报告前，先核对本页。路径、显卡和文末的 `pip list` 来自用户提供的 AutoDL 信息。实验进度依据本地仓库中的代码、测试和输出记录。当前未直接登录远端核验。

[克隆实例与 SSH 切换](./AUTODL_SSH.md) · [下一步与 SFT 命令](./TODO.md) · [M0.5 推理操作手册](../AUTODL_M05_SFT.md)

## 1. 当前实例

| 项目 | 已知信息 |
|---|---|
| GPU | NVIDIA RTX 6000D × 1。单卡命令使用 `CUDA_VISIBLE_DEVICES=0` |
| Conda 环境 | `conda activate gatedfix` |
| 项目根目录 | `/root/autodl-fs/work/GatedFix-RL` |
| 基座权重目录 | `/root/autodl-fs/models/Qwen3.5-4B` |
| 推理服务名 | 手册使用 `Qwen/Qwen3.5-4B`，启动后以 `/v1/models` 为准 |
| 代码同步 | GitHub 仓库 `junjieli-1997/GatedFix-RL`，本地分支 `main`，远端提交号待核对 |
| 本次试训容器 | `autodl-container-djwyj4ty9l-6c8dd286`，Python 3.11，环境路径 `/root/miniconda3/envs/gatedfix` |
| 环境快照来源 | 容器 `autodl-container-6n4ajh571g-f8adde2e` 中的 `gatedfix` 环境。容器名可能随实例变化 |

新终端从这里开始。训练脚本的 `--model` 传本地模型目录，评测脚本的 `--model` 传 vLLM 服务名。旧文档里的临时盘路径不适用于当前实例。所有仓库相对路径均从项目根目录解析。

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

用户确认了项目和基座的绝对路径。下列项目子目录按本地仓库列出，AutoDL 拉取相同提交后再核对。带「计划」的目录只在对应命令运行后创建。

```text
/root/autodl-fs/
├── models/
│   └── Qwen3.5-4B/                     基座权重、配置和分词器
├── work/
│   └── GatedFix-RL/
│       ├── README.md
│       ├── AUTODL_M05_SFT.md           M0.5 推理服务与复测
│       ├── requirements-sft.txt         LoRA 依赖范围
│       ├── docs/
│       │   ├── AUTODL_ENV.md            当前环境快照
│       │   └── TODO.md                  同步、试训和正式训练命令
│       ├── src/gatedfix/                工具协议、交互环境、验证和奖励
│       ├── scripts/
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
│       │   ├── iter0_seed_tasks.jsonl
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
│           └── m05_5t/                  计划，5 轮对照
├── sft-smoke-er1G7w/                    首次试训，缺少 PEFT，未执行训练步
├── sft-smoke-NqVJ63/                    第二次试训，Hub 内核联网失败
├── sft-smoke-XXXXXX/                    重跑时创建新目录
└── sft-m1-XXXXXX/                       计划，正式训练
```

[TODO](./TODO.md) 使用 `mktemp` 生成每次训练的唯一目录。记录终端打印的实际目录名。目录下的 `train.log` 保存日志，`model/run.json` 保存参数，`model/adapter/` 保存 LoRA。正式训练合并成功后，`M1/` 保存合并模型。GitHub 同步代码、文档和选定的小型数据文件，另行保留权重和训练产物。

## 3. 关键依赖与待核实项

| 用途 | 当前环境快照 |
|---|---|
| PyTorch | torch 2.14.0，torchvision 0.29.2，torchaudio 2.11.1 |
| 推理 | vllm 0.35.0，triton 3.8.0，flashinfer-python 0.7.6.post1 |
| 模型与分词 | transformers 5.25.1，tokenizers 0.23.3，huggingface_hub 2.8.0 |
| 训练与权重 | peft 0.22.0，accelerate 1.16.0，safetensors 0.8.0 |
| GPU 相关 Python 包 | cuda-toolkit 13.0.3.0，nvidia-cuda-runtime 13.0.96，nvidia-cudnn-cu13 9.24.0.43 |
| 数据与接口 | numpy 2.3.5，openai 3.74.1，pip 26.2.2 |

**2026-12-30 依赖变更。** 当前试训容器已通过清华镜像安装 PEFT 0.22.0，后续日志确认导入成功。安装日志显示 torch 2.14.0、transformers 5.25.1 和 kernels 0.19.3 已存在。若重建环境，见 [TODO 第 3 节](./TODO.md#3-检查-gatedfix-环境并补齐依赖)。使用现成 JSONL 和本地权重时无需重建 Parquet 数据或重新下载模型。

第二次试训已通过脚本的 CUDA 和 BF16 检查。驱动版本、显存总量和 PyTorch 编译使用的 CUDA 版本仍待实测。可用下列只读命令核对。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
python -V
python -m pip --version
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
df -h /root/autodl-fs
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
| 实例与模型 | 用户已确认 | 1 张 RTX 6000D，环境和两个绝对路径见第 1 节 |
| M0 片段评测 | 已有结果 | [NoThink](../outputs/m0_qwen35_4b_nothink/eval_summary.json) 和 [Think](../outputs/m0_qwen35_4b_think/eval_summary.json) 各 70 题。按提交、非空补丁、语法通过统计分别为 15 和 16 题 |
| M0.5 工程与本地验证 | 已完成 | 21 项测试通过。[离线回放](../outputs/m05_replay/summary.json) 覆盖 140 条轨迹。145 次历史解析错误中恢复 78 次，67 次编辑通过语法检查，另有 1 次旧调用被拒绝 |
| SFT 试训数据 | 本地已生成 | [34 条 CWE-502 轨迹](../data/sft_pilot_502.jsonl)，共 170 个动作，仅用于验证训练流程 |
| AutoDL 同步、M0.5 新推理 | 待确认 | 记录 Git 提交号及 8 轮、5 轮的 eval_summary.json。离线回放无法给出新推理提交率 |
| 试训数据和分词 | 2026-12-30 AutoDL 已通过 | 34 条轨迹，170 个动作，最长 939 tokens，低于上限 6144。正式数据尚未在 AutoDL 核验分词 |
| 3 步 LoRA 试训 | 2026-12-30 首次尝试中断 | 用户提供的日志显示 `/root/autodl-fs/sft-smoke-er1G7w` 在导入 `peft` 时失败，未加载模型权重，未执行优化步骤。随后已补装 PEFT 0.22.0 |
| 3 步 LoRA 试训 | 2026-12-30 第二次尝试中断 | `/root/autodl-fs/sft-smoke-NqVJ63` 已读取 723/723 个权重项。验证 `kernels-community/activation` 时网络不可达，未执行优化步骤。按 [TODO 第 4 节](./TODO.md#4-现在执行-3-步-lora-试训) 禁用 Hub 内核重试，待确认 step=3 和 adapter 文件 |
| M0.5 训练数据 | 2026-12-30 本地已构建 | [419 条轨迹](../data/sft_train.jsonl)，12 个 CWE 类别、1,853 个动作。已核验参考补丁和功能测试，未用动态安全用例。[构建报告](../data/sft_train.report.json) |
| 正式 SFT 与验证 | 待完成 | AutoDL 同步后先检查真实分词长度，再训练并评测留出集及全仓库修复率 |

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
