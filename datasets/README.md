# Python 安全代码与漏洞修复数据集总览

当前仅使用 SecCodePLT+ 训练。其他语料保留为原始资料或独立评测集。[当前划分](../docs/SECCODEPLT_V2.md)与[训练入口](../docs/SFT_V2_100.md)优先。

> 下载与筛选日期：2026-12-14 ｜ 所有子集均已严格过滤为 **Python-only**（不含 C/C++、Go、JavaScript 或 APPS+ 算法题）。

---

## 1. 数据集目录结构与规模

| 目录 | 来源 | 用途定位 | 语言校验 | 内容清单 |
|---|---|---|---|---|
| **[SecCodePLT_plus_py/](./SecCodePLT_plus_py)** | `yaof20/ReaL` (`fengyao1909/SecCodePLT_Plus`) | **RL 训练集 + 独立验证/消融集**（改装为修复任务） | 100% Python | `train.parquet` (1,053 KB)、`test.parquet` (350 KB)、`sft_train.parquet` (759 KB)、`sft_test.parquet` (240 KB)、`templates/`、`official_verifiers/`（含 ReaL 官方 17-CWE 静态检测器 `seccodeplt_detector.py` 与测试执行器 `seccodeplt_test.py`） |
| **[SafeSQL_py/](./SafeSQL_py)** | `yaof20/ReaL` (`fengyao1909/SafeSQL`) | **RL 训练集（SQL 注入专项）**（改装为修复任务） | 100% Python | `train.parquet` (1,333 KB)、`test.parquet` (371 KB)、`official_verifiers/`（含 ReaL 官方 `sql_injection/` 污点/AST 检测器与 `sql_utils.py`） |
| **[CWEval_py/](./CWEval_py)** | `Co1lin/CWEval` (`benchmark/core/py/`) | **RL 训练集 / OOD 验证补充**（自带功能+安全双动态测试） | 100% Python（已剔除 C/C++/JS/Go） | **25 个** `*_task.py` + **25 个** `*_test.py`（共 50 个 Python 基准文件）+ `summary.json` |
| **[PatchEval_py/](./PatchEval_py)** | `ByteDance/PatchEval` (`patcheval_verified.json`) | **原生真实 CVE 修复主评测集（OOD, `S-Loc`）** | 100% Python（已剔除 83 Go + 77 JS） | `patcheval_verified_python.json`（**70 个真实 Python CVE**，484 KB）+ `summary.json` |

---

## 2. `PatchEval_py`（70 例真实 Python CVE）高频 CWE 分布

实测统计（见 [PatchEval_py/summary.json](./PatchEval_py/summary.json)），共覆盖 **28 个 CWE**，与训练集（`SecCodePLT+` / `SafeSQL` / `CWEval`）的核心 CWE 高度重合：
- **Path Traversal (`CWE-22` / `CWE-73`)**：15 例
- **Code / Command Injection (`CWE-94` / `CWE-77` / `CWE-78`)**：11 例
- **Open Redirect (`CWE-601`)**：6 例
- **Improper Authorization / Privilege (`CWE-285` / `CWE-250` / `CWE-269`)**：6 例
- **SQL Injection (`CWE-89`)**：5 例
- **Information Exposure (`CWE-200`) / Improper Authorization (`CWE-863`)**：各 4 例

> **说明**：`PatchEval_py/` 中存放的是轻量级任务元数据 JSON（含 `cve_id`、`cve_description`、`cwe_info`、`repo`、`vul_func`、`image_url` 等）。其 70 个对应的 Docker 验证镜像（约 150 GB）建议在 **CPU Docker 服务器**上使用 [patcheval_iter0_triage.py](../scripts/patcheval_iter0_triage.py) 生成的脚本按需拉取与抽源码，避免占满本地磁盘。

---

## 3. Parquet 读取提示

`SecCodePLT_plus_py/` 和 `SafeSQL_py/` 保留了官方原版 `.parquet` 格式（训练端 `verl` 可直接加载）。如需在本机直接查看行内容，安装 `pyarrow` 或 `pandas` 即可：
```bash
pip install pyarrow pandas
python3 -c "import pandas as pd; df = pd.read_parquet('datasets/SecCodePLT_plus_py/train.parquet'); print(df.shape, df.columns.tolist())"
```
