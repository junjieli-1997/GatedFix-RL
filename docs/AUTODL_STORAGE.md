# AutoDL 一次迁移，后续同地区实例复用

**2026-12-31 共享盘已写入 8.9G，文件内容校验结果待确认。** 新容器 `autodl-container-dzzg56jhs5-2d52b946` 上，`/root/autodl-fs` 是指向 `/autodl-fs/data` 的软链接。该目标显示为 `AutoFS:fswestbfourth1344724`、`fuse.autofs`、可读写，容量 200G，已用 8.9G，可用 192G。已看到两个模型分片、项目父目录和三个试训目录。无需重跑复制，请从[只读复查](#只读复查)继续，保留中转备份。

**迁移前的历史状态。** 2026-12-30 的实例上，`findmnt -T /root/autodl-fs` 显示 `/ overlay`，这个目录里的文件在系统盘。模型占 8.8G，根分区只剩 4.6G。`/root/autodl-tmp` 是单独挂载的 XFS 数据盘，容量要单独检查。不要在根分区再复制一份模型。

| 内容 | 建议保存方式 | 新实例如何使用 |
|---|---|---|
| 基座模型、项目及原有试训目录 | 将现有 `/root/autodl-fs/` 内容复制到同地区文件存储 | 自动挂载，沿用原路径 |
| Python 3.11、Conda 环境 gatedfix、PyTorch、vLLM、PEFT | 保存系统盘为私人镜像 | 创建实例时选择该镜像 |
| 训练日志、LoRA adapter | 从训练目录另存到共享存储，重要成果再下载到 Mac | 从共享目录读取 |
| 临时训练输出、可重建的合并模型 | 空间足够时放 `/root/autodl-tmp` | 释放前备份需要保留的文件 |

[AutoDL 文件存储](https://www.autodl.com/docs/fs/) 在同地区支持该服务的实例间共享。按官方说明，目前免费额度为 20 GB，超出按当日最大使用量计费。先在控制台确认地区、权限和可用额度。[私人镜像](https://www.autodl.com/docs/image/) 保存整个系统盘，可能包含凭据和挂载点下原有的本地文件，请勿公开分享。文件存储只负责数据，系统环境另外保存。

## 1. 挂载前备份

在**原 AutoDL 实例的 Bash 终端**执行。暂停训练、评测、文件同步和 Git 写入，关闭远程编辑器的自动保存。检查目录内的隐藏文件、密钥、项目配置和符号链接。只迁移希望同账号、同地区实例共享的内容。下面按当前布局备份整个 `/root/autodl-fs/`，包括 `.git` 和未提交文件。不会备份整个 `/root` 或数据盘上的其他目录。

```bash
cd /root
findmnt -T /root/autodl-fs
findmnt -T /root/autodl-tmp
df -hT /root/autodl-fs /root/autodl-tmp
du -sh /root/autodl-fs
ls -la /root/autodl-fs/
command -v rsync
```

下方使用 rsync。若缺失，在 Debian/Ubuntu 环境中可用 `apt-get update && apt-get install -y rsync`。如数据盘空间不足，请先备份到 Mac 或扩容，切勿直接重启挂载。符号链接按链接本身复制，若模型依赖目录外的缓存，需另行备份实际权重。

```bash
(
  set -eo pipefail
  cd /root
  SRC=/root/autodl-fs
  TMP=/root/autodl-tmp
  BACKUP="$TMP/gatedfix-before-fs"
  command -v rsync
  test "$(findmnt -n -o TARGET -T "$SRC")" = / || { echo "源目录挂载已变化，请检查"; exit 1; }
  mountpoint -q "$TMP" || { echo "临时数据盘未挂载"; exit 1; }
  test -s "$SRC/models/Qwen3.5-4B/config.json"
  test -s "$SRC/work/GatedFix-RL/scripts/train_sft.py"
  NEED=$(du -sb --apparent-size --count-links "$SRC" | cut -f1)
  FREE=$(df -B1 --output=avail "$TMP" | tail -n 1)
  (( FREE > NEED + 1024*1024*1024 )) || { echo "中转盘空间不足或余量不足 1 GiB"; exit 1; }
  mkdir -m 700 "$BACKUP"
  rsync -aH --info=progress2 "$SRC/" "$BACKUP/"
  CHECK=$(rsync -rlnci "$SRC/" "$BACKUP/")
  test -z "$CHECK" || { printf '%s\n' "$CHECK"; exit 1; }
  echo "STAGE_OK $BACKUP"
)
```

只有看到 `STAGE_OK` 才继续。上面用 `mkdir` 防止复用已有备份。复制中断时保留源和副本，先检查差异。校验会重新读取文件，可能需要几分钟。**不要释放实例**，中转数据盘随实例释放而清空。若关机后原机 GPU 被占用，可按[同地区克隆说明](https://autodl.com/docs/migrate_instance_2/)克隆并勾选拷贝数据盘，等数据盘复制完成，核对中转副本。

## 2. 开通文件存储并复用环境

1. 确认本地区支持文件存储，原实例已完成备份。关机，保留实例。需要复用 Conda 环境时，在实例「更多操作」中选择「保存镜像」，等待保存完成，并在「镜像」菜单确认可用。
2. 控制台 → 文件存储 → 选择**原实例所在地区** → 初始化。若已经初始化，检查「账号 → 设置 → 文件存储」的挂载状态和子账号权限。已初始化的存储无需重建。
3. 开启**原实例**，重新 SSH 登录。新挂载可能遮住原系统盘目录里的文件。挂载成功不代表旧文件自动导入，也不会自动释放系统盘空间。

```bash
cd /root
findmnt -T /root/autodl-fs
df -hT /root/autodl-fs /root/autodl-tmp
ls -la /root/autodl-fs/
du -sh /root/autodl-tmp/gatedfix-before-fs
```

核对 `TARGET` 与 `readlink -f /root/autodl-fs` 一致，且控制台确认挂载的是该地区的文件存储。检查目录内容时保留末尾的斜杠。如果仍是 `/ overlay`，停在这里。检查地区支持情况、初始化和挂载权限。不要把中转副本写回根分区。

## 3. 复制到实际挂载的共享目录

暂停其他实例对同一路径的写入。命令跳过已存在的文件，遇到同名内容不同的情况会在校验时列出差异。若共享盘已有另一份同名项目，先分开保存并核对版本，避免合并两个不同的 Git 工作区。

```bash
(
  set -eo pipefail
  cd /root
  SRC=/root/autodl-tmp/gatedfix-before-fs
  DST=$(readlink -f /root/autodl-fs)
  command -v rsync
  ls -lah "$DST/"
  test "$(findmnt -n -o TARGET -T "$DST")" = "$DST"
  test "$(findmnt -n -o FSTYPE -T "$DST")" = fuse.autofs
  test -w "$DST"
  test -d "$SRC/work/GatedFix-RL/.git"
  test -s "$SRC/models/Qwen3.5-4B/config.json"
  test -s "$SRC/work/GatedFix-RL/scripts/train_sft.py"
  test -s "$SRC/work/GatedFix-RL/data/sft_v2_100.jsonl"
  ls -lh "$SRC/models/Qwen3.5-4B/"*.safetensors
  if test -e "$DST/work/GatedFix-RL" || test -e "$DST/models/Qwen3.5-4B"; then
    echo "已有同名项目或模型，停止自动复制。请先核对已有内容。"
    exit 1
  fi
  rsync -rl --ignore-existing --info=progress2 "$SRC/" "$DST/"
  CHECK=$(rsync -rlnci "$SRC/" "$DST/")
  test -z "$CHECK" || { printf '%s\n' "$CHECK"; exit 1; }
  echo "SHARED_COPY_OK"
)
```

这一步只递归复制文件和软链接，不要求共享盘保留本地属主、时间戳和硬链接。校验读取两边文件内容，期间可能没有进度输出。若复制中断，先确认已存在的目标目录确实是本次迁移生成的，再用相同源和目标续传缺失文件。若有差异或报错，保留中转副本，不自动覆盖或删除文件。看到 `SHARED_COPY_OK` 后执行第 4 节。若文件存储还存在额外文件，校验不会要求删除它们。原系统盘中的旧文件可能仍占用空间，切勿在挂载后删除 `/root/autodl-fs` 试图清理底层系统盘。

### 只读复查

若之前已看到 `SHARED_COPY_OK`，可以直接进入第 4 节。若未看到，暂停对两边目录的写入，在运行 Git 命令或启动训练之前做以下单向内容比对。此命令不会修改任何文件，读取两边模型需要一些时间。

```bash
(
  set -eo pipefail
  SRC=/root/autodl-tmp/gatedfix-before-fs
  DST=/root/autodl-fs
  test "$(findmnt -n -o FSTYPE -T "$DST")" = fuse.autofs
  test -s "$SRC/models/Qwen3.5-4B/config.json"
  test -s "$SRC/work/GatedFix-RL/scripts/train_sft.py"
  CHECK=$(rsync -rlnci "$SRC/" "$DST/")
  test -z "$CHECK" || { printf '%s\n' "$CHECK"; exit 1; }
  echo SHARED_COPY_OK
)
```

如列出差异，先区分新改动与缺失文件，保留两份数据。

## 4. 以后每次新建实例

选择同一地区支持文件存储的主机，选择已保存的私人镜像，开机后按 [SSH 手册](AUTODL_SSH.md) 切换连接。第一次建议在另一台同地区实例验证下列命令后，再决定是否释放旧实例。避免多台机器对同一 Git 工作区同时执行切换分支、拉取或训练写入。

```bash
(
  set -eo pipefail
  test "$(findmnt -n -o FSTYPE -T /root/autodl-fs)" = fuse.autofs || { echo "请核对文件存储挂载"; exit 1; }
  findmnt -T /root/autodl-fs
  df -hT /root/autodl-tmp
  nvidia-smi
  conda env list
  conda activate gatedfix
  cd /root/autodl-fs/work/GatedFix-RL
  git status -sb
  git rev-parse --short HEAD
  ls -lh /root/autodl-fs/models/Qwen3.5-4B/*.safetensors
  python -c 'import torch, peft, transformers; print(torch.__version__, peft.__version__, transformers.__version__)'
  USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 python scripts/train_sft.py --check-tokenizer \
    --model /root/autodl-fs/models/Qwen3.5-4B --data data/sft_v2_100.jsonl --max-length 6144
)
```

相同数据和分词器应显示 `Decisions: 1853 longest: 1380`。若未使用原镜像，先确认已安装所需依赖。分词检查不会加载全部模型权重。

## 5. 后续每次训练完成后

写入 `/root/autodl-tmp` 的结果不会自动同步。训练成功后，在 AutoDL 终端执行以下命令，输入本次 `sft-v2-XXXXXX` 的完整目录。将 adapter、参数、日志和版本等一起备份到单独的新目录。合并模型在另一个目录中，不包含在这份备份内。

```bash
(
  set -eo pipefail
  test "$(findmnt -n -o FSTYPE -T /root/autodl-fs)" = fuse.autofs
  read -r -p "输入训练输出目录 " RUN
  test -s "$RUN/model/adapter/adapter_config.json"
  test -s "$RUN/model/adapter/adapter_model.safetensors"
  DEST=/root/autodl-fs/runs/$(basename "$RUN")
  mkdir -p /root/autodl-fs/runs
  mkdir "$DEST"
  rsync -rl "$RUN/" "$DEST/"
  CHECK=$(rsync -rlnci "$RUN/" "$DEST/")
  test -z "$CHECK" || { printf '%s\n' "$CHECK"; exit 1; }
  echo "已校验 $DEST"
)
```

根据 [AutoDL 数据保留规则](https://autodl.com/docs/instance_data/)，实例释放后本地数据无法恢复。确认备份可读后再释放实例。
