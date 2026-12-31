# Mac 与 AutoDL 同步到 GitHub

## 本次 M1 同步

2026-12-31 清点时，AutoDL 位于 `379b4c5`，只有两个目录下的 8 个未跟踪文件。Mac 位于其直接后继 `7567788`，另有代码、测试、文档和 M0.5 基线。两端的 `origin/main` 都是本地缓存。**这次只执行 A 到 C，无需走后面的双分支流程。** 等评测写完，逐段执行，遇到错误先停下。

### A. Mac 下载并核对

确认 SSH 别名 `autodl` 指向当前实例。在 Mac 终端执行。下载到临时目录，逐字节比对已有的 M0.5 基线，避免覆盖。若基线不同，保留两份并核对实验来源。若已下载 M1，对比现有目录即可。

```bash
(
  set -e
  cd ~/Desktop/rl_projects/GatedFix-RL
  test "$(git branch --show-current)" = main
  git diff --cached --quiet
  git fetch origin
  git merge-base --is-ancestor origin/main HEAD
  TMP=$(mktemp -d)
  echo "下载目录 $TMP"
  for name in m05_5t m1_5t; do
    scp -o ForwardAgent=no -r "autodl:/root/autodl-fs/work/GatedFix-RL/outputs/$name" "$TMP/"
  done
  diff -qr outputs/m05_5t "$TMP/m05_5t"
  if test -e outputs/m1_5t; then
    diff -qr outputs/m1_5t "$TMP/m1_5t"
  else
    cp -R "$TMP/m1_5t" outputs/
  fi
  cat outputs/m1_5t/eval_summary.json
  git status -sb -uall
)
```

若 `git merge-base` 返回非零，先用 `git log --oneline --left-right HEAD...origin/main` 检查 GitHub 新提交。不要强推。下载后按 [TODO 第 5.3 节](./TODO.md#53-训练后验收与-m1-对照)的“同题比较”检查是否覆盖相同的 70 题。检查配置、补丁和轨迹是否适合在该仓库共享。

### B. Mac 提交并推送

如果结果和代码在 Mac 已经提交，先运行 `git status -sb` 和 `git log -1 --oneline`。确认是预期提交且工作区干净，直接执行 `git push origin main`，成功后转到 C。

以下清单只包含本次改动。先检查暂存区和测试结果。

```bash
cd ~/Desktop/rl_projects/GatedFix-RL
git add -- AUTODL_M05_SFT.md docs/AUTODL_ENV.md docs/AUTODL_SSH.md \
  docs/AUTODL_STORAGE.md docs/GIT_SYNC.md docs/M05_5T_ANALYSIS.md \
  docs/m05_5t_cases.csv docs/M1_5T_ANALYSIS.md docs/m1_5t_cases.csv \
  docs/TODO.md scripts/train_sft.py \
  scripts/analyze_sft_baseline.py tests/test_sft.py \
  outputs/{m05_5t,m1_5t}/{eval_summary.json,run_config.json,patches.jsonl,trajectories.jsonl}
git diff --cached --stat
git status -sb -uall
python3.13 -B -m unittest discover -s tests -q
```

确认 8 个评测文件都在清单中，测试通过且没有权重或敏感信息，再执行以下命令。记下最后的提交号。

```bash
git commit -m "Record M0.5 and M1 evaluations and preserve processor files on merge" &&
git push origin main &&
git rev-parse HEAD
```

### C. AutoDL 核对 GitHub 副本后快进

直接拉取可能被同名未跟踪文件阻止。在 AutoDL 执行以下命令。先获取远端提交，确认可以快进、8 个文件内容逐一相同，再把原目录移到共享盘的独立备份目录。任一文件缺失或不同都会在移动之前停止。若实例需要临时 GitHub 认证，按 [SSH 指南第 5.3 节](./AUTODL_SSH.md)连接可信实例后执行本段。

```bash
(
  set -eo pipefail
  cd /root/autodl-fs/work/GatedFix-RL
  test "$(git branch --show-current)" = main
  git diff --quiet
  git diff --cached --quiet
  test -z "$(git ls-files -- outputs/m05_5t outputs/m1_5t)"
  git fetch origin main
  TARGET=$(git rev-parse FETCH_HEAD)
  git merge-base --is-ancestor HEAD "$TARGET"
  for f in outputs/{m05_5t,m1_5t}/{eval_summary.json,run_config.json,patches.jsonl,trajectories.jsonl}; do
    echo "核对 $f"
    git cat-file blob "$TARGET:$f" | cmp - "$f"
  done
  BACKUP=$(mktemp -d /root/autodl-fs/eval-backup-XXXXXX)
  echo "原始评测备份 $BACKUP"
  mv outputs/m05_5t outputs/m1_5t "$BACKUP/"
  git merge --ff-only "$TARGET"
  git rev-parse HEAD
  git status -sb
)
```

两端提交号应一致，AutoDL 的 `git status -sb` 应只显示分支信息。共享盘已看到 496M LoRA，`models/` 下只看到基座。若要保存合并后的 8.5G M1，释放实例前另做下方第 2 节的可选备份。

---

## 两端都修改了源码时

以下是备用流程。AutoDL 先在本地分支提交，Mac 通过现有的 `autodl` SSH 别名直接读取该分支，合并后统一推送。这样 AutoDL 无需 GitHub 写权限。两边修改同一段代码时仍可能冲突，保留两份提交就可以在 Mac 上逐项处理。

## 1. 两端先清点改动

Mac 在 `~/Desktop/rl_projects/GatedFix-RL`，AutoDL 在 `/root/autodl-fs/work/GatedFix-RL`。分别进入项目目录执行以下命令。等评测进程写完文件再提交，同一个共享目录只用一个实例操作 Git。

```bash
git status -sb -uall
git branch -vv
git diff --stat
git diff --cached --stat
git log -3 --oneline
```

下面假设双方都在 `main`，没有未完成的合并或 rebase，暂存区为空。若有已暂存内容，先核对其用途。分支名用于本次同步，下次换新名字。**逐段执行，任何一步失败先停下，不要直接 pull、强推或清理工作区。**

| 内容 | 保存位置 |
| --- | --- |
| 文档、源代码、测试、数据构造脚本 | GitHub |
| `outputs/m05_5t/` 和 `outputs/m1_5t/` | 提交评测摘要和配置。小型补丁和轨迹经检查可公开或可在该仓库共享后再提交 |
| 基座、LoRA、日志、环境快照 | 共享盘 `/root/autodl-fs/models/Qwen3.5-4B/` 和 `/root/autodl-fs/runs/sft-m1-akvaQe/` |
| 合并后的 M1 | 当前在 `/root/autodl-tmp/merged-KLBDGi/M1/`。需要保留原样时，释放实例前按第 2 节另存共享盘 |

这几个权重目录均在 Git 工作区外。仓库也已忽略 `*.safetensors`、`*.bin`、`*.pt` 和 `models/`。避免 `git add .` 或强制添加权重。提交前检查配置、轨迹和日志里是否有密钥、个人信息或不能共享的代码。需要排除轨迹时，两端都只选摘要和配置，并把其余文件单独归档。

## 2. AutoDL 保存实验

确认共享盘已挂载、备份中的 adapter 存在。运行目录的 `commit.txt` 记录训练版本。若只在合并模型目录补过处理器配置，Git 不会显示源码变更。

```bash
cd /root/autodl-fs/work/GatedFix-RL
df -hT /root/autodl-fs
ls -lh /root/autodl-fs/runs/sft-m1-akvaQe/model/adapter/
cat /root/autodl-fs/runs/sft-m1-akvaQe/commit.txt
du -sh outputs/*
```

可选操作。若要保留这次实际推理用的完整模型，确认共享盘空间足够后执行。命令跳过同名文件并校验内容，出现差异时保留原目录继续核对。

```bash
(
  set -e
  test "$(findmnt -n -o FSTYPE -T /root/autodl-fs)" = fuse.autofs
  SRC=/root/autodl-tmp/merged-KLBDGi/M1
  DST=/root/autodl-fs/models/M1-akvaQe
  test -s "$SRC/model.safetensors"
  test -s "$SRC/preprocessor_config.json"
  mkdir -p "$DST"
  rsync -rl --ignore-existing "$SRC/" "$DST/"
  CHECK=$(rsync -rlnci "$SRC/" "$DST/")
  test -z "$CHECK" || { printf '%s\n' "$CHECK"; exit 1; }
  echo "BACKUP_OK $DST"
)
```

核对第 1 节的清单后，在 AutoDL 创建分支。下方命令只选代码目录中已跟踪的修改和删除，以及两个评测目录中的指定文件。若有新脚本或其他需要的文件，单独用 `git add -- 文件路径` 补上。若评测目录名不同，按实际路径调整。

```bash
git switch -c sync/autodl-m1
git add -u -- scripts src tests
for dir in outputs/m05_5t outputs/m1_5t; do
  for file in eval_summary.json run_config.json patches.jsonl trajectories.jsonl; do
    if test -f "$dir/$file"; then git add -- "$dir/$file"; fi
  done
done
git diff --cached --stat
git status -sb -uall
```

确认清单无误后执行。若没有任何仓库改动，跳过 commit，保留该分支供 Mac 读取。若有意保留未跟踪的本地文件，确保它们不会和即将拉取的文件同名。

```bash
git commit -m "Record AutoDL M1 evaluation and code changes"
git status -sb
git rev-parse HEAD
```

## 3. Mac 保存本机改动

本次 Mac 也改了训练脚本和测试。以下按本次文件清单选择，包含从 AutoDL 下载的 M0.5 基线。双方提交的同路径文件内容一致时 Git 会自动合并。

```bash
cd ~/Desktop/rl_projects/GatedFix-RL
git switch -c sync/mac-m1
git add -- AUTODL_M05_SFT.md docs/AUTODL_ENV.md docs/AUTODL_SSH.md \
  docs/AUTODL_STORAGE.md docs/GIT_SYNC.md docs/M05_5T_ANALYSIS.md \
  docs/m05_5t_cases.csv docs/TODO.md scripts/train_sft.py \
  scripts/analyze_sft_baseline.py tests/test_sft.py
git add -- outputs/m05_5t/{eval_summary.json,run_config.json,patches.jsonl,trajectories.jsonl}
git diff --cached --stat
git status -sb -uall
```

确认清单后提交。开始合并前确保需要保留的修改都已提交。

```bash
git commit -m "Document M1, analyze M0.5 and preserve processor files on merge"
git status -sb
```

## 4. Mac 合并、验证和推送

先确认 SSH 别名指向当前实例。第二次 fetch 通过 SSH 读取 AutoDL 的 Git 提交，不会复制工作区中的未提交文件。核对下方 AutoDL 提交号与第 2 节一致。

```bash
git fetch origin
git -c core.sshCommand='ssh -a' fetch autodl:/root/autodl-fs/work/GatedFix-RL \
  refs/heads/sync/autodl-m1:refs/remotes/autodl/sync/autodl-m1
git rev-parse refs/remotes/autodl/sync/autodl-m1
git diff --stat sync/mac-m1 refs/remotes/autodl/sync/autodl-m1 -- scripts src tests outputs
```

以 GitHub 的最新主分支为起点，依次合并。两份原始分支均保留。

```bash
git switch --no-track -c integrate/m1 origin/main &&
git merge --no-edit sync/mac-m1 &&
git merge --no-edit refs/remotes/autodl/sync/autodl-m1
```

**若有冲突**，用 `git diff --name-only --diff-filter=U` 列出文件。在 VS Code 逐项合并，尤其检查 `scripts/train_sft.py` 是否保留了处理器配置复制逻辑。评测文件有差异时，先确认对应运行，两个不同实验要分目录保留，避免逐行拼接 JSONL。处理完每个文件执行 `git add -- 文件路径`，再执行 `git merge --continue`。若第一次合并发生冲突，解决后还要执行第二条 merge。需要撤销当前合并时用 `git merge --abort`。

检查将要推送的提交、文件大小和测试结果。两条祖先检查都成功才说明双方提交都已纳入。

```bash
git log --oneline origin/main..HEAD
git diff --stat origin/main HEAD
git rev-list --objects origin/main..HEAD | git cat-file --batch-check='%(objectsize) %(rest)' | sort -rn | head
git merge-base --is-ancestor sync/mac-m1 HEAD &&
git merge-base --is-ancestor refs/remotes/autodl/sync/autodl-m1 HEAD &&
python3.13 -B -m unittest discover -s tests -q
git status -sb
```

确认在 `integrate/m1`、工作区干净、检查通过且没有大文件或敏感信息，才更新主分支。

```bash
git switch main &&
git merge --ff-only integrate/m1 &&
git push origin main &&
git rev-parse HEAD
```

若推送提示 `fetch first`，说明又有人更新了 GitHub。在 Mac 的 `main` 上执行 `git fetch origin` 和 `git merge --no-edit origin/main`，解决冲突并重新测试后再推送。不要使用 `--force`。

## 5. AutoDL 快进到同一个提交

Mac 推送成功后，在 AutoDL 确认没有新的改动，再执行以下命令。

```bash
cd /root/autodl-fs/work/GatedFix-RL
git switch main &&
git pull --ff-only origin main &&
git rev-parse HEAD &&
git status -sb
```

如果 AutoDL 没有 GitHub 读取权限，先确认 AutoDL 已切回 `main`，再从 Mac 按 [SSH 第 5.3 节](./AUTODL_SSH.md#53-可选--从-mac-临时转发-ssh-agent)临时授权拉取。对比两端 `git rev-parse HEAD` 和 GitHub 的 `git ls-remote origin refs/heads/main`，三个提交号应相同。权重备份需要单独核验。

## 日常协作

- 每次开工前先检查 `git status -sb`，在干净的 `main` 上执行 `git pull --ff-only origin main`。
- Mac 负责文档、代码整合和发布。AutoDL 负责训练评测，必须临时改代码时先开实验分支。双方都有改动时重复上面的流程，换用新的分支名。
- 每次实验使用独立目录，例如 `outputs/m1_5t_akvaQe/`。保留运行参数、训练提交号、实际评测版本和共享盘路径。避免两个实例同时写同一个工作区或结果目录。
