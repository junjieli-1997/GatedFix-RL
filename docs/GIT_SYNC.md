# 两台 Mac 与 AutoDL 的日常协作

两台 Mac 均可接手工作。GitHub 保存审核后的正式版本，AutoDL 使用同一个计算环境。另见 [Agent 工作约定](../AGENTS.md)、[SSH 换机](AUTODL_SSH.md) 和 [共享存储](AUTODL_STORAGE.md)。

## 1. 每台 Mac 各自配置一次

每台 Mac 使用自己的 SSH 密钥，将各自的公钥授权到实例。两端都将当前实例命名为 `autodl`。换实例时两端分别核对主机、端口、公钥授权和主机指纹。Git remote 位于每个克隆自己的配置中，另一台 Mac 需要单独设置。

在本机项目目录检查已有配置，`origin` 应指向 GitHub。仅当缺少 `autodl` 时执行添加命令。若已有同名 remote，先核对路径，不要直接覆盖。

```bash
git status -sb
git remote -v
ssh -a autodl 'hostname && git -C /root/autodl-fs/work/GatedFix-RL status -sb'
git remote add autodl autodl:/root/autodl-fs/work/GatedFix-RL
```

这里的 `autodl` 仅用于 Mac 取回远端提交。不要向 AutoDL 已检出的工作分支直接 push。实例无需保存 GitHub 写入密钥。AutoDL 的 `origin` 拉取地址为 `https://github.com/junjieli-1997/GatedFix-RL.git`。若读取失败，先检查仓库可见性和地址。

## 2. Mac 开发，另一台 Mac 或 AutoDL 接收

每次换机先查当前分支、改动和远端差异。以下命令从各自的项目根目录执行。AutoDL 上先完成第 4 节的运行检查，确认没有任务依赖待更新的工作区。

```bash
git status -sb
git fetch origin main && git log --oneline --left-right HEAD...origin/main
```

确认当前为干净的 main 且没有本地独有提交时执行以下命令。若 fetch 失败，不要用缓存结果判断同步成功。

```bash
test "$(git branch --show-current)" = main &&
test -z "$(git status --porcelain)" &&
git pull --ff-only origin main &&
git rev-parse HEAD &&
git status -sb
```

开发完成后在负责发布的 Mac 上运行测试、按路径暂存、检查 `git diff --cached`、提交，获准发布后再 `git push origin main`。另一台 Mac 和空闲的 AutoDL 随后快进。两个 Mac 并行开发时使用不同分支，明确由哪一端整合。若远端已前进或有未提交改动，先保留现场并检查差异，不用 force push 覆盖。

## 3. AutoDL 临时修复，由任一 Mac 取回

只在空闲的工作区创建独立实验分支，如 `experiment/rollout-fix`。在 AutoDL 上测试后仅提交此次修改的文件。Git fetch 只能取回已提交的内容。若已有修改在 main 上提交，下面的分支名改为 main。

在负责整合的 Mac 上执行，先同步 GitHub main，再检查远端实验分支。

```bash
branch=experiment/rollout-fix
git fetch autodl &&
git log --oneline --left-right "HEAD...autodl/$branch" &&
git diff --stat "HEAD...autodl/$branch" &&
git diff "HEAD...autodl/$branch"
```

审核通过且本地 main 干净、可快进时执行 `git merge --ff-only "autodl/$branch"`。如已分叉，转到独立整合分支逐提交检查并解决冲突。重新运行测试，核对即将发布的提交。由一台 Mac 推送 GitHub，另一台 Mac 按第 2 节接收。AutoDL 回到 main 前先确保实验修改已保存、工作区空闲。

## 4. 从另一台 Mac 接管训练

先只读检查。普通终端或 nohup 启动的任务不会出现在 tmux 列表中。检查进程和日志，避免重启已有任务。

```bash
ssh -a autodl 'hostname
findmnt -T /root/autodl-fs
cd /root/autodl-fs/work/GatedFix-RL || exit 1
git status -sb
git rev-parse HEAD
command -v tmux && tmux ls
pgrep -af "[t]rain_iter2_grpo_lora.py|[v]llm serve|[e]val_func_sec.py"
nvidia-smi'
```

确认 tmux 可用后，以下三种操作按需选一。会话名可用 pool-init、grpo、eval、monitor。观察端用只读模式，交接控制权后再可写连接。

```bash
# 查看已有会话
ssh -at autodl 'tmux attach -r -t pool-init'
# 接手已有会话
ssh -at autodl 'tmux attach -t pool-init'
# 仅在已确认无重复任务且准备启动新任务时创建
ssh -at autodl 'tmux new -s pool-init'
```

按 Ctrl+B 再按 D 脱离会话。新会话里先激活 gatedfix 并进入项目目录，再按 [RL 手册](RL_V2_500.md) 设置 RUN_ROOT 和运行参数。普通终端启动的进程保持原状，换机时另开连接查看日志。

## 5. 结果与交接

- 训练临时目录在 `/root/autodl-tmp`，跨实例前将关键结果备份到已验证挂载的 `/root/autodl-fs/runs/<run-id>`。权重可放在共享盘 models 下。Git 不会同步这些文件。
- Mac 使用 SCP 或 rsync 下载到按运行编号区分的新目录，先核对大小、校验和与配置，再决定是否归档。已有同名文件先比较，避免覆盖。不要将运行目录、密钥或完整预测批量加入 Git。
- 交接记录包含机器、分支与 HEAD、发布状态、未提交改动、tmux 会话或 PID、RUN_ROOT、训练参数、最新进度、产物位置、下一步和负责写入的一端。运行中只交接控制权，避免重复启动。
