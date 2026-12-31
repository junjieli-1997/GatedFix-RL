# AutoDL 克隆实例后快速切换 SSH

[首次迁移、保存镜像和新实例挂载检查](./AUTODL_STORAGE.md)

适用于本项目的 Mac 和 AutoDL，更新于 2026-12-31。旧实例 GPU 被占用时，优先在**同一地区**克隆。Mac 已有 `Host autodl`，保留这个别名，终端和 VS Code 都能继续用。

**最短路径**　克隆并开机 → 在 Mac 的 `~/.ssh/config` 修改 `autodl` 段的 `HostName` 和 `Port` → `ssh -a autodl` → 在新实例核对实际挂载、Conda 和 GPU。免密正常就跳过第 3 节。

## 1. AutoDL 控制台 · 克隆与取新地址

1. 确认旧实例没有还需保存的训练进程或未落盘结果。原实例关机后，选择「克隆实例」，在同地区选择有空闲 GPU、支持文件存储的主机。先保留旧实例，等新实例验证通过再决定是否释放。
2. 系统盘随克隆迁移。如果 `gatedfix` 位于系统盘，通常可以复用。若环境、缓存或未同步的 checkpoint 在 `/root/autodl-tmp`，按需勾选复制数据盘。克隆后需重新启动 vLLM、tmux 和训练进程。
3. 2026-12-31 新实例的 `/root/autodl-fs` 通过软链接指向 `/autodl-fs/data`，已挂载 `fuse.autofs`。旧实例的 `findmnt -T /root/autodl-fs` 显示 `/ overlay`，该路径下的项目和模型在系统盘。只有确认挂载了 AutoDL 文件存储，同地区其他实例才能共享该存储。启用挂载前先备份本地同名目录，挂载后原内容可能暂时不可见。跨地区时另行确认迁移方案。
4. 普通关机保留系统盘和数据盘。释放实例会清空两者，连续关机 15 天也可能触发自动释放。若克隆时未勾选拷贝数据盘，趁原实例仍保留时用「跨实例拷贝数据」补拷。释放前核对新实例或 Mac 上的 adapter 权重、配置、训练日志和未推送的项目改动。
5. 新实例开机后，复制**新实例**的 SSH 登录指令。下方是示例，请替换为控制台实际值。密码只在 SSH 交互提示中输入。

```bash
ssh -p 12345 root@connect.example.com
```

示例中 `HostName` 是 `connect.example.com`，`Port` 是 `12345`，`User` 是 `root`。两台实例可能使用同一域名和不同端口。

参考 [AutoDL 实例数据保留](https://autodl.com/docs/instance_data/)、[AutoDL 同地区克隆](https://autodl.com/docs/migrate_instance_2/) 和 [文件存储挂载说明](https://autodl.com/docs/fs/)。

## 2. Mac · 切换现有别名

关闭旧的 Remote-SSH 窗口或断开连接。修改配置只对新连接生效，已打开的旧终端仍然连着旧机器。先备份本机配置。

```bash
cp -p ~/.ssh/config ~/.ssh/config.bak-$(date +%Y%m%d-%H%M%S)
nano ~/.ssh/config
```

找到已有的 `Host autodl`，**只需把其中的 HostName 和 Port 改成新值**。不要追加同名段，也不要改 `Host github.com`。下面是完整配置示例，供核对。当前 Mac 用的是 `id_ed25519_github`。建议将原配置的 `ForwardAgent yes` 改为 `no`，仅在第 5 节同步 GitHub 时临时开启。

```sshconfig
Host autodl
    HostName connect.example.com
    Port 12345
    User root
    IdentityFile ~/.ssh/id_ed25519_github
    IdentitiesOnly yes
    AddKeysToAgent yes
    UseKeychain yes
    ForwardAgent no
    ServerAliveInterval 30
    ServerAliveCountMax 3
```

nano 中按 Ctrl+O、回车保存，再按 Ctrl+X 退出。先查看实际生效的地址和端口，再连接。`-a` 会对本次连接关闭 SSH Agent 转发，即使原配置仍为 `yes`。

```bash
ssh -G autodl 2>/dev/null | grep -E '^(hostname|port|user|identityfile|forwardagent) '
ssh -a autodl
```

首次出现主机指纹提示时，通过新实例可信的控制台终端核对相应类型的 SSH 主机公钥指纹。若平台使用 SSH 网关且指纹无法对应，先向平台确认。确认一致后再接受。不要关闭主机密钥检查。

若同时需要保留旧实例入口，可在切换前把原段复制为 `Host autodl-old`，只给 `Host autodl` 更新地址。VS Code 在命令面板选择 **Remote-SSH: Connect to Host…** → **autodl**，打开 `/root/autodl-fs/work/GatedFix-RL`。

## 3. Mac · 只在免密失效时执行

先检查本机公钥，复制到剪贴板。只复制带 `.pub` 后缀的公钥，私钥留在 Mac，切勿传到实例或 GitHub 仓库。

```bash
ssh-keygen -lf ~/.ssh/id_ed25519_github.pub
pbcopy < ~/.ssh/id_ed25519_github.pub
```

在 AutoDL「控制台 → 容器实例 → 设置密钥登录」粘贴公钥。按[官方 SSH 说明](https://www.autodl.com/docs/ssh/)，新建或重启实例后生效。已开机且可用密码登录时，也可直接在 Mac 对当前实例执行以下命令，按提示输入**新实例**的密码。

```bash
ssh-copy-id -o ForwardAgent=no -i ~/.ssh/id_ed25519_github.pub autodl
ssh -a -o BatchMode=yes autodl 'hostname && whoami'
```

如果本机密钥有口令且尚未解锁，先运行 `ssh-add --apple-use-keychain ~/.ssh/id_ed25519_github`，再重复免密检查。

## 4. 新实例 · 核对挂载、模型和 GPU

在刚登录的 **AutoDL 终端** 中执行。用 `findmnt -T` 确认两个路径的实际挂载点，再检查模型和项目。若目标为 `/` 且类型是 `overlay`，该路径随系统盘保存。若缺失，先看第 6 节。

```bash
hostname
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
findmnt -T /root/autodl-fs
findmnt -T /root/autodl-tmp
df -hT /root/autodl-fs /root/autodl-tmp
ls -ld /root/autodl-fs/work/GatedFix-RL/.git
ls -lh /root/autodl-fs/models/Qwen3.5-4B/{config.json,*.safetensors}
conda env list
```

原实例是单卡 RTX 6000D，新实例以实际输出为准。确认环境存在后执行以下命令。若共享同一份仓库，避免两台机器同时写同一个工作区或输出目录。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
git status -sb
git rev-parse --short HEAD
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'
python -m pip show peft
```

## 5. Mac 推送到 GitHub，AutoDL 拉取更新

**两端都有改动时，先按[双端同步指南](./GIT_SYNC.md)保存并合并两边的工作。** 本节适用于 Mac 已完成提交、AutoDL 没有独立改动的情况。

### 5.1 在 Mac 终端推送

确认修改已提交到本地 `main`。推送成功后记下最后一行的提交号。

```bash
cd ~/Desktop/rl_projects/GatedFix-RL
git push origin main && git log -1 --oneline
```

### 5.2 推送成功后，在 AutoDL 终端拉取

确认当前分支是 `main`，并处理好未提交的改动。若用 `ssh -a autodl` 登录且实例需要借用 Mac 的 GitHub 密钥，直接用第 5.3 节代替本步骤。

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
git status -sb
git pull --ff-only origin main && git log -1 --oneline
```

两端显示的提交号一致，说明同步完成。若提示无法快进，先检查 AutoDL 上的本地提交，避免覆盖实验改动。

### 5.3 可选 · 从 Mac 临时转发 SSH Agent

登录 AutoDL 和实例访问 GitHub 是两次独立认证。对于使用 SSH 地址的 GitHub 仓库，可在**另一个 Mac 终端**发起一次短连接。仅在信任该实例时使用 `-A`，因为该会话内的远端进程可能借用本地 Agent 的签名能力。参见 [OpenSSH 的 ForwardAgent 说明](https://man.openbsd.org/ssh_config#ForwardAgent)。

```bash
ssh-add --apple-use-keychain ~/.ssh/id_ed25519_github
ssh-add -l
ssh -A autodl 'cd /root/autodl-fs/work/GatedFix-RL && git status -sb && git ls-remote origin refs/heads/main'
```

若出现 GitHub 首次连接提示，先比对 [GitHub 官方主机指纹](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints)。确认 AutoDL 当前分支为 `main`、没有待处理的本地改动，再从 Mac 执行以下命令，让 AutoDL 拉取更新。命令执行完就会断开转发。

```bash
ssh -A autodl 'cd /root/autodl-fs/work/GatedFix-RL && git pull --ff-only origin main && git rev-parse --short HEAD'
```

### 5.4 在 AutoDL 终端检查代码和数据

```bash
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
python -m unittest discover -s tests -q
python scripts/train_sft.py --check-data --data data/sft_pilot_502.jsonl
```

当前版本预期有 19 项测试、34 条轨迹和 170 个动作。按 [TODO 第 3 节](./TODO.md#3-检查-gatedfix-环境并补齐依赖) 核验 PEFT，再进行 3 步试训。可先用 `tmux new -s sft` 开启训练终端，重新激活 `gatedfix` 后运行命令。断线后在同一台运行中的实例上用 `tmux attach -t sft` 接回。更换 GPU 或环境后更新 [AutoDL 环境记录](./AUTODL_ENV.md)。

## 6. 常见问题

| 现象 | 检查与处理 |
|---|---|
| 连接超时或被拒绝 | 确认新实例已开机，用 `ssh -G autodl` 对照新端口和域名。Mac 可用 `ssh -av autodl` 查看连接过程 |
| `Permission denied (publickey)` | 登录实例失败时检查第 3 节。只有 GitHub 拉取失败时，检查第 5 节的 Agent 和 GitHub 仓库权限 |
| `REMOTE HOST IDENTIFICATION HAS CHANGED` | 先停下并核验新实例和主机指纹。确认端点被重新分配后，仅清理对应地址和端口的旧记录，见下方命令 |
| `/root/autodl-fs` 不存在或为空 | 先比对新旧实例的挂载。若旧实例使用系统盘，先检查系统盘克隆结果和同名挂载是否遮挡文件。若旧实例使用文件存储，核对地区、初始化状态、挂载设置和账号权限 |
| `gatedfix` 不存在 | 查 `conda env list` 和原环境路径。确认系统盘克隆完成，以及环境所在数据盘是否复制。暂缓在空目录重建 |
| GPU 空闲但 CUDA 不可用 | 检查是否无卡启动、`nvidia-smi` 和当前 Python 路径。先比对原环境，再决定是否调整依赖 |

仅在**已独立核实主机密钥变化**后，在 Mac 用实际新地址替换示例。保留其他主机记录。参见 [ssh-keygen 手册](https://man.openbsd.org/ssh-keygen#R)。

```bash
ssh-keygen -F '[connect.example.com]:12345'
ssh-keygen -R '[connect.example.com]:12345'
ssh -a autodl
```
