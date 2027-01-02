# AutoDL 环境

[双 Mac 与 GitHub](GIT_SYNC.md) · [SSH 连接](AUTODL_SSH.md) · [AutoFS 挂载和迁移](AUTODL_STORAGE.md)

| 用途 | 路径 |
|---|---|
| 项目 | `/root/autodl-fs/work/GatedFix-RL` |
| 原始基座 | `/root/autodl-fs/models/Qwen3.5-4B` |
| 合并模型 | `/root/autodl-fs/models/M1-V2-<run>` |
| 临时训练输出 | `/root/autodl-tmp/sft-v2-<run>` |
| 跨实例结果 | `/root/autodl-fs/runs/` |

启动前核对主机、挂载、可用显存、磁盘和已有会话。用 `gatedfix` 训练，用安装 vLLM 的推理环境执行验证。单卡依次运行训练和推理。

```bash
hostname
findmnt -T /root/autodl-fs
df -h /root/autodl-fs /root/autodl-tmp
tmux ls || true
nvidia-smi
conda activate gatedfix
cd /root/autodl-fs/work/GatedFix-RL
git status -sb
git rev-parse HEAD
python -m unittest discover -s tests -q
python scripts/split_sec_v2.py
python scripts/train_sft.py --check-data
```

训练依赖见 requirements-sft.txt。保留实例上与 CUDA 匹配的 PyTorch。数据检查需要 pyarrow，RL 另需 numpy、requests、sympy 和 PyYAML。Mac 判分使用 Docker。进入 [SFT 训练步骤](SFT_V2_100.md)。
