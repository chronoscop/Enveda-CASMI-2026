# RunPod 操作手册

原则：pod 是一次性的，`/workspace`（network volume）和 git 仓库才是持久的。

## 1. 第一次准备（只做一次）

1. **建 network volume**：RunPod → Storage → New Network Volume。数据中心选有 A40 的；容量 150–200 GB（数据 3 GB、虚拟环境约 10 GB、缓存和运行目录要留余量）。
2. **部署 pod**：选 A40，挂上这个 volume（挂载点 `/workspace`），模板用带 CUDA 12.8 及以上驱动的 PyTorch 或 Ubuntu 镜像，开放 SSH。CPU 核数和内存尽量多选（建议 ≥16 vCPU、≥64 GB RAM），身份计算和谱库检索都吃 CPU。
3. **SSH 登录后**：
   ```bash
   cd /workspace && git clone <repo-url> casmi26 && cd casmi26
   mkdir -p /workspace/.secrets   # 其他密钥放这里，不要放进 git；Kaggle 下载用浏览器授权，见下面的 download_data.sh
   bash scripts/setup_runpod.sh && source /workspace/env.sh
   bash scripts/download_data.sh
   pytest
   ```
4. **Claude Code**：按官方文档在 pod 上安装并登录。`setup_runpod.sh` 会把 `~/.claude` 迁到 `/workspace/.claude` 并建软链接，换 pod 后设置和记忆仍然在。

## 2. 每次开机

```bash
cd /workspace/casmi26 && git pull
bash scripts/setup_runpod.sh && source /workspace/env.sh   # 新 pod 约 1–2 分钟，大部分包已缓存在 volume 上
```

## 3. 训练与续跑

```bash
python scripts/train_baseline.py --folds 0                          # 新运行，打印运行目录
python scripts/train_baseline.py --resume runs/<run>     # pod 断过之后继续
```

长时间任务放在 `tmux` 里运行，SSH 断开也不会中断：`tmux new -s train`，之后用 `tmux attach -t train` 回来。

## 4. 关机前

- 训练会在每个 epoch 存 checkpoint 到 `runs/...`，不需要额外操作。
- 代码改动先 `git commit && git push`；pod 的容器盘随时可能消失。
- **Stop** 和 **Terminate** 都不会删除 network volume；不用的时候 terminate pod，就不会再按 GPU 计费（volume 按容量另计）。
