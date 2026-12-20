# 算力自由云端训练指南

本文记录在算力自由实例上训练 Nazarite XZ2 SuperMimic 的完整流程。

## 当前云端配置

本次实例使用以下环境。

- Ubuntu 22.04.5
- NVIDIA GeForce RTX 4090，显存 24 GB
- NVIDIA Driver 580.126.09
- 驱动报告的 CUDA Version 13.0
- 云端项目目录 `/root/gpufree-data/Nazarite-mjlab/Train/Nazarite`

项目的 `pyproject.toml` 使用 PyTorch CUDA 12.8 wheel。CUDA 13.0 是驱动支持的最高 CUDA 版本，不需要把 Python 环境强行改成 CUDA 13.0。只要驱动版本足够新，CUDA 12.8 runtime 可以正常运行。

## 云端目录选择

算力自由实例显示了两个主要目录。

- `/` 是系统盘，关机后通常保留，适合放代码和小文件
- `/root/gpufree-data` 是高速数据盘，适合放代码、数据集、日志和检查点

本次训练建议统一放在：

```text
/root/gpufree-data/Nazarite-mjlab
```

释放实例时，数据盘内容不会随镜像保存。重要模型需要及时下载到本机或复制到其他持久化存储。

## SSH 连接

### 正常连接

```bash
ssh -p 30296 root@183.147.142.40
```

### 本机出现 OpenSSL version mismatch

本机 Conda 环境中的 `libcrypto.so.3` 曾覆盖系统 SSH 使用的库，导致下面的错误：

```text
OpenSSL version mismatch. Built against 30000020, you have 30600030
```

连接时清除这两个环境变量即可：

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD \
ssh -p 30296 root@183.147.142.40
```

每个新的本机终端都可以单独连接云端。

## 获取项目

### 直接在云端 clone

```bash
cd /root/gpufree-data
git clone https://github.com/HAOZI2007/Nazarite-mjlab.git
cd /root/gpufree-data/Nazarite-mjlab/Train/Nazarite
```

GitHub 地址是：

```text
https://github.com/HAOZI2007/Nazarite-mjlab.git
```

### 从本机上传项目

在本机终端执行：

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD \
scp -P 30296 -r \
"/home/haozi/桌面/Nazarite-mjlab" \
root@183.147.142.40:/root/gpufree-data/
```

上传单个文件时，把 `-r` 去掉即可。

## 安装 Python 环境

进入云端项目目录后执行：

```bash
cd /root/gpufree-data/Nazarite-mjlab/Train/Nazarite
uv sync
```

项目使用 `.venv`，运行训练时推荐始终使用 `uv run`，例如：

```bash
uv run python -c "import torch; print(torch.__version__)"
```

检查 GPU 和 PyTorch：

```bash
uv run python - <<'PY'
import torch
print("cuda available:", torch.cuda.is_available())
print("gpu count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY
```

## GPU 和 EGL 配置

在云端训练前设置：

```bash
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
```

如果 Warp 报告加载了错误的 `libcuda.so`，再设置：

```bash
export LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/targets/x86_64-linux/lib
```

可以把这些命令写入云端的 `~/.bashrc`，也可以每次训练前手动执行。

验证 MuJoCo EGL：

```bash
uv run python -c "import mujoco; print('mujoco egl ok')"
```

## 正确的训练入口

训练脚本位于：

```text
Nazarite-src/scripts/train_xz2_supermimic.py
```

不要在当前目录直接执行 `train_xz2_supermimic.py`，正确命令是：

```bash
cd /root/gpufree-data/Nazarite-mjlab/Train/Nazarite

uv run python Nazarite-src/scripts/train_xz2_supermimic.py \
  Nazarite-XZ2-SuperMimic-Rough \
  --device cuda:0 \
  --num-envs 512
```

平地任务使用：

```bash
uv run python Nazarite-src/scripts/train_xz2_supermimic.py \
  Nazarite-XZ2-SuperMimic-Flat \
  --device cuda:0 \
  --num-envs 512
```

建议先用短训练确认环境：

```bash
uv run python Nazarite-src/scripts/train_xz2_supermimic.py \
  Nazarite-XZ2-SuperMimic-Rough \
  --device cuda:0 \
  --num-envs 512 \
  --max-iterations 100
```

## 为什么使用 512 环境

当前 RTX 4090 上，512 个环境大约使用 8 GB 显存。2048 是 512 的四倍，环境状态和批量计算的显存需求也会明显增加。简单估算如下：

```text
8146 MiB × 4 ≈ 32584 MiB
```

这已经超过 RTX 4090 的约 24564 MiB 显存。

2048 环境启动时还会执行 `pseudo_inertia` 的批量 `torch.linalg.eigh`，显存或 cuSOLVER 工作区不足时，错误可能显示为：

```text
CUSOLVER_STATUS_INVALID_VALUE
```

这不一定会明确显示成 `CUDA out of memory`。

建议按以下顺序尝试：

```text
512 → 768 → 1024
```

如果 1024 不稳定，就继续使用 512。环境数减少主要影响采样速度，不代表训练逻辑失效。

## 动力学随机化和域随机化

当前配置中的 `domain_randomization.enabled` 控制启动时的一组随机化事件：

- 足端摩擦系数
- 编码器偏置
- 机身质心位置
- PD 的 Kp 和 Kd
- 执行器力矩上限
- 伪惯量，也就是质量和转动惯量

这组随机化不是所有随机因素。任务中还可能存在以下随机性：

- 初始位置和初始朝向随机
- 速度指令随机
- 粗糙地形和地形课程
- 观测噪声
- 动作探索噪声
- 执行器延迟

因此关闭 `domain_randomization.enabled` 只会关闭上面的物理参数事件，不会让整个训练完全确定。

如果 2048 环境在 `pseudo_inertia` 处失败，可以创建临时配置：

```bash
cd /root/gpufree-data/Nazarite-mjlab/Train/Nazarite

cat > xz2_cloud_nodr.json <<'JSON'
{
  "env": {
    "num_envs": 512
  },
  "domain_randomization": {
    "enabled": false
  }
}
JSON
```

然后运行：

```bash
uv run python Nazarite-src/scripts/train_xz2_supermimic.py \
  Nazarite-XZ2-SuperMimic-Rough \
  --device cuda:0 \
  --task-config xz2_cloud_nodr.json
```

## 让训练在 SSH 断开后继续

前台直接运行训练时，SSH 断开可能会终止训练。推荐使用 `tmux`：

```bash
tmux new -s xz2
```

在 tmux 中执行训练命令。临时退出但保持训练运行：

```text
Ctrl+B，然后按 D
```

重新连接后查看训练：

```bash
tmux attach -t xz2
```

列出已有会话：

```bash
tmux ls
```

也可以让一个终端运行训练，再开第二个 SSH 终端监控显存和日志。

## 查看显存和 GPU 利用率

第二个 SSH 终端连接云端后执行：

```bash
nvidia-smi
```

每秒刷新：

```bash
watch -n 1 nvidia-smi
```

只显示主要指标：

```bash
nvidia-smi \
  --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu \
  --format=csv -l 1
```

重点查看：

- `Memory-Usage` 是显存使用量
- `GPU-Util` 是 GPU 利用率
- `P2` 是当前计算性能状态

容器环境中有时会出现显存和 GPU 利用率正常，但 `Processes` 为空的情况。这通常与容器的 PID 命名空间或进程可见性有关，不能单独据此判断训练已经停止。

## 日志和检查点位置

训练脚本会在项目下创建独立运行目录。默认根目录是：

```text
/root/gpufree-data/Nazarite-mjlab/Train/Nazarite/logs/rsl_rl/
```

每次运行通常会生成类似目录：

```text
logs/rsl_rl/Nazarite-XZ2-SuperMimic-Rough/2026-12-20_11-23-43/
```

目录中会保存运行参数、TensorBoard 日志和模型检查点。可以查看最近生成的文件：

```bash
find /root/gpufree-data/Nazarite-mjlab/Train/Nazarite/logs/rsl_rl \
  -type f -printf '%TY-%Tm-%Td %TH:%TM %p\n' | sort | tail -30
```

## 将日志和模型下载回本机

### 下载整个运行目录

在本机终端执行：

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD \
scp -P 30296 -r \
root@183.147.142.40:/root/gpufree-data/Nazarite-mjlab/Train/Nazarite/logs/rsl_rl/Nazarite-XZ2-SuperMimic-Rough/2026-12-20_11-23-43 \
"/home/haozi/桌面/"
```

把命令中的时间目录替换成实际生成的目录。

### 先在云端打包再下载

云端执行：

```bash
tar -czf /root/gpufree-data/xz2_run.tar.gz \
  -C /root/gpufree-data/Nazarite-mjlab/Train/Nazarite/logs/rsl_rl \
  Nazarite-XZ2-SuperMimic-Rough/2026-12-20_11-23-43
```

本机执行：

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD \
scp -P 30296 \
root@183.147.142.40:/root/gpufree-data/xz2_run.tar.gz \
"/home/haozi/桌面/"
```

## 已遇到的问题和处理方式

### SSH 报 OpenSSL version mismatch

原因是本机 Conda 的 OpenSSL 动态库覆盖了系统 SSH。使用下面的连接方式：

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD ssh -p 30296 root@183.147.142.40
```

### 找不到训练脚本

错误路径通常是：

```text
.../Train/Nazarite/train_xz2_supermimic.py
```

正确路径是：

```text
.../Train/Nazarite/Nazarite-src/scripts/train_xz2_supermimic.py
```

### `ModuleNotFoundError: nazarite.TGI.xz1.env`

仓库根目录的 `.gitignore` 中有通用的 `env/` 规则，可能错误忽略了源码目录 `Nazarite-src/nazarite/TGI/xz1/env/`。需要把被忽略的源码文件补回云端，包括：

```text
env/__init__.py
env/mjlab_sim.py
env/sgs.py
```

补齐后可以检查：

```bash
uv run python -c "import nazarite.TGI.xz1.env; print('TGI env ok')"
```

### MuJoCo EGL 报 `eglQueryString`

先设置：

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
```

然后重新执行 MuJoCo 导入检查。

### Warp 加载错误的 `libcuda.so`

设置：

```bash
export LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/targets/x86_64-linux/lib
```

### 2048 环境在 `pseudo_inertia` 失败

优先降低环境数：

```bash
--num-envs 512
```

还可以尝试：

```bash
--num-envs 768
```

或：

```bash
--num-envs 1024
```

如果仍然在伪惯量随机化处失败，再使用 `xz2_cloud_nodr.json` 暂时关闭这组启动随机化。

## 一套推荐的启动流程

```bash
cd /root/gpufree-data/Nazarite-mjlab/Train/Nazarite

export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
export LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/targets/x86_64-linux/lib

uv sync

nvidia-smi

uv run python - <<'PY'
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
PY

uv run python Nazarite-src/scripts/train_xz2_supermimic.py \
  Nazarite-XZ2-SuperMimic-Rough \
  --device cuda:0 \
  --num-envs 512
```

训练开始后，另开一个 SSH 终端执行：

```bash
watch -n 1 nvidia-smi
```
