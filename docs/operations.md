# 配置与运行指南

[项目入口](../README.md) · [方法设计与公式](method.md) · [Stage2d5生产运行](stage2d5.md#production-run)

本文命令针对 **Linux/Bash、单机 NVIDIA GPU**，默认在仓库根目录执行。Windows 客户端应先 SSH 到 Linux 执行主机，不要在 PowerShell 直接运行这些 Bash 命令。原Stage1/2/3配置依据为2026-11-02源码，部署索引与Stage2d5运行记录更新至2026-11-07。

**已有训练运行时，只做只读查看。不要重复启动任务、升级运行环境、修改正在使用的配置/源码，或重建、合并、替换训练正在读取的 LMDB。** 以下安装、预处理和启动示例用于新环境或明确安排的新任务，不是要求对当前运行全部重做。

## 1. 入口与前置条件

| 任务 | 正确入口 | 前置条件 |
|---|---|---|
| Stage 1 训练 | `Wan21/wan_train.py` | 固定短片 LMDB、完整 Wan 基础资产 |
| 当前 Stage 2 训练 | `Wan21/stage2_train.py` / `run_stage2_short_causal.sh` | 长轨迹 LMDB、相机条件 Stage 1 权重 |
| Stage 2.5 训练 | `Wan21/stage2d5_train.py` / `run_stage2d5.sh` | 完整EPIC事件manifest、原回放LMDB、Stage2 EMA；见独立指南 |
| GeoRecall Stage 3 训练 | `Wan21/stage3_train.py` / `run_stage3_georecall.sh` | 同一长库、选定的当前 Stage 2 权重 |
| Stage 1 推理 | `Wan21/wan_inference.py` + 双向配置 | Stage 1 权重、提示词文件、相机条件 |
| 当前 Stage 2 推理 | `Wan21/stage2_infer.py` | 单条提示词、20 个相机姿态 |
| Stage 2.5 推理 | `Wan21/stage2d5_infer.py` | Stage2d5权重、分块文本schedule、20个相机姿态 |
| GeoRecall 推理 | `Wan21/stage3_infer.py` | 正式训练后的 Stage 3 权重、块对齐且不超过上限的轨迹 |

不要把旧 `wan_inference.py` 的 camera-memory 分支当成新 Stage 2/3 入口；不要把 Stage 2 权重当成已经训练过 GeoRecall 的权重。

<a id="environment"></a>
## 2. 环境配置

### 2.1 已使用的环境

| 组件 | 参考版本/条件 |
|---|---|
| OS / Python | Linux，Python 3.12 |
| GPU | 已在 8×H200 上运行；其他 GPU 需自行验证 BF16、注意力 kernel 与显存 |
| PyTorch / torchvision | `2.9.1+cu128` / `0.24.1` |
| FlashAttention / Triton | `2.8.3.post2` / `3.5.1` |
| diffusers / transformers | `0.35.0` / `4.56.0` |
| NumPy / LMDB / PyAV | `2.2.6` / `2.2.0` / `13.1.0` |
| 构建工具 | CUDA toolkit、兼容编译器、`ninja`；FlashAttention 源码构建需要 `nvcc` |

[requirements.txt](../requirements.txt)是既有 Linux/CUDA 环境的固定依赖列表，不是跨平台最小依赖声明；FlashAttention 需单独安装。驱动须与 PyTorch CUDA runtime 兼容；安装 runtime wheel 不等于安装了编译扩展所需的 toolkit。

### 2.2 新环境安装

```bash
conda create -n mai python=3.12 -y
conda activate mai
cd /path/to/MAI-WM

python -m pip install -r requirements.txt
MAX_JOBS=4 python -m pip install flash-attn==2.8.3.post2 --no-build-isolation
python -m pip check
nvidia-smi

python - <<'PY'
import torch, torchvision, flash_attn, diffusers, lmdb, av, decord
from torch.nn.attention.flex_attention import create_block_mask
print("torch:", torch.__version__, "CUDA:", torch.version.cuda)
print("torchvision:", torchvision.__version__)
print("flash_attn:", flash_attn.__version__, "diffusers:", diffusers.__version__)
print("LMDB:", lmdb.__version__, "PyAV:", av.__version__)
print("CUDA available:", torch.cuda.is_available())
PY
```

`torch==2.9.1` 的实际 CUDA 构建还取决于安装索引和平台，须检查打印结果。不要为了修复文档或启动检查而在正在训练的环境里重新安装依赖。上述导入检查不代替目标硬件上的代表性 forward/backward 验证。

### 2.3 每个新终端的公共设置

```bash
conda activate mai
cd /path/to/MAI-WM
export PYTHONPATH="$PWD/Wan21:$PWD/shared${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export GLOO_SOCKET_IFNAME=lo
export TMPDIR="/tmp/mai-${UID}"
export TORCHINDUCTOR_CACHE_DIR="$PWD/logs/compile_cache/inductor"
export TRITON_CACHE_DIR="$PWD/logs/compile_cache/triton"
export TORCHINDUCTOR_COMPILE_THREADS=2
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
set -o pipefail
```

大模型、数据、checkpoint 和编译缓存放在容量充足的磁盘。`TMPDIR` 用短的、本地且支持 Unix socket 的路径；本次使用的 3FS 不支持 Unix socket，不能将 multiprocessing socket 一并迁到 3FS。太长的路径还可能导致 `AF_UNIX path too long`。

模型下载缓存也可单独设置 `HF_HOME` 到大容量磁盘。需要访问受限资源时，在获准并接受条款后运行 `hf auth login`；不要把凭据写入配置、脚本或提交。

## 3. 基础资产与数据准备

### 3.1 Wan 基础资产

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B \
  --local-dir checkpoints/pretrained/Wan2.1-T2V-1.3B
```

保留完整目录：`config.json`、`diffusion_pytorch_model*.safetensors`、`Wan2.1_VAE.pth`、`models_t5_umt5-xxl-enc-bf16.pth` 和 `google/umt5-xxl/`。训练/推理 wrapper 按仓库相对路径查找它们，单个阶段 `model.pt` 不能替代 VAE、T5 和 tokenizer。

已有 Stage1/8000 与长 LMDB 时，直接跳到训练部分，**不重跑 Stage 1 或预处理**。初始化权重必须是实际存在、结构兼容的相机条件模型。

### 3.2 Sekai 原始数据

先阅读 [Sekai 项目与许可](https://github.com/Lixsp11/sekai-codebase)和[数据发布页](https://huggingface.co/datasets/Lixsp11/Sekai)，记录下载 revision。下载两段压缩包和独立 caption CSV：

```bash
mkdir -p data/raw/Sekai data/raw/sekai-game-walking
hf download Lixsp11/Sekai \
  sekai-game-walking.zip.part_aa sekai-game-walking.zip.part_ab \
  --repo-type dataset --local-dir data/raw/Sekai
hf download Lixsp11/Sekai train/sekai-game-walking.csv \
  --repo-type dataset --local-dir data/raw/sekai-game-walking

python Wan21/scripts/data_preprocessing/extract_sekai.py \
  --data_root data/raw/Sekai \
  --output_dir data/raw/sekai-game-walking \
  --max_videos 0 --skip_existing
```

MP4/NPZ 同名配对，直接位于 `data/raw/sekai-game-walking/` 下；CSV 位于 `train/sekai-game-walking.csv`，字段为 `videoFile` 和 `caption`。NPZ 包含归一化 `intrinsic(3,3)` 与逐帧 OpenCV w2c `extrinsic(T,4,4)`。不能因其他数据集使用 c2w 而再次反转。

解压器直接读取分卷 ZIP，不额外拼出完整归档；`--skip_existing` 仍检查大小和 CRC。CSV 不存在会报错，只有明确接受通用 caption 时才设置 `SEKAI_CSV=""`。

### 3.3 DL3DV 原始数据

使用 [DL3DV/DL3DV-ALL-480P](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P) 的 **images+poses**，不是仅下载 MP4。先获准访问并阅读[许可](https://github.com/DL3DV-10K/Dataset/blob/main/License.md)。

```bash
mkdir -p data/raw/DL3DV
curl --fail --location \
  https://raw.githubusercontent.com/DL3DV-10K/Dataset/main/scripts/download.py \
  --output data/raw/DL3DV/download.py
python data/raw/DL3DV/download.py --help
```

这是外部脚本；检查内容并记录 revision/SHA256 后再执行。按照上游当前支持的分区下载，例如：

```bash
python data/raw/DL3DV/download.py \
  --odir data/raw/DL3DV/DL3DV-10K \
  --subset 1K --resolution 480P --file_type images+poses
```

其他分区按上游清单逐个处理，不把目录已存在当成下载完整。每个场景须有 `transforms.json` 与 `images_8/`（优先）或 `images/`，所需相机字段为 `w,h,fl_x,fl_y,cx,cy,frames[].transform_matrix`。构建器递归发现场景，并将 OpenGL c2w 转为 OpenCV w2c。

缺失/损坏图片、视频或相机记录会明确记录跳过原因；不要通过删中间帧、补帧或跨场景拼接修复连续性。隔离坏来源时移到配置输入根目录之外。DL3DV 记录保持 `ordered_images`，不捏造源 FPS。

### 3.4 从头构建 LMDB（仅新数据任务）

**不要对当前训练读取的 `OUTPUT_ROOT` 执行下列构建或合并命令。** 预处理需要 GPU，合并及全量扫描会占共享 I/O；安排到独立资源时段。两个阶段均默认 8 个编码进程、全量来源、`RESUME=1`。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NUM_GPUS=8 \
  bash Wan21/scripts/data_preprocessing/run_stage1_preprocessing.sh
```

Stage 1 默认每个来源取一条 77 帧短片，输出 20 latent，分辨率 480×832。Sekai 短片构建器不保存长库的完整 fixed-FPS 时基契约，不能仅按帧数推断所有来源的物理时长。

长库由下面的历史命名脚本构建，供**当前 Stage 2 和 Stage 3 共用**：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NUM_GPUS=8 \
CONFIG_PATH=Wan21/configs/causal_camera_memory.yaml \
  bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh
```

**这里的 `CONFIG_PATH` 故意仍是旧长库构建契约 `causal_camera_memory.yaml`，不是当前短程训练 YAML。** 该脚本从旧契约推导 16 FPS、480×832、最多 493 视频帧/124 latent、至少 32 latent 和时域覆盖检查。不能直接换成 `stage2_short_causal.yaml` 或 `stage3_georecall.yaml`：构建器仍要求旧契约字段。

两套输出均为 `data/processed/stage{1,2}/{sekai,dl3dv,combined}/data/data.mdb`。长 Sekai 按真实 FPS 切连续窗口；VAE 保留跨时间缓存、逐块上传 GPU，FP32 编码后存 FP16，不把小块当独立视频重新编码。

| 常用环境变量 | 默认/用途 |
|---|---|
| `NUM_GPUS` / `CUDA_VISIBLE_DEVICES` | 8 个编码进程 / 选择获分配的 GPU |
| `DATASETS` | `"sekai dl3dv"` |
| `SEKAI_DIR` / `SEKAI_CSV` | `data/raw/sekai-game-walking` / 其 `train/sekai-game-walking.csv` |
| `DL3DV_DIR` | `data/raw/DL3DV` |
| `VAE_PATH` | 预训练资产中的 `Wan2.1_VAE.pth` |
| `OUTPUT_ROOT` | `data/processed/stage1` 或 `data/processed/stage2` |
| `MAX_VIDEOS` / `MAX_SCENES` | `0` 表示全部；小测试必须换输出目录 |
| `RESUME` | `1` 开始/续跑/复用兼容完整源库；`0` 丢弃所选 rank 断点并重建 |
| `BUILD_DATA` | `1` 编码并合并；`0` 只合并已有源库 |
| `EXTRACT_SEKAI` | 默认 `0`；`1` 先解压核验 |
| `MASTER_PORT` | Stage 1 预处理 `29501`，长库预处理 `29502` |

其他空间/时域覆盖参数见脚本 `--help`。长库显式覆盖值须与构建契约相容，不能用任意数字绕过覆盖要求。

### 3.5 预处理恢复、单来源与校验

正常中断后重跑**原命令**，默认 `RESUME=1`。保持输入、模型资产、进程布局、代码与环境不变；manifest 不匹配会报错。`RESUME=0` 会重做，而不是“从最新位置继续”。保留新旧数据时使用新的 `OUTPUT_ROOT`。

仅构建 DL3DV 不触碰已有 combined；两套源库就绪后再合并：

```bash
DATASETS=dl3dv \
  bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh

CUDA_VISIBLE_DEVICES="" BUILD_DATA=0 DATASETS="sekai dl3dv" \
  bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh
```

合并只复制/校验记录，不运行 VAE；中断后重做合并而非重编码。不要删除完整 rank 源分片来清理残留临时库。

完整 CPU 校验同样使用长库构建契约：

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
python -m wan_utils.stage2_data \
  --data_path data/processed/stage2/combined/data \
  --training_config Wan21/configs/causal_camera_memory.yaml \
  --check_records
```

这会扫描全部 latent/相机，可能有大量 I/O；**不要在当前训练期间为了整理文档重复执行**。`data_prevalidated: true` 只表示训练启动信任已验证且未变更的库，仍加载长度/时基索引，不是自动生成的新质量证书。更换数据后应在单独时段验证或在新实验配置中设为 `false`。

## 4. 训练

启动前检查 GPU **显存与进程**，不能仅凭利用率为零判断空闲：

```bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv
```

项目 shell 不是资源调度器；不等待别人退出，也不应抢占其他作业。新任务可在独立 tmux 中运行，断开用 `Ctrl+B` 后按 `D`，再次用 `tmux attach -t <session>` 返回。`tee` 前须启用 `pipefail`，避免把前面程序失败误认为成功。

<a id="stage1-training"></a>
### 4.1 Stage 1：双向相机适配

需要重新训练 Stage 1 时，推荐显式禁用 W&B 的直接入口：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
RUN1="bi_$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "logs/stage1/$RUN1"
torchrun --nnodes=1 --nproc_per_node=8 \
  --master_addr=127.0.0.1 --master_port=29600 \
  Wan21/wan_train.py \
  --config_path Wan21/configs/bidirectional_camera_v2.yaml \
  --logdir "checkpoints/stage1/$RUN1" \
  --wandb-save-dir "logs/stage1/$RUN1" \
  --disable-wandb --no_visualize --sp_size 1 \
  2>&1 | tee "logs/stage1/$RUN1/console.log"
```

默认每卡 batch 2、8 卡总 batch 16、LR `2e-6`、AdamW betas `(0,0.999)`。保存目录形如 `checkpoint_model_008000/model.pt`。Stage 1 没有当前 Stage 2/3 的完整 optimizer/RNG/data 恢复机制，也没有内置有限 `max_steps` 支持；不要给它传新阶段的参数。需要停止时按实际任务管理方式确认最近完整保存点。

`run_stage1_bidirectional_camera_v2.sh` 保留为便捷入口，但不转发附加 CLI 参数，默认启用离线 W&B 并仍调用登录。无凭据时使用上面的 `--disable-wandb` 命令，不把凭据写进配置。

<a id="stage2-training"></a>
### 4.2 Stage 2：当前短程因果训练

下面保留默认5000步的新实验配方；本次服务器运行已按要求在完整4000保存后结束，实际部署已转入Stage2d5，见第8节。不要用本节命令覆盖或恢复Stage2d5输出。

已有部署使用 `checkpoints/stage1/8000/model.pt`。新 Stage 1 训练则选择实际完成的文件，例如 `checkpoints/stage1/<run>/checkpoint_model_008000/model.pt`。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
RUN2="short_$(date -u +%Y%m%d_%H%M%S)"
INIT1="checkpoints/stage1/8000/model.pt"
test -f "$INIT1"
mkdir -p "logs/stage2/$RUN2"
RESUME_FROM=none \
STAGE1_CKPT="$INIT1" \
CONFIG_PATH=Wan21/configs/stage2_short_causal.yaml \
CHECKPOINT_DIR="checkpoints/stage2/$RUN2" \
LOG_DIR="logs/stage2/$RUN2" \
  bash Wan21/scripts/training/run_stage2_short_causal.sh \
  2>&1 | tee "logs/stage2/$RUN2/console.log"
```

| 当前参数 | 值 |
|---|---|
| 窗口/目标 | 记录开头 20 latent；5 个四-latent 块全部监督 |
| 来源 | 统一自然 shuffle；`auxiliary_fraction=0` 关闭额外分支，不排除 DL3DV |
| batch / 预算 | `1 × 8 × 4 = 32`；5000 optimizer steps |
| 学习率 | 固定 `2e-6`，无 warmup/衰减 |
| AdamW / 裁剪 | betas `(0,0.999)`，WD `0.01`，max norm `10` |
| 噪声 / 文本 dropout | 表索引 `[20,980)`，同块共享；dropout `0` |
| EMA | step 200 开始，decay `0.999` |
| 完整保存 | step 2、此后每 200 步及最终步 |
| 推理默认 | 50 步 UniPC、shift 5、CFG 3，优先 EMA |

`stages/common.py` 默认关闭 W&B 和训练内可视化；不要追加旧入口才支持的 `--disable-wandb`、`--no_visualize`、`--no_save`。新阶段支持 `--config_path`、`--logdir`、`--log_dir`、`--resume_from`、`--generator_ckpt`、`--max_steps` 和受严格约束的 `--resume_code_migration`。

默认 SP=1。仅在**新实验**中可以更换 GPU 数，并在独立配置中对应修改累积次数：全局 batch 等于每卡 batch × 数据并行 rank 数 × 累积次数。保持 batch32 时，4/2/1 卡需相应累积 8/16/32；这不保证单卡显存足够，也不能据此改变现有 full-state resume 的 rank 布局。

<a id="stage3-training"></a>
### 4.3 Stage 3：GeoRecall（Stage2/4000 EMA直接初始化）

先确认 Stage 2 checkpoint 完整性及GPU分配，再显式设置 `STAGE2_CKPT`。当前默认路径已改为实际完成的Stage2/4000，`stage3_init_ema: true`要求其EMA存在；**跳过已停止的Stage2d5，不恢复其优化器或数据状态**。新记忆模块从头初始化，主干不重新随机初始化。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ALLOW_TRAINING=1
INIT2="checkpoints/stage2/short_causal_minwm_stage1cam_20261101_b32/checkpoint_model_004000/model.pt"
test -f "$INIT2"
RUN3="georecall_$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "logs/stage3/$RUN3"
RESUME_FROM=none \
STAGE2_CKPT="$INIT2" \
CONFIG_PATH=Wan21/configs/stage3_georecall.yaml \
CHECKPOINT_DIR="checkpoints/stage3/$RUN3" \
LOG_DIR="logs/stage3/$RUN3" \
  bash Wan21/scripts/training/run_stage3_georecall.sh \
  2>&1 | tee "logs/stage3/$RUN3/console.log"
```

部署已有运行时不要再次执行这个新实验示例。Launcher拒绝已占用GPU，固定`NCCL_CROSS_NIC=1`后再构建恢复合同；这不是资源预约，也不会终止其他进程。

| Stage 3 当前配方 | 值 |
|---|---|
| 常规模型窗口 | 最近 4 latent + 16 个目标 latent |
| 主干相机尺度 | `backbone_camera_normalization: stage2_window`；与Stage2一致，按整个已给定局部窗口的最大位移归一化 |
| 来源 horizon | 32 / 64 / 124，切换边界为已完成步数 0 / 500 / 1500；约7.8/15.8/30.8秒 |
| 来源混合 | 75% timed primary / 25% auxiliary，不是 Stage 2 的自然比例 |
| batch / 预算 | `1 × 8 × 4 = 32` / 5000 optimizer steps |
| backbone / memory LR | 恒定`2e-6` / `2e-5`，无warmup、无衰减 |
| 优化器 / 裁剪 | AdamW betas `(0,0.999)`、WD `0.01`、clip `10` |
| 目标噪声 / 文本 dropout | 与Stage2一致：CPU高斯噪声、表索引`[20,980)`、四-latent块内共享；dropout `0` |
| bootstrap / memory dropout | `0.15` / `0.1` |
| loss | FM + `0.1 × SmoothL1 recall + 0.01 × latent edge` |
| 记忆预算 / 深度候选 | 128 latent / 8 |
| EMA / 保存 | step200 起、decay0.999；step2、每200步、最终步 |
| 推理默认 | 50步UniPC、shift5、CFG3，优先EMA |

不因为序列变长而提高预训练主干LR；新记忆分支没有预训练权重，因此使用约10倍LR，零初始化的记忆gate限制初始扰动。这是保守实验起点，不是最优超参数结论。保持75%定时来源是为了让长程时间监督有真实依据；辅助图像序列不冒充30秒动态视频。

首次8卡预跑在第二步暴露了旧前缀尺度导致的PRoPE梯度异常，已停下诊断，异常状态不作为后续训练起点。相机归一化修正需训练与推理同步；采用整段局部控制轨迹定尺度，不对未知未来相机宣称严格在线等价性。重新启动必须从Stage2/4000 EMA开始，不能直接续训旧数值异常的两步checkpoint。

现有数据：3236条定时来源均达到124 latent，另有10120条辅助记录，无需重新预处理。完整保存包括两个优化器参数组和全部记忆参数。首次初始化使用Stage2 EMA；恢复Stage3必须使用其raw训练权重及相匹配的优化器，EMA继续按原状态更新。

<a id="recovery"></a>
## 5. 检查点与中断恢复

**云端与本地保留策略不同。** [私有HF模型仓库](https://huggingface.co/myliu-cn/MAI-WM-Stage2)
当前只在4000步保留完整的model/AdamW/EMA/RNG/data及completion marker；
1000/2000/3000的 `model.pt` 仍含原始raw/EMA权重，但不再包含精确续训状态。
云端旧状态LFS对象和历史已清理，不能继续依赖旧commit下载；服务器完整checkpoint与独立备份仍保留。
不要给旧权重补入其他步的marker或rank文件来伪造恢复。下载4000完整目录后仍须满足下述严格合同。

**新训练默认 `RESUME_FROM=none`；只有显式指定才恢复。** 为新训练分配新目录，不以原实验名重跑或覆盖权重。恢复当前 Stage 2 的例子：

```bash
RUN2="short_causal_minwm_stage1cam_20261101_b32"
INIT1="checkpoints/stage1/8000/model.pt"
RESUME_LOG="logs/stage2/${RUN2}_resume_$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "$RESUME_LOG"
RESUME_FROM="checkpoints/stage2/$RUN2" \
STAGE1_CKPT="$INIT1" \
CHECKPOINT_DIR="checkpoints/stage2/$RUN2" \
LOG_DIR="$RESUME_LOG" \
  bash Wan21/scripts/training/run_stage2_short_causal.sh \
  2>&1 | tee "$RESUME_LOG/console.log"
```

**仅在原进程已经退出、GPU 可用且恢复合同一致时执行。** Stage 3 对应换成其 launcher、原 `CONFIG_PATH` 与原 `STAGE2_CKPT`。初始化资产身份仍在合同中，不能以“已经有 checkpoint”为由随意改初始权重路径或内容。

完整八 rank checkpoint：

```text
checkpoint_model_001400/
  model.pt
  rank_00000.pt ... rank_00007.pt
  training_state.json
```

`model.pt` 保存生成器、step、配置及可用的完整 EMA；rank 文件保存 AdamW、RNG、数据游标、预取队列、worker RNG 和局部 EMA。完成标记记录文件尺寸、SHA256 及训练合同。先写临时目录，再原子发布，只有完整发布的步数可恢复。

恢复规则：

- 实验目录选最新完整保存点；指定 checkpoint 目录或其中的 `model.pt` 可固定某一步，但周围全部状态文件仍须存在。
- 后续 checkpoint 留在所选实验原目录，step 从保存值加一继续；`--max_steps` 是累计总步数，不是额外步数。
- 不支持 `auto` 全局找实验；明确请求的无效保存点报错。旧权重不能补造 AdamW/RNG 状态。
- 代码、数据身份、依赖/数值设置、rank/sharding 布局均受合同约束；不能修改 marker 伪造兼容。
- 选过早 checkpoint 而原目录已有后续同名保存点会遇到拒绝覆盖；通常选择最新完整状态。
- 信号退出时不保证临时保存最新更新；最近完整 checkpoint 之后的工作可能重做。
- `.incomplete` 不是完整保存点；不要在写入过程中清理或移动它。

`--resume_code_migration` 仅用于经过审查的代码修复，绑定具体 marker 与逐文件 before/after 哈希；不允许同时偷换数据、配置、权重或布局。普通恢复不要传它。

运行代码合同不包含本 README 和 `docs/` Markdown，因此单纯整理本文档不改变训练计算或恢复条件。生产 BF16/TF32/CUDA 非确定性仍可能产生微小数值差异，完整状态恢复不承诺跨环境逐 bit 相等。

<a id="inference"></a>
## 6. 推理与相机输入

先执行公共环境设置，选择可用单卡。Stage2/3当前默认solver、步数及CFG已经对齐，但窗口、历史和相机尺度仍有区别，默认视频不能直接当成完全等价的跨阶段比较。

### 6.1 Stage 1

`Wan21/wan_inference.py` 使用每行一条提示词的 UTF-8 文件：

```bash
INIT1="checkpoints/stage1/8000/model.pt"
CUDA_VISIBLE_DEVICES=0 python Wan21/wan_inference.py \
  --config_path Wan21/configs/bidirectional_camera_v2.yaml \
  --checkpoint_path "$INIT1" \
  --data_path Wan21/prompts/demos.txt \
  --output_folder "outputs/stage1_$(date -u +%Y%m%d_%H%M%S)" \
  --num_output_frames 20 --trajectory "w*19" \
  --intrinsics "0.5,0.8888889,0.5,0.5" --seed 0 --sp_size 1
```

该双向 pipeline 默认 50 步 UniPC、shift5；Stage 1 配置 CFG8。权重加载优先 EMA（存在时），否则 raw。现有 `--use_ema` 开关并不改变该 Stage 1 分支的自动优先行为。

**这个历史 CLI 的字符串相机分支直接传入解析后的 w2c，不会自动执行当前 Stage 2 的单位位移归一化。** 本命令是入口用法，不应据此宣称与 Stage 2 使用了相同尺度；见下面的对照注意事项。

### 6.2 当前 Stage 2

```bash
MODEL2="checkpoints/stage2/your_completed_run/checkpoint_model_001000/model.pt"
test -f "$MODEL2"
CUDA_VISIBLE_DEVICES=0 python Wan21/stage2_infer.py \
  --config_path Wan21/configs/stage2_short_causal.yaml \
  --checkpoint_path "$MODEL2" \
  --prompt "A quiet art gallery with white walls, a red sculpture and stable daylight." \
  --trajectory "w*19" --seed 0 \
  --output "outputs/stage2/gallery_$(date -u +%Y%m%d_%H%M%S).mp4"
```

替换 `your_completed_run` 为实际目录。只能生成 20 latent/77 视频帧。默认 50 步 UniPC、CFG3，优先 EMA；`--use_raw` 强制 raw，`--use_ema` 则要求 EMA 必须存在。无 EMA 的启动 checkpoint 默认会明确提示并使用 raw，不会伪装成 EMA。

Stage 2 拒绝覆盖既有 MP4/同名 JSON，JSON 记录采样器、步数、CFG、负提示词和实际权重角色。它从配置读取 `sampling_steps`、`sampling_solver`、`guidance_scale`，没有同名 CLI 覆盖参数。

### 6.3 GeoRecall Stage 3

必须使用实际训练完成的 Stage 3 权重：

```bash
MODEL3="checkpoints/stage3/your_completed_run/checkpoint_model_002000/model.pt"
test -f "$MODEL3"
CUDA_VISIBLE_DEVICES=0 python Wan21/stage3_infer.py \
  --config_path Wan21/configs/stage3_georecall.yaml \
  --checkpoint_path "$MODEL3" \
  --prompt "A quiet art gallery with white walls, a red sculpture and stable daylight." \
  --trajectory "w*40,s*40,j*20,l*23" \
  --num_latents 124 --seed 0 --use_ema \
  --output "outputs/stage3/gallery_$(date -u +%Y%m%d_%H%M%S).mp4"
```

示例只是覆盖四类动作，不代表最后回到初始朝向。`num_latents` 须为正四的倍数且不超过128。默认优先EMA；没有EMA的启动断点会明确提示并用raw，显式`--use_ema`则要求EMA存在，`--use_raw`强制raw。`--no_memory`禁用提示残差用于同权重质量消融，不跳过全部记忆计算。配置中的阶段、近期块、目标块、历史容量和深度数必须与保存权重一致。

Stage3输出同名JSON记录帧数、相机字符串、历史计数、memory开关、实际raw/EMA角色、solver、采样步数、CFG、shift及负提示词；完整复现仍需保存配置和checkpoint身份。

<a id="inference-controls"></a>
### 6.4 轨迹、时长与公平对照

| token | 动作 |
|---|---|
| `w` / `s` | 向前 / 向后平移 |
| `a` / `d` | 向左 / 向右平移 |
| `u` / `dn` | 向上 / 向下平移 |
| `j` / `l` | 原地左转 / 右转 yaw |
| `i` / `k` | 抬头 / 低头 pitch |

语法为 `token*count`，用逗号连接。解析器包含一个初始姿态，所以相机数等于 `1 + sum(count)`；count 是 latent 间隔数，不是秒。当前 parser 每间隔原始平移 `0.08`、旋转 **9°**，不是 minWM parser 的3°。归一化不会改变旋转角度。

例如 `w*9,j*10` 是20个相机，但转弯累计90°，不能拿它冒充此前自定义45°测试。所有平移都会受该阶段实际尺度处理影响，不能解释成米制步长。近零运动和三步/回返例子见[方法设计](method.md#data-camera)。

| 入口 | 当前实际相机接口 |
|---|---|
| Stage 1 `wan_inference.py` | 字符串/轨迹文件/NPZ；字符串分支不做单位位移归一化，NPZ 分支有其旧对齐/重采样逻辑 |
| Stage 2 `stage2_infer.py` | 字符串，固定20姿态；内参固定为 `[0.5,0.8888889,0.5,0.5]`，没有 NPZ 或 `--intrinsics` 参数 |
| Stage 3 `stage3_infer.py` | 字符串、明确 `num_latents`；同样固定内参，没有 NPZ CLI 参数 |
| Python pipeline | 可显式传 `cameras/viewmats` 与 `intrinsics/Ks` tensor；适合一致性对照与精确自定义轨迹 |

固定跨阶段对照时，应使用同一份相机矩阵、内参及初始噪声，并显式匹配归一化、采样器、步数、CFG、提示词/负提示词和权重角色。**只保证字符串或 seed 相同，不足以保证输入或评估设置相同。** 新入口未提供的参数不能照抄旧入口；若通过 Python API 自定义控制，应保存实际矩阵和评估配置。

视频帧数为 `4 × latent数 - 3`，按16FPS输出：20→77帧/4.8125秒，84→333帧/20.8125秒，124→493帧/30.8125秒。若交付要求精确20/30秒，显式裁成320/480帧并记录后处理，不把原始长度标成整数时长。

## 7. 监控、回归与排障

### 7.1 只读监控

```bash
RUN2="short_causal_minwm_stage1cam_20261101_b32"
tail -n 20 "logs/stage2/$RUN2/metrics.jsonl"
tail -n 40 "logs/stage2/$RUN2/console.log"
find "checkpoints/stage2/$RUN2" -maxdepth 2 -name training_state.json -print
```

主要指标包括 `step/loss/fm_loss/grad_norm/lr/seconds/crop_start/supervised_latents`。当前 Stage 2 应一直 `crop_start=0`、`supervised_latents=20`、`lr=2e-6`。Stage3另外观察`memory_lr/recall_loss/recall_edge/coverage/depth_entropy/memory_gain/source_horizon/history_frames_before_targets/revisit_available/revisit_selected`；常规16个目标latent，主干/记忆LR为2e-6/2e-5。低回读误差不能单独代表生成回环正确。

### 7.2 回归命令（安排在独立验证时段）

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH="$PWD/Wan21:$PWD/shared:$PWD/Wan21/tests:$PWD/Wan21/scripts/data_preprocessing/tests" \
python -m unittest -q test_stage2_short test_stage3_georecall test_training_resume
```

数据预处理更完整的回归可用：

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m unittest discover \
  -s Wan21/scripts/data_preprocessing/tests -p "test_*.py" -v
```

GPU/FSDP 集成检查默认 opt-in，开关见 [test_stage3_cuda.py](../Wan21/tests/test_stage3_cuda.py)及其他测试源码。不要在正在训练的卡上顺手开启；形状、梯度和恢复回归不是画质评估。

### 7.3 常见问题

| 问题 | 处理 |
|---|---|
| 下载401/403 | 核对账号、上游访问许可及 `hf auth login`；不绕过门禁 |
| 模块找不到 | 激活正确环境，仓库根目录执行，`PYTHONPATH` 同时包含 `Wan21` 与 `shared` |
| Sekai数量为0 | 检查 MP4/NPZ 是否为输入目录直接子文件；CSV 是否同 basename |
| DL3DV缺记录 | 检查场景解压、`transforms.json`、图像目录与跳过日志；短来源不一定损坏 |
| 预处理缺少配置字段 | 长库构建/校验使用 `causal_camera_memory.yaml`，不是新阶段训练 YAML |
| 恢复合同不匹配 | 找回该实验原代码/环境/数据与布局；不要编辑 marker 或静默跳过检查 |
| 有限 loss 突然变 NaN | 保留日志和完整 checkpoint，定位数据/相机/数值路径；不要各 rank 独立跳 batch |
| OOM、利用率却低 | 检查显存占用与进程，按资源分配等待；不终止他人任务 |
| `AF_UNIX path too long` / socket不支持 | `TMPDIR` 改为短本地路径；大编译缓存单独放大磁盘 |
| shell报告 `pipefail` 无效或 `$'\\r'` | Linux shell文件必须使用LF；不要将CRLF脚本直接当Bash执行 |
| 只有 `model.pt` 无法续训 | 它可用于权重加载/推理，不包含完整 per-rank恢复状态 |
| Stage 1 W&B失败 | 用直接入口的 `--disable-wandb`；便捷wrapper不转发该选项 |
| 视频冻结或回环漂移 | 先核对输入/采样协议，再看真实历史与生成历史差异；不是单看loss或加步数 |

磁盘需容纳原始来源、多个 LMDB、临时合并产物、模型与每个完整 checkpoint；生产数据常为数百GiB，启用EMA后的八rank完整保存可达约28GiB/次。按实际文件统计容量；不要在训练写入期间执行自动清理。

<a id="deployment"></a>
## 8. 当前服务器部署索引

**2026-11-09：Stage2d5训练和看门狗已停止，只保留1000/2000/3000完整checkpoint。Stage3已从Stage2/4000 EMA直接启动，实验名为`georecall_from_stage2_4000_20261109_b32`。** 操作证据位于项目同级`Stage3GeoRecall/20261109_from_stage2_4000/`；配置为`Wan21/configs/stage3_georecall.yaml`。18:19（UTC+8）已确认原生8卡保存第2步、完整恢复及连续第3–6步；启动状态以该目录最新运行记录为准，不凭文档推断进程仍然存活。

| 当前Stage3 | 位置/约束 |
|---|---|
| 训练tmux | `maiwm-stage3-georecall:train.0` |
| checkpoint | `checkpoints/stage3/georecall_from_stage2_4000_20261109_b32/` |
| 当前日志目录 | 读取项目同级`Stage3GeoRecall/20261109_from_stage2_4000/training_launch.json`中的`log_dir` |
| 正式启动证据 | 同目录`native_training_verified.json` |
| 断点证据 | 同目录`bootstrap_verified.json`，绑定修正后的第2步marker与9个payload哈希 |
| runner | 同目录`run_stage3.sh`，`resume`恢复本实验最新完整checkpoint，目标累计5000步 |
| 资源等待 | 同目录`wait_and_run_stage3.py resume`，每60秒检查8卡空闲后执行一次，无额外初始等待、不抢占、不自动重试失败训练 |
| 首次交接 | `complete_stage3_handoff.py`已完成校验与续训交接，不是无限重启服务 |

数值修复前的两步诊断checkpoint单独保留在`checkpoints/stage3/georecall_from_stage2_4000_20261109_b32_diagnostic_gradient_spike/`，不能将其当成当前生产恢复点。修正前第二步梯度范数约`1.08e11`，相同数据起点下修正后约`1.01`；恢复后的第3–6步约`0.18–0.34`。这验证了本次数值故障的修正，不是长程画质结论。

恢复前先确认旧训练已退出。使用上述固定runner保持初始化绝对路径、环境、线程数和8-rank布局一致；若保留策略已删除启动时的第2步，它仍可交由原生恢复器选择更晚的完整checkpoint，无完整checkpoint时明确失败、不回退fresh。训练运行中不要重复执行runner。

以下保留**2026-11-07的Stage2d5部署历史**，不再是当前推荐启动流程：

| 项目 | 位置 |
|---|---|
| 仓库根目录 | `/mnt/3fs/hy/home-hongyuanzhu/mingyu/MAI-WM` |
| 已有Python环境 | `/mnt/3fs/hy/test_model/.trellis2-runtime/envs/mai` |
| 已停止的Stage2d5看门狗tmux | `maiwm-stage2d5-night:gpu-watch.0` |
| 旧手动训练窗格 | `maiwm-stage2d5-night:train.0`；已不作为推荐入口，不与看门狗同时启动 |
| 已结束Stage2d5实验名 | `epic90_from4000_20261107_b32` |
| 日志前缀 | `logs/stage2d5/epic90_from4000_20261107_b32_constant2e6_` |
| checkpoint | `checkpoints/stage2d5/epic90_from4000_20261107_b32/` |
| 生产配置 | `Wan21/configs/stage2d5_epic5000.yaml`：恒定2e-6、无warmup/衰减，batch32、5000步、每200步保存 |
| 部署runner | 项目同级 `WatchingDog/stage2d5_epic90_lr2e6_20261107/run_stage2d5_lr2e6.sh` |
| 最新启动记录 | 项目同级 `WatchingDog/stage2d5_epic90_lr2e6_20261107/training_launch.json`，真正开训后生成 |
| 已完成Stage2 | `checkpoints/stage2/short_causal_minwm_stage1cam_20261101_b32/`，保留1000/2000/3000/4000 |
| Stage2/4000八视频 | `outputs/stage2_4000_four_actions_20261107/` |
| 共享相机改动与启动记录 | `logs/stage2/stage1_camera_alignment_20261101/` |

该Stage2d5实验从Stage2/4000 EMA初始化，复用原相机约定与13,356条回放记录，
新增11,791条训练事件片段、6,696个独立主动作，期望事件/回放比例为25%/75%。
用户已要求将当前配置直接改为恒定2e-6、无warmup，并清理旧配方的Stage2d5/2。
因此该实验曾从Stage2/4000 EMA重新初始化，不恢复旧warmup状态，也不保留额外学习率配置分支。
恒定学习率实验随后完成真实8卡保存/恢复及3000步生成测试，但交互跟随质量不足，现已停止。
数据和方法详见[Stage2d5指南](stage2d5.md)。
此前Stage2及更早CCM/PAM-TF结果单独保留，不与当前完整状态混用。

在这台服务器的新终端中，可明确选择已有环境路径，而不依赖同名 Conda 环境的搜索结果；这只设置当前 shell，不安装或升级依赖：

```bash
cd /mnt/3fs/hy/home-hongyuanzhu/mingyu/MAI-WM
export PATH="/mnt/3fs/hy/test_model/.trellis2-runtime/envs/mai/bin:$PATH"
export PYTHONPATH="$PWD/Wan21:$PWD/shared${PYTHONPATH:+:$PYTHONPATH}"
```

部署runner检查八卡空闲并复用信号审计；它是**一次性初始化/恢复入口，不是自动重试循环**。
现有外层Stage2d5看门狗位于项目同级
`WatchingDog/stage2d5_epic90_lr2e6_20261107/watch_stage2d5_lr2e6.py`：
继承此前已结束的一小时等待期限，每60秒检查8卡和实验锁，满足条件后调用runner一次。
第一次只允许对清理后的实验路径做Stage2/4000 EMA初始化；此后仅恢复新配方完整checkpoint。
失败但未保存完整状态时明确报错，不擅自回退到fresh，不抢占其他进程、不自动无限重试。
旧 `maiwm-stage2-stage1cam:gpu-watch` 固定的Stage2/3800已删除，不能再启动。
项目标准launcher本身也不提供资源预约或自动抢占。Stage2d5的每200步保存文件不属于旧Stage2清理范围。

只读查看当前会话：

```bash
tmux display-message -p -t maiwm-stage2d5-night:gpu-watch.0 \
  'pane=#{pane_id} dead=#{pane_dead} pid=#{pane_pid}'
tail -n 10 ../WatchingDog/stage2d5_epic90_lr2e6_20261107/watchdog.log
# 训练真正启动后才存在
tail -n 10 ../WatchingDog/stage2d5_epic90_lr2e6_20261107/training_console.log
```

看门狗窗格显示资源状态；训练启动后的输出写入上述训练日志。
看门狗同目录的 `watchdog_state.json` 记录等待原因、GPU指标及下一步初始化/恢复计划，
不能仅凭旧的启动成功记录判断当前训练还在运行。
只有用户明确要求重启该已结束分支、且看门狗窗格`dead=1`时，才执行
`tmux respawn-pane -t maiwm-stage2d5-night:gpu-watch.0`，不加 `-k`；
当前继承期限已到，重启不会再自动增加一小时。恢复细节见[生产运行记录](stage2d5.md#production-run)。

<a id="legacy"></a>
## 9. 历史方法索引

历史文档已合并到本文件和方法说明；**没有删除旧算法代码、配置、实验日志或checkpoint**。需要精确复现实验时使用当时源码快照、配置和运行记录，不能仅凭文件名加载旧完整状态。

| 历史配方 | 保留配置/入口 | 与当前路线的区别 |
|---|---|---|
| CCM | [causal_camera_memory.yaml](../Wan21/configs/causal_camera_memory.yaml)、[run_stage2_causal_camera_memory.sh](../Wan21/scripts/training/run_stage2_causal_camera_memory.sh) | 20历史+4目标；无参数互补描述符/有限档案；配对低噪声回放；通常batch16 |
| PAM-TF v2 | [causal_camera_memory_v2.yaml](../Wan21/configs/causal_camera_memory_v2.yaml)、[run_stage2_causal_camera_memory_v2.sh](../Wan21/scripts/training/run_stage2_causal_camera_memory_v2.sh) | 远期patch pooling、两个目标共享刷新；不是GeoRecall CNN记忆 |
| 旧 ODE/CD/DMD 分支 | `Wan21/model/`、`Wan21/wan_trainer/` 中保留对应实现 | 未按当前GeoRecall条件完整接通，不作为当前已验证蒸馏入口 |

CCM/PAM-TF 仍由 `wan_train.py` 与 `wan_inference.py` 的旧memory路径调用。它们的窗口、噪声、配置校验与恢复合同不同；旧方法允许的参数不代表当前新入口也支持。
