# Stage 2.5：短程因果视频的分块文本动作控制

本文对应实际代码与数据契约 **`stage2d5_version: 2`**，替代此前仅含 fenced 源码的草案。
Stage 2.5 从现有 Stage 2 checkpoint 继续微调，使事件文本可以在指定块进入模型，
同时保留场景文本与 PRoPE 相机输入。**它不是 Stage 3 长程记忆训练，也不是已验证的开放世界动作执行器。**

2026-11-07 已完成90段视频的生产分辨率编码；此前warmup配方完成过真实8卡微调及完整保存/恢复。
当前按用户明确要求直接将仓库Stage2d5配置改为**恒定 `2e-6`、无warmup、无衰减**，
并清理旧配方checkpoint，从Stage2/4000 EMA重新初始化。batch32、目标5000步、每200步保存不变。
旧配方的运行验收不是新学习率的质量结论。原94个受保护的 Stage2 源文件保持不变；
CPU 冒烟代码、合成数据和调度脚本仍在仓库外，正式训练只使用真实编码数据。

## 1. 实现边界与文件结构

| 入口/模块 | 职责 |
|---|---|
| `Wan21/stage2d5_download.py` | 校验/断点下载固定 EPIC-KITCHENS + EPIC Fields 试验子集 |
| `Wan21/stage2d5_prepare.py` | 事件计划、CPU 图像/相机审计、独立 VAE 编码及恢复 |
| `Wan21/stage2d5_train.py` | 数据/曝光预算预检、FSDP 微调、完整 checkpoint 恢复 |
| `Wan21/stage2d5_infer.py` | 分块事件生成、Stage 2 路由基线、去事件文本消融 |
| `Wan21/stages/stage2d5/conditioning.py` | 五块文本日程、事件时间与监督覆盖率 |
| `Wan21/stages/stage2d5/model.py` | 参数名兼容的因果文本路由与事件时段加权 FM |
| `Wan21/stages/stage2d5/dataset.py` | manifest 校验、主动作均衡采样、旧数据回放 |
| `Wan21/stages/stage2d5/expansion.py` | 同语料多视频扩充、官方校验与不可变下载清单 |
| `Wan21/stages/stage2d5/parallel.py` | 独立 VAE 分片、GPU 所有权检查与完整合同合并 |
| `Wan21/stages/stage2d5/trainer.py` | 沿用原优化/EMA/随机数/数据游标恢复机制 |
| `Wan21/configs/stage2d5.yaml` | 100步pilot配置；当前同样为恒定2e-6 |
| `Wan21/configs/stage2d5_epic5000.yaml` | 扩充语料的 batch32 / 5000步 / 每200步保存配方 |
| `Wan21/configs/stage2d5_epic_pilot.json` | 下载 URL、大小、SHA256、原动作划分与许可 |
| `Wan21/scripts/training/run_stage2d5.sh` | 单机 launcher；检测选中 GPU 被占用时拒绝启动 |

旧 Stage 2 的监督仍是原有五块 FM；新模块不会被其导入，也不进入它的源码恢复合同。
Stage2d5 checkpoint 使用独立输出目录，其合同额外绑定新模块、事件 manifest、原动作采样结构及配置。
不要把 Stage2d5 的 checkpoint 传给未安装分块文本路由的旧推理入口。

## 2. 数据事实：观察动作，不是假装真实用户干预

使用**同一视频语料**：EPIC-KITCHENS-100 的视频、带起止时间的动作 narration，
以及 EPIC Fields 的相机轨迹/标定。没有混入第二套新视频数据集。

初始 pilot 已在服务器下载：14 段原始视频（约 46.46 分钟）、14 个官方 RGB 参考帧归档、
对应的相机 JSON，以及动作/视频/类别元数据。首次重建需要约 19 GB 下载和额外解包空间；
相机归档约 7.91 GB，解包时只读取清单中的 14 个 JSON，不使用不受约束的 `extractall`。
已有正确资产直接复用，损坏的正式文件不会被静默覆盖。

| 划分 | 参与者 | 相机覆盖/跳变筛选后的候选 | 不同主动作 | 单指令候选 |
|---|---|---:|---:|---:|
| train | P01、P02、P03、P04、P22、P28 | 663 | 391 | 40 |
| validation | P07、P09 | 57 | 32 | 6 |

这是本地试验的参与者互斥划分，不冒充官方 EPIC 测试成绩。720 是计划候选数，
不是已经完成生产分辨率 VAE 编码的样本数；正式编码仍会检查每个窗口的全部 77 帧，
最终可训练数以完整 `stage2d5_manifest.json` 为准。

- 场景描述是明确标注的通用厨房模板，不是人工精细 caption。
- narration 是**观察到的动作描述**；块级指令时间是派生标签，不是真实用户按键/指令记录。
- 数据多数是连续多动作，部分片段开始前已有进行中的动作。`ongoing_at_start` 保留这类标注，
  但不会把“没有新指令”错误定义成“画面必须静止”。
- 相机变化与人的动作天然相关；该数据不能证明文本对动作的因果干预效果。
- 数据采用 **CC-BY-NC-4.0**。下载前需要确认许可，不能仅因基础模型许可更宽松就推断这些视频可商用。
- 视频/RGB 归档绑定官方 MD5 及本地核实的 SHA256；相机归档绑定本地 SHA256，
  **不声称完成了此前未能取得的上游 SHA512 校验**。

### 2.1 2026-11-07 生产语料

在同一语料内扩充到90段视频：84段训练、6段验证，总原始时长约15.11小时；
90个MP4和90个官方RGB归档合计约218.25GB（包含复用的pilot资产，不含另存的相机归档）。
训练参与者为 P01/P02/P03/P04/P06/P11/P12/P22/P23/P25/P26/P27/P28/P30/P35/P37；
验证仍为互斥的 P07/P09，各3段视频。

| 划分 | 对齐后计划窗口 | 最终编码成功窗口 | 最终不同主动作 |
|---|---:|---:|---:|
| train | 11796 | 11791 | 6696 |
| validation | 125 | 125 | 68 |

先对90段视频逐一进行完整77帧抽查，再在实际编码时逐窗口检查全部输入帧。
5个训练窗口因高分辨率帧与对应官方参考帧不匹配而被明确拒绝；未通过放宽阈值或复制帧补齐。
最终11916条记录的latent形状均为 `(20,16,60,104)`，对应77帧、480×832、16FPS。
全量8卡编码及严格合并耗时约4小时39分；顶层manifest只在全部成功/拒绝记录覆盖原计划后发布。

计划共有14891种不同块文本，本地真实UMT5 tokenizer最大57 tokens，没有截断。
生产训练预检使用**最终6696个训练主动作**，在5000步、batch32、25%事件条件下，
最大主动作/单裁剪期望曝光量为 **5.9737**，低于保留的上限8；这不是随机采样逐样本次数的硬上限。
原13,356条Stage2记录用于75%的期望回放，未重新预处理或替换原LMDB。

当前生产manifest为 `data/processed/stage2d5/epic90_20261107_encoded/stage2d5_manifest.json`，
SHA256为 `f0837a051bc561903bc94520b7b011c2fbd2b10a1f3f6662d0f8f88fdb41c11b`。
原pilot的下载清单和100步配置均保留，不与该生产实验混用。

## 3. 方法：可靠的核心，加可消融的轻量改进

### 3.1 因果分块文本路由

20 latent 分为五块，每块 4 latent。由于 causal VAE 首帧特殊，解码后的块长度是
**13、16、16、16、16 帧**，不是五个等长 16 帧块：

| 块编号（从 0 开始） | 首视频帧（从 0 开始） | 开始秒数（16 FPS） |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 13 | 0.8125 |
| 2 | 29 | 1.8125 |
| 3 | 45 | 2.8125 |
| 4 | 61 | 3.8125 |

块 $b$ 的文本是场景、人物、之前已发布指令和本块新指令的组合：

$$
c_b=\operatorname{UMT5}\left(s,\ a,\ u_{<b},\ u_b\right).
$$

每个块**独立送入冻结的 UMT5**。不能先拼接所有未来指令再编码，因为 UMT5 内部的双向注意力
会提前混入未来文本。重复文本在一次 forward 内去重，但不做会让不同 FSDP rank 跳过
collective 的跨 batch 缓存。超过 512 tokens 的单块文本明确报错，不静默截断。

原 cross-attention 的参数名、权重和输出投影全部保留；仅把 clean/noisy 两个流的每个块，
路由到对应的文本块。原 self-attention/PRoPE 因果关系不变。
无动态注册参数、无新文本 KV 缓存，也不使用训练/推理两套不同的图。
相同静态文本重复五次时，在数值容差内退化为原 Stage 2。

数据中主动作对齐块 1 或 2 的边界，其他动作向下量化到所在块的开始。
这可能把次指令提前不足一块发布；原观察起止时间、派生时间和块编号均被保留，不能把量化时间当作精确干预时刻。

### 3.2 主动作均衡，而不是把重复裁剪当成独立数据

一个 narration 可以产生两个触发位置的裁剪。直接均匀抽取裁剪会过度采样有两个有效裁剪的动作。
新 dataset 先对 `primary_narration_id` 建组，再从该组均匀选一个裁剪；裁剪选择使用原
`ResumableTrainingLoader` 记录的 worker RNG，因此可恢复。

事件组与旧 Stage 2 replay 使用虚拟池和分布式 shuffle，pilot 默认**长期期望 50%/50%**，
生产配置通过 `stage2d5_replay_per_event: 3` 改为期望 25% 事件、75% replay；
不是保证每个 microbatch 精确满足比例。主动作虚拟组采用完整整数轮次，避免取模尾部使一部分动作被多采一次。
Replay 在全部合格旧记录中均匀选取，选择 RNG 与裁剪 RNG 均进入恢复状态。
旧库内部保持自然来源分布、每条独立编码记录的起始 20 latent；
旧 caption 原样重复到五块，不换成厨房模板。

启动前分别检查最重主动作组和单个裁剪的**期望曝光量**。100 步、batch 32 对应约 1600 次事件抽取，
pilot 的391个主动作约平均4.09次，而非把663裁剪都视作独立事件。
上限默认 8，属于预算防护，不是每个样本恰好不超过 8 次的随机抽样硬保证。
改成只有 40 个单指令样本后不能仍照抄 100 步，预检会拒绝超预算训练。

### 3.3 事件覆盖率加权 FM

保留 Stage 2/minWM 风格的 flow matching：

$$
x_\sigma=(1-\sigma)x_0+\sigma\epsilon,\qquad v^*=\epsilon-x_0.
$$

设 $q_b\in[0,1]$ 为已知动作在块 $b$ 的视频时间覆盖率；重叠动作取并集，不重复相加。
对事件样本使用

$$
\widetilde w_b=
\frac{1+\alpha q_b}{\frac{1}{5}\sum_{j=0}^4(1+\alpha q_j)},
\qquad
\mathcal L=\mathbb E\left[w(t)\widetilde w_b
\,\|v_\theta(x_\sigma,c_b,C)-v^*\|^2\right].
$$

默认 $\alpha=0.5$，replay 权重恒为 1。每个样本的五块平均权重仍为 1，
所以没有暗中扩大事件池整体损失或改变配置的事件/回放抽样比例。覆盖率只参与**训练损失**，
不作为推理输入，不给模型提供未来事件信息。这只增加很小的标量运算，不额外跑 teacher 或负指令分支。

这是一个可验证、可消融的工程性组合，**不主张这些组件本身是全新的论文算法**。
它针对稀疏动作被背景帧稀释的问题，但是否改善文本执行能力仍需训练后的对照。
没有使用 DMD、对不匹配动作捏造目标视频，或通过增大错误指令误差制造不稳定的对比目标。

## 4. Pilot 默认超参数及理由

| 设置 | Stage2d5 默认值 | 依据/偏离理由 |
|---|---|---|
| 初始化 | 指定 Stage 2 的 EMA | 与此前 EMA 生成基线一致；缺 EMA 报错，不悄悄换 raw |
| 时长、相机、噪声 | 20 latent；原归一化；索引 `[20,980)` | 保留已跑通的短因果条件分布 |
| 监督 | 五块 FM + 覆盖率加权 0.5 | 不增加第二次生成器 forward |
| batch | 1/rank × 8 rank × 4 累积 = 32 | 延续 Stage 1/2 的全局 batch |
| 学习率 | 常数 `2e-6`，无warmup/衰减 | 按用户要求与Stage2对齐；不主张已证明继续训练无害 |
| AdamW / clip | `(0,0.999)`、WD `0.01`、clip `10` | 保持 Stage 2/minWM 风格 |
| 默认步数 | 100 | 限制小型 pilot 的原动作重复曝光；不是收敛结论 |
| 文本丢弃 | 0 | 不随机抹掉本来稀少的事件指令 |
| EMA | 从 step 1，decay `0.99` | 100 步试验中避免沿用 step 200 才启用的空 EMA；需同时看 raw/EMA |
| 保存 | step 2、每 50 步、结束 | 复用完整 model/AdamW/EMA/RNG/data 恢复 |
| 可训练部分 | 默认 `all` | 优先保证动作域适配容量；`--trainable text` 是更保守的低优化器开销消融 |

`text` 模式只训练 text embedding 与各块 cross-attention，冻结其他 generator 参数，
包括相机分支。它仍需把梯度传过冻结层，不保证显存/耗时按参数比例下降。
切换模式、权重、数据或损失参数不能在恢复时静默修改合同。可以使用新输出目录；
本次按用户要求清理旧Stage2d5 checkpoint后重新初始化，未修改旧marker来伪装兼容续训。

### 4.1 5000 步生产配置

`Wan21/configs/stage2d5_epic5000.yaml` 用于经过扩充和实际编码验证的语料，不是把小 pilot
的步数直接乘 50。保持 batch32、AdamW betas/WD、clip10、五块 FM 和相机约定；
LR为**恒定 `2e-6`**，设置 `lr_warmup_steps: 0`、`lr_min_ratio: 1.0`，
EMA从第1步开始、decay `0.999`。`lr_decay_steps: 5000`仍是调度函数的合法跨度，
但下限比例为1使衰减幅度为0，实际每一步都是2e-6。没有将衰减跨度设成会导致除零的0。

原生产配方为100步warmup升到5e-7，再cosine降到1e-7；现已按用户决定直接替换，不另留并行配置。
与Stage2使用相同学习率是明确的实验选择，不是“继续训练一定无害”的结论：
75%回放有助于保持旧分布，但新增动作数据、块文本和加权损失仍会改变梯度。
训练后仍须评估动作执行、相机控制和旧场景回归。

新事件期望比例为25%，5000步约抽取40000条事件样本，因此在默认每个主动作期望不超过8次的限制下，
至少需要5000个有效主动作。生产启动仍以**最终编码成功**的主动作数做预检；元数据候选数不能替代。
本次扩充语料已完成逐视频RGB/相机对齐和逐clip完整编码，实际预算见2.1节；新的数据扩充仍须完成同样检查。
保存节奏为 step2 的初始完整恢复验证、随后每200步以及最终5000步；每次包含 model/EMA/AdamW/RNG/data。

## 5. 运行环境

以下命令均在 **Linux 服务器、仓库根目录**执行。沿用现有环境，不在正在训练的环境升级依赖：

```bash
cd /mnt/3fs/hy/home-hongyuanzhu/mingyu/MAI-WM
export PATH="/mnt/3fs/hy/test_model/.trellis2-runtime/envs/mai/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export GLOO_SOCKET_IFNAME=lo
export TMPDIR=/tmp/maiwm-stage2d5
mkdir -p "$TMPDIR"
```

依赖均已在原 `requirements.txt`/运行环境中存在：PyTorch、FlashAttention、OmegaConf、
NumPy、SciPy、PyAV、OpenCV、requests、LMDB。全新机器按
[operations 环境说明](operations.md#environment)配置；新入口能自行定位仓库 `shared/`。
预训练目录仍须完整包含 DiT config/原权重、`Wan2.1_VAE.pth`、
`models_t5_umt5-xxl-enc-bf16.pth` 和 `google/umt5-xxl/`。Stage 2 的 `model.pt` 不能替代这些资产。

## 6. 下载、计划和编码

**已有预处理包时不必重新下载源视频或运行VAE。** 完整事件语料发布于
[myliu-cn/MAI-WM-Dataset-Stage2d5](https://huggingface.co/datasets/myliu-cn/MAI-WM-Dataset-Stage2d5)：
11916个NPZ及对应事件/相机元数据，48个TAR分片，约47.84GB，许可为CC-BY-NC-4.0。
按数据仓库README使用 `snapshot_download` 下载整包后，在独立目录还原：

```bash
python stage2d5-hub-snapshot/restore_stage2d5.py \
  --snapshot stage2d5-hub-snapshot --output stage2d5-portable-encoded
```

该工具逐分片/逐样本校验，不重新编码或转换tensor精度。默认模式去掉服务器绝对源路径，
一致地重建plan/manifest/receipt哈希，可用于新的训练实验。
**默认可移植manifest SHA256不同，不能直接替换当前严格续训的数据。**
已有运行的精确metadata恢复需使用 `--original-raw-root` 提供原源目录字符串；
工具必须重建出原plan SHA256才接受。相同metadata仍不豁免原checkpoint对数据位置、回放库、
源码、运行环境和拓扑的检查。正在训练时不要覆盖本地事件目录。

下面保留从原始资产重新构建数据的方法；公开包不包含源MP4/RGB归档、相机源归档或旧回放LMDB。

复用服务器已有语料：

```bash
export RAW=/mnt/3fs/hy/home-hongyuanzhu/mingyu/Stage2d5Data/EPIC-KITCHENS-100-Fields
python Wan21/stage2d5_download.py --root "$RAW" --verify-only
```

新机器首次下载时，先阅读 CC-BY-NC-4.0 许可，再明确启用下载：

```bash
export RAW="$PWD/data/raw/stage2d5/epic-fields"
python Wan21/stage2d5_download.py --root "$RAW" --accept-license
```

断网后重跑相同命令即可续传匹配 URL/哈希的 `.part`；服务端忽略 Range 时只重写该任务的临时文件，
不替换既有正式文件。重试有限且逐次输出错误，校验失败不会发布完整清单。
如果上游迁移、要求登录或 checksum 改变，应核对来源后更新锁定清单，不应跳过校验。
完成后生成 `stage2d5_sources.json`；旧 `stage2d5_selection.json` 草案不再是 v2 下载契约。

同语料扩充可使用一个明确列出 `video_id` 与 `split` 的选择 JSON：

```json
{
  "dataset": "EPIC-KITCHENS-100-Fields",
  "license": "CC-BY-NC-4.0",
  "videos": [
    {"video_id": "P22_106", "split": "train"},
    {"video_id": "P07_107", "split": "validation"}
  ]
}
```

选择时必须保持参与者互斥。下载代码从已锁定的官方 `md5.csv` 查询完整视频与 RGB 归档的身份，
验证官方 MD5 后记录 SHA256；缺少官方记录、视频 FPS 不匹配或已知 frame errata 会拒绝。
不会用模型生成的 caption 或无相机的公开视频填充数据量。

```bash
python Wan21/stage2d5_download.py --root "$RAW" \
  --expand-selection /path/to/expanded_video_selection.json \
  --output-selection "$RAW/stage2d5_sources_expanded.json" \
  --accept-license --workers 8
```

这保留原 pilot selection，并输出扩充 selection 及 `.download_lock.json` 复现清单。
下载并发允许1–16个连接；选择文件在下载期间变化会拒绝发布，避免来源身份与实际下载列表不一致。
下载可从 checksum 绑定的 `.part` 续传。对锁定扩充清单做仅校验时，可用
`--manifest "$RAW/stage2d5_sources_expanded.download_lock.json" --verify-only
--output-selection "$RAW/expanded_verified_sources.json"`，不覆盖 pilot。

生成时间/相机合格计划及 CPU 检查：

```bash
mkdir -p data/processed/stage2d5
python Wan21/stage2d5_prepare.py plan \
  --raw-root "$RAW" --selection "$RAW/stage2d5_sources.json" \
  --output data/processed/stage2d5/epic_plan.json

CUDA_VISIBLE_DEVICES="" python Wan21/stage2d5_prepare.py audit \
  --plan data/processed/stage2d5/epic_plan.json \
  --output data/processed/stage2d5/epic_cpu_audit.json
```

`plan` 对每个视频用官方 RGB 参考帧实测相机编号与 MP4 的偏移；不会因最大帧号多 4 就猜偏移为 4。
每个被取样的图像帧必须与对应参考图像匹配；不接受缺失姿态插值/复制帧充数。
OpenCV 畸变必须实际校正，中心裁剪/缩放后同步更新归一化内参。
`audit` 默认每视频一条完整 77 帧样本；`--all-clips` 可检查所有计划窗口，耗时更长。

只有在**明确分配的空闲 GPU**上才执行生产分辨率编码：

```bash
export ENCODED="$PWD/data/processed/stage2d5/epic_encoded"
CUDA_VISIBLE_DEVICES=0 python Wan21/stage2d5_prepare.py encode \
  --plan data/processed/stage2d5/epic_plan.json --output "$ENCODED" \
  --device cuda:0 --allow-gpu
```

中断恢复：

```bash
CUDA_VISIBLE_DEVICES=0 python Wan21/stage2d5_prepare.py encode \
  --plan data/processed/stage2d5/epic_plan.json --output "$ENCODED" \
  --device cuda:0 --allow-gpu --resume
```

需要并行生产编码时，选择8张已分配空闲GPU，添加 `--num-shards 8`：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python Wan21/stage2d5_prepare.py encode \
  --plan data/processed/stage2d5/epic_plan.json --output "$ENCODED" \
  --device cuda:0 --allow-gpu --num-shards 8 --cpu-threads 2
```

每个视频的全部clip分给同一worker，按视频的clip数量确定性均衡分片。
各worker写独立子目录，所有分片完成、每条计划样本都有成功或拒绝记录、合同与SHA256一致后，
才发布顶层完整 manifest。合并产物是同一文件系统内的已验证硬链接，不重复存储所有latent。
恢复时对相同命令增加 `--resume`，不改plan、shape、代码或分片数。
父进程退出时worker会停止；发现非本批次GPU进程时只释放自己的worker，不抢占其他任务。
有效未畸变的官方tar索引按文件身份缓存，避免每个clip重复扫描整段视频的参考帧目录。

也支持 `--device cpu`，此时不需要 `--allow-gpu`；但 CPU 全量 480×832 编码可能很慢。
独立诊断可先在仓库外生成 `--limit-per-split 1` 的计划，再用 `--width 32 --height 32 --device cpu`；
这种数据的形状合同不同，**不得混入生产训练目录**。

每个事件窗口从视频帧重新独立 VAE 编码，计算 FP32、存储 FP16；不裁剪旧长序列的中间 latent 冒充新首帧。
文件大小、SHA256、plan、文本/事件/split 元数据均绑定。FP16 溢出明确失败，不做数值裁剪、
NaN 替换或跳 batch。恢复已完成窗口只做验证，不重复加载 VAE。

## 7. 数据预检、启动与恢复训练

以下是100步pilot示例；本次5000步实验的位置与恢复方法见7.1节。先设置输入与**新的**输出目录：

```bash
export STAGE2_CKPT="$PWD/checkpoints/stage2/short_causal_minwm_stage1cam_20261101_b32/checkpoint_model_003000/model.pt"
export EVENT_MANIFEST="$ENCODED/stage2d5_manifest.json"
export REPLAY_LMDB="$PWD/data/processed/stage2/combined/data"
export CHECKPOINT_DIR="$PWD/checkpoints/stage2d5/epic_pilot_v2"
export LOG_DIR="$PWD/logs/stage2d5/epic_pilot_v2"

CUDA_VISIBLE_DEVICES="" python Wan21/stage2d5_train.py \
  --generator_ckpt "$STAGE2_CKPT" --event_manifest "$EVENT_MANIFEST" \
  --data_path "$REPLAY_LMDB" --logdir "$CHECKPOINT_DIR" --log_dir "$LOG_DIR" \
  --validate-only
```

预检不创建训练进程，检查已编码 manifest/shape/participant 隔离、主动作曝光预算及两类样本读取。
**v1 草案产物不会被静默升级**。同文件/同内容跨 split 会报错；数据 manifest 的文本或事件若与
复制保存的原 plan 不一致，也会报错。

正式运行仅在原训练结束/暂停且 GPU 确认分配给本任务后执行：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NUM_GPUS_PER_NODE=8 MASTER_PORT=29845
export RESUME_FROM=none ALLOW_TRAINING=1
bash Wan21/scripts/training/run_stage2d5.sh
```

5000步生产训练应另外设置 `CONFIG_PATH=Wan21/configs/stage2d5_epic5000.yaml`，
使用从4000步初始化的 Stage2 EMA 和通过生产预检的新事件 manifest；不得复用100步pilot的输出目录。
Launcher 在初始化恢复合同之前固定 `NCCL_CROSS_NIC` 默认值为1，避免第一次FSDP构造与恢复时环境不一致。

launcher 不会杀进程，也不会启动等待式看门狗；选中 GPU 有 compute process 或尚未空闲就拒绝启动。
这是检查而非资源预约，共享服务器仍需资源协调。不要同时启动 Stage 2 和 Stage2d5。
更改 GPU 数量时必须用独立配置重新满足 `batch × ranks × accumulation = total_batch_size`。

恢复 Stage2d5 自己的完整 checkpoint：

```bash
export RESUME_FROM="$CHECKPOINT_DIR"
export LOG_DIR="$PWD/logs/stage2d5/epic_pilot_v2_resume"
bash Wan21/scripts/training/run_stage2d5.sh
```

保留同一 `STAGE2_CKPT`、数据、代码、拓扑、优化配置；恢复会还原 raw model、
AdamW、EMA、随机数和 sampler 游标，而非再次从 Stage 2 的 EMA 初始化。
`RESUME_FROM=none` 才是新实验。不能把旧 Stage 2 的 checkpoint 目录作为 Stage2d5 的恢复输出目录。
任何损坏或合同不匹配都应先解决，不编辑 marker、不伪造成功、不退回 fresh。

<a id="production-run"></a>
### 7.1 当前5000步生产入口

以下是2026-11-07这台服务器的部署记录，不保证此后进程永久存活；重启前必须只读检查。

| 项目 | 实际位置或设置 |
|---|---|
| 初始化 | `checkpoints/stage2/short_causal_minwm_stage1cam_20261101_b32/checkpoint_model_004000/model.pt` 的EMA |
| 配置 | `Wan21/configs/stage2d5_epic5000.yaml` |
| 数据 | `data/processed/stage2d5/epic90_20261107_encoded/stage2d5_manifest.json` |
| 输出 | `checkpoints/stage2d5/epic90_from4000_20261107_b32/` |
| tmux | `maiwm-stage2d5-night:gpu-watch.0` |
| 学习率 | 从第1步开始恒定2e-6，无warmup、无衰减 |
| 当前初始化 | 清理旧warmup checkpoint后，从Stage2/4000 EMA重新开始；不是从旧Stage2d5/2继续 |
| 新日志前缀 | `logs/stage2d5/epic90_from4000_20261107_b32_constant2e6_` |
| 目标 | 总计5000步，不是恢复后再加5000步；全局batch32，每200步完整保存 |

用户要求不保留旧实验，因此仅删除了旧Stage2d5/2目录的10个文件（29,801,590,893字节）
及空的实验目录，Stage2/1000/2000/3000/4000、原回放库和编码数据不动。
没有重写旧checkpoint合同，也没有保留单独的 `stage2d5_epic5000_lr2e6.yaml`。
新的训练仍会在step2、每200步及最终5000步保存完整状态。

部署辅助目录在仓库同级 `WatchingDog/stage2d5_epic90_lr2e6_20261107`：

```bash
cd /mnt/3fs/hy/home-hongyuanzhu/mingyu/MAI-WM
WORK=../WatchingDog/stage2d5_epic90_lr2e6_20261107
tmux display-message -p -t maiwm-stage2d5-night:gpu-watch.0 \
  'pane=#{pane_id} dead=#{pane_dead} pid=#{pane_pid}'
tail -f "$WORK/watchdog.log"
# 训练实际启动后，该文件出现并持续接收原生训练输出
tail -f "$WORK/training_console.log"
```

实际启动后，同目录 `training_launch.json` 记录runner身份、fresh/resume方式和精确日志目录；
训练未启动时该文件尚不存在。`watchdog_state.json`区分等待资源与已启动runner，
不能仅凭旧 `OvernightStage2d5` 的启动记录判断当前运行状态。

第一次只允许在已清理的输出路径初始化，并写入独占fresh尝试记录。
之后只恢复同一新配方最新完整checkpoint；已有不完整实验却没有完整checkpoint时明确报错，
不会悄悄再次从Stage2重来。需要人工检查失败原因，不能删除尝试记录来绕过错误。
新wrapper为 `run_stage2d5_lr2e6.sh`，旧 `train.0` 窗格不再作为推荐入口。
旧 `maiwm-stage2-stage1cam:gpu-watch` 固定的Stage2/3800已经按要求删除，**不要再启动旧watcher**。
Stage2d5每200步的checkpoint属于新实验，不应用“只保留1000整数倍”的旧Stage2清理规则。

### 7.2 Stage2d5资源等待看门狗

旧warmup训练在112步后被外部信号终止，后续重启未产生新的完整checkpoint；
它的第2步checkpoint现已按用户要求清理。当前看门狗使用仓库已修改的恒定2e-6配方：

| 项目 | 设置 |
|---|---|
| tmux | `maiwm-stage2d5-night:gpu-watch.0` |
| 脚本 | 仓库同级 `WatchingDog/stage2d5_epic90_lr2e6_20261107/watch_stage2d5_lr2e6.py` |
| 初始等待 | 沿用此前已结束的一小时等待期限；此次切换不重新增加一小时 |
| 后续检查 | 每60秒；8卡均无compute process、每卡显存低于1024MiB、利用率不超过5%、实验锁空闲 |
| 启动确认 | 3秒后再次检查，并由原生launcher再次检查；没有额外5分钟稳定空闲门槛 |
| 初始化/恢复 | 第一次从Stage2/4000 EMA初始化；之后只恢复恒定2e-6配方的完整checkpoint |
| 退出行为 | 只启动一次；训练退出后看门狗结束，不自动无限重试、不抢占或停止其他任务 |

batch32、总计5000步、每200步保存、75%回放/25%事件不变。
看门狗绑定当前配置、代码与数据指纹；不动态改参数，不忽略恢复不匹配。

只读查看等待状态：

```bash
tmux display-message -p -t maiwm-stage2d5-night:gpu-watch.0 \
  'pane=#{pane_id} dead=#{pane_dead} pid=#{pane_pid}'
tail -f ../WatchingDog/stage2d5_epic90_lr2e6_20261107/watchdog.log
```

同目录 `watchdog_state.json` 每分钟更新等待原因、GPU指标、PID/starttime与下一步计划。
`watchdog_contract.json` 保存继承的最早检查期限；期限已到不等于GPU一定可用。
真正启动后，输出写入新目录的 `training_console.log`，精确运行目录由 `training_launch.json` 给出。

确认看门狗窗格已结束后，重新进入每60秒检查资源的流程：

```bash
tmux respawn-pane -t maiwm-stage2d5-night:gpu-watch.0
```

不加 `-k`；看门狗存活时不要同时重启旧 `train.0` 窗格，也不要运行旧warmup看门狗脚本。
已经尝试过训练后，缺失/损坏的完整checkpoint、源码/配置/数据合同变化会阻止启动，不会回退到fresh。
该工具不是资源预约，也不能阻止管理员或外部资源管理程序终止任务。

## 8. 分块指令推理与对照

仓库提供 `Wan21/configs/stage2d5_schedule.example.json`：

```json
{
  "scene": "An egocentric view of an indoor kitchen.",
  "character": "The camera wearer.",
  "events": [{"block": 2, "text": "Open the cupboard."}]
}
```

文本控制人的动作/场景事件；相机仍是独立的 `--trajectory` 或 `--camera_npz` 输入。
`camera_npz` 需要 `(20,4,4)` 的 OpenCV w2c `viewmats` 和 `(20,3,3)` 的归一化 `Ks`，
可直接读取某个已编码样本的 NPZ。轨迹字符串总间隔数须为 19。

```bash
CUDA_VISIBLE_DEVICES=0 python Wan21/stage2d5_infer.py \
  --checkpoint_path "$CHECKPOINT_DIR/checkpoint_model_000100/model.pt" \
  --schedule Wan21/configs/stage2d5_schedule.example.json \
  --trajectory 'w*19' --seed 0 --allow-gpu \
  --output outputs/stage2d5/command.mp4

CUDA_VISIBLE_DEVICES=0 python Wan21/stage2d5_infer.py \
  --checkpoint_path "$CHECKPOINT_DIR/checkpoint_model_000100/model.pt" \
  --schedule Wan21/configs/stage2d5_schedule.example.json \
  --trajectory 'w*19' --seed 0 --allow-gpu --ablation no-events \
  --output outputs/stage2d5/no_events.mp4
```

默认 50 步 UniPC、shift 5、CFG 3；可用 `--use_raw` 与 `--use_ema` 对比。
输出包括 MP4、参数/哈希 JSON 和 `.latent.npz`。入口拒绝覆盖既有结果。
使用 `--stage2-baseline --checkpoint_path "$STAGE2_CKPT"` 可得到“只安装文本路由、未微调”的 Stage 2 基线。

至少比较：路由基线、微调后有/无指令、替代动作、改变触发块，以及旧画廊/街景相机控制回归。
应固定 raw/EMA 选择、相机、噪声、seed、采样器和场景文字；只改本次测试的指令条件。
对第 2 块开始的文本干预，前 8 latent 理应不变；后续有变化只是**文本敏感性**，
并不等于正确执行“开门/关门”。多人标注或动作识别辅助评估仍需区分正确动作、错误动作与图像形变。
验证集与 replay 回归不要用于反复挑选训练样本或悄悄重分 split。

## 9. 已完成的检查与未完成的验收

2026-11-05 在仓库外 CPU 工作区完成：

- 14 项单元检查：静态路由等价、未来文本输出/梯度隔离、块边界、恢复数据顺序、
  权重归一化、曝光预算、断点 HTTP/完整性和路径处理。
- 3 类原审查故障注入：修改 receipt 文本、跨 split 同内容、FP16 溢出均明确拒绝。
- 实际 2-rank CPU FSDP/BF16 小模型，连续 4 步与保存 step 2 再恢复到 4 的
  model/AdamW/EMA/RNG/data/指标逐 bit 相同。
- 小模型两组 5×50 UniPC 自回归推理、共 1000 次 forward；修改第 2 块指令不影响前 8 latent。
- 已有 14 段真实数据的 pinned hash 核对，每视频一条完整 77 帧相机/像素对齐审计。
- 实际 Wan VAE 权重在 CPU 编码 2 个真实 train/validation 窗口，
  使用 32×32 空间分辨率，得到 `(20,16,4,4)`，完成态恢复不重编码。
- 当前计划 1312 种独立块文本，真实本地 UMT5 tokenizer 最大 54 tokens，没有截断。

2026-11-07在明确获准的资源上完成过以下检查；其中训练数值与保存/恢复记录属于随后已清理的旧warmup配方：

- 36项部署CPU回归；生产25%/75%混合、预热与EMA配置的实际2-rank CPU FSDP恢复等价检查。
- 两个真实77×480×832窗口的GPU VAE编码及完成态恢复，恢复前后manifest SHA256一致。
- 上述90视频全量编码、严格合并及5000步实际数据预算预检。
- 真实Wan生成器、原生8卡FSDP/BF16、batch32的训练step1/2及完整checkpoint2保存。
- CPU校验全部9个checkpoint payload与8个rank状态，然后实际从step3恢复并完成step4/5。
  恢复后的loss分别约0.09845/0.10560/0.09361，梯度范数均有限且大于0；
  首个恢复step约63.84秒，随后两个step约34.06/34.03秒。这是短时观察，不是长期吞吐保证。
- 调度器对正常退出后tmux窗格消失的误判已在仓库外修复，6项CPU回归通过；
  未重写checkpoint合同、未改动训练代码、未重复初始化模型。

当前恒定2e-6修改已通过18项CPU配置/调度/看门狗检查：
实际调度函数的全部5000次更新均为2e-6，与Stage2实际配置一致；
默认pilot同样无warmup/衰减；5000步真实数据预算预检通过，事件抽取期望比例仍为25%。
这些检查不替代新配方的CUDA训练及质量评估。看门狗会等待明确空闲的8卡，不抢占其他任务。

原Stage2按要求在完整4000保存后停止，当前实验保留1000/2000/3000/4000；
其八个匹配条件视频位于 `outputs/stage2_4000_four_actions_20261107/`。
这些视频仍有回访尺度/布局漂移，不能据此宣称长程记忆已解决。

**仍未完成的是Stage2d5生成质量、动作执行准确率与回放能力保持的评估，以及5000步训练本身。**
真实CUDA保存/恢复已跑通不等于做过原生“不中断训练 vs 中断恢复”的逐bit对照，
也不能仅凭初期loss或一段生成视频宣布文本控制有效。

参考：沿用 [minWM](https://github.com/shengshu-ai/minWM) 的短因果 teacher-forcing/FM 路线；
数据契约来自 [EPIC-KITCHENS annotations](https://github.com/epic-kitchens/epic-kitchens-100-annotations)
及 [EPIC Fields](https://www.robots.ox.ac.uk/~vgg/data/epic-fields/)。本实现的采样/加权/路由组合应通过上述消融验证，
不以引用代替自己的实验结论。
