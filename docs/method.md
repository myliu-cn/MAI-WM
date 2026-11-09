# 方法设计：短程因果转换与 GeoRecall

[项目入口](../README.md) · [配置与运行指南](operations.md)

本文描述 **2026-11-02 代码中已实现的行为**，将训练目标、几何假设和质量结论分开。Stage 2 正在进行短程因果训练；Stage 3 尚未正式训练。GeoRecall 是现有几何投影、可学习多视角融合和记忆条件化思想的组合，不宣称其组成算子为首次提出。

## 1. 分阶段目标

```text
Wan2.1-T2V-1.3B
  -> Stage 1: 双向 DiT + PRoPE 相机适配
  -> Stage 2: 短程、分块因果 teacher forcing
  -> Stage 3: 长程来源 + GeoRecall 记忆召回
  -> 后续研究: memory-aligned 少步初始化与分布匹配蒸馏
```

Stage 1 保留整段双向生成，建立相机条件视频先验；Stage 2 只改变短程依赖方向，先学习可靠的自回归转移；Stage 3 再引入显式历史读出和长间隔回访。当前两阶段目标都是监督式 Flow Matching（FM），**没有 DMD critic/fake-score，也没有完整长程 self-rollout 训练**。

| 符号 | 含义 |
|---|---|
| $x_i$ | 第 $i$ 个干净视频 latent；默认形状 $16\times60\times104$ |
| $X_j$ | 四个连续 latent 构成的第 $j$ 个时间块 |
| $c$ | 文本条件 |
| $E_i=[R_i\mid t_i]$ | 齐次 OpenCV world-to-camera 外参，形状 $4\times4$ |
| $K_i$ | 归一化到图像坐标的 $3\times3$ 内参 |
| $A$ | 当前可用的相机外参与内参集合 |
| $\sigma$ | 实际噪声比例；调度器时间值为 $\tau=1000\sigma$ |
| $\epsilon$ | 与目标同形状的标准高斯噪声 |
| $v_\theta$ | 网络预测的 FM 速度 |

以下 $\operatorname{MSE}$、SmoothL1 和 $L^1$ 均按实现对相应元素取平均；不能把块数增加直接解释为独立样本数等比例增加。

<a id="data-camera"></a>
## 2. 数据、首帧与相机约定

### 2.1 已有数据，不重新编码

Stage 1 使用固定短片 LMDB；Stage 2/3 复用已有长轨迹 LMDB。长库每条记录包含：

| 字段 | 内容 |
|---|---|
| `latents` | `(F,16,60,104)`，FP16 存储 |
| `poses` | `(F,7)`：`[tx,ty,tz,qx,qy,qz,qw]`，OpenCV w2c |
| `intrinsics` | `[fx,fy,cx,cy]`，按图像宽高归一化 |
| `prompts` | 该来源的 caption |
| `lengths` | 有效 latent 数 |
| `temporal` | 来源标识、源/目标 FPS、源帧范围、视频帧数及采样模式 |

当前合并库为 **13356 行：3236 个 Sekai 窗口、10120 个 DL3DV 窗口**。自然采样是按记录 shuffle，不按视频时长加权，也不是每步固定配额；同一视频的多个窗口并非独立场景。训练/评估划分应按原视频或场景隔离，避免重叠窗口泄漏。

Sekai 的 `fixed_fps` 记录使用真实源 FPS；DL3DV 为 `ordered_images`，源 FPS 为空。当前 DL3DV 使用通用 caption，不自动生成逐场景语义标注。16 FPS 输出时长不应反推为所有来源的真实时间跨度。

### 2.2 为什么 Stage 2 固定取开头 20 个 latent

Wan 因果 VAE 首次处理 1 帧，之后每次处理 4 帧，并沿用历史卷积缓存。因此从长 latent 中间切出的首个元素，不等价于重新开始编码一个视频时的首帧 latent。

当前 Stage 2 固定 `crop_start=0`，取每条**独立编码记录**的前 20 个 latent，不做中间随机裁剪。“记录开头”是该记录重置 VAE 缓存的位置，不一定是原 MP4 的第 0 帧。Stage 3 的长历史读取与目标窗口选择是另一套逻辑，不受此短程裁剪限制。

对于 $F$ 个 latent，输出帧数和播放时长分别为：

$$
N_{\mathrm{video}}=4F-3,\qquad
T_{\mathrm{play}}=\frac{4F-3}{f_{\mathrm{out}}}.
$$

在 16 FPS 下，$F=20,84,124$ 分别输出 77、333、493 帧，即 4.8125、20.8125、30.8125 秒。最后一个相机采样时刻与最后一帧显示结束时刻相差一个输出帧间隔。

### 2.3 首相机对齐和单位位移

相机局部轴为 $+X$ 向右、$+Y$ 向下、$+Z$ 向前。w2c 的 $t_i$ 不是世界坐标中的相机位置；理想刚体相机中心为 $C_i=-R_i^\mathsf{T}t_i$。

Stage 1 的训练数据加载入口和 Stage 2 共用 [camera_trajectory.py](../Wan21/wan_utils/camera_trajectory.py)。先以首相机对齐：

$$
E_i'=E_iE_0^{-1}
=
\begin{bmatrix}
R_iR_0^{-1} & t_i-R_iR_0^{-1}t_0\\
0&1
\end{bmatrix}.
$$

对当前短窗口计算一个尺度：

$$
s=\max_{0\le i<20}\|t_i'\|_2,\qquad
\hat t_i=
\begin{cases}
t_i'/s,&s>10^{-6},\\
t_i',&s\le10^{-6}.
\end{cases}
$$

旋转和内参不随 $s$ 缩放。Stage 2 训练与推理都对**整个 20-latent 窗口计算一次**，不逐四帧块重新计算，也不读取该窗口之后的相机。

| 情况 | 实际行为 |
|---|---|
| 精确零平移或完全重复的相机姿态 | 保持零平移 |
| 非零但最大位移不超过 `1e-6` | 原样保留微小量；不放大，也不强制清零 |
| 超过阈值的微小估计噪声 | 仍可能被归一化放大；阈值不是静止/坏标注检测器 |
| 同方向等长走三步：位置 $0,d,2d,3d$ | 变成 $0,1/3,2/3,1$ |
| 前进再返回：位置 $0,d,0$ | 变成 $0,1,0$，不是按累计路程分配 |

这保留路径形状、方向和相对速度，但移除了整段绝对平移幅度；单位 1 不是 1 米。同一条路径整体乘二，归一化后相机条件不变。长程交互需要固定参考尺度、近静止识别和训练/推理配套设计，**尚未纳入当前短程配方**。

数值实现只在 FP64 中求逆参考旋转的 $3\times3$ 矩阵，采用：

$$
D_i=(R_i-R_0)R_0^{-1},\quad
R_i'=I+D_i,\quad
t_i'=(t_i-t_0)-D_it_0.
$$

它与上述首相机对齐公式等价，同时让重复姿态精确归零，避免含巨大平移的通用 FP32 $4\times4$ 求逆污染旋转。结果输出 FP32，再转模型精度。**数值有限不等于相机标签物理正确**；已有极端错误平移没有因此被修复或过滤。

上述“共享实现”指训练数据路径及当前 Stage 2 推理。Stage 1 历史 CLI 的字符串相机分支存在不同处理，公平对照需核对实际输入矩阵，见[运行指南](operations.md#inference-controls)。

## 3. Stage 1：双向相机条件适配

从 Wan2.1 底模开始，使用 PRoPE 让注意力依赖对应的外参/内参，并训练相机条件生成。PRoPE 在普通 RoPE 注意力旁提供投影变换分支与可学习输出投影；它是相机条件机制，**不是显式三维地图或几何一致性硬约束**。

一段短视频共享噪声级别，采用整段双向 FM：

$$
Z^\sigma=(1-\sigma)X+\sigma\epsilon,\qquad
\mathcal L_1=
\mathbb E\!\left[
w(\sigma)\operatorname{MSE}
\bigl(v_\theta(Z^\sigma,c,A),\,\epsilon-X\bigr)
\right].
$$

Stage 2 严格继承已训练生成器及 PRoPE 参数，而不是重新随机初始化相机分支。双向模型可以联合调整整段视频；因果化后已生成块不可回改，不能期待仅替换 mask 就无损保留所有质量。

## 4. Stage 2：五块短程 teacher forcing

### 4.1 可见性与监督范围

训练输入由 clean/noisy 两个流组成，块内保留双向注意力：

| Query | 允许读取的内容 |
|---|---|
| clean 块 $j$ | clean 块 $0,\ldots,j$ |
| noisy 块 $j$ | clean 块 $0,\ldots,j-1$ 和自己的 noisy 块 |
| noisy 块 $j$ 不可读取 | 本块 clean 答案、未来 clean、其他 noisy 块 |

clean 状态本身也是块因果的，避免未来信息经多层隐藏状态绕回早期目标。所有五块均参与直接监督；不存在“两块 loss、其他只做上下文”的限制。

### 4.2 噪声、权重与 FM

训练噪声表有 $N=1000$ 项，shift 为 $\gamma=5$。用 $k$ 表示**表索引**：

$$
u_k=1-\frac{k}{N},\qquad
\sigma_k=\frac{\gamma u_k}{1+(\gamma-1)u_k},\qquad
\tau_k=N\sigma_k.
$$

每块独立均匀采样 $k_j\in\{20,\ldots,979\}$，四个 latent 共享该块噪声等级；它不是在实际 $\sigma\in[0.02,0.98]$ 上均匀采样。对应 $\sigma$ 大致覆盖 0.09686–0.99593。

调度器的 bell-shaped 权重在完整表上归一化：

$$
b_k=\exp\!\left[-2\left(\frac{\tau_k-N/2}{N}\right)^2\right],
\qquad
w_k=\frac{N(b_k-\min_\ell b_\ell)}
{\sum_{\ell=0}^{N-1}(b_\ell-\min_r b_r)}.
$$

目标块和损失为：

$$
Z_j^{\sigma_j}=(1-\sigma_j)X_j+\sigma_j\epsilon_j,
\qquad
V_j^*=\epsilon_j-X_j,
$$

$$
\mathcal L_2=
\mathbb E\!\left[
\frac15\sum_{j=0}^{4}
w_{k_j}\operatorname{MSE}
\bigl(v_\theta(Z_j^{\sigma_j},X_{<j},c,A),\,V_j^*\bigr)
\right].
$$

实际实现沿用 minWM Wan 路径的 CPU 高斯噪声生成与工作精度混合；时间值和 loss 权重保持 FP32。训练没有文本条件丢弃、历史加噪、记忆检索、replay 或 DMD。完整参数以[配置文件](../Wan21/configs/stage2_short_causal.yaml)及运行指南的表格为准。

### 4.3 推理与暴露偏差

推理逐块生成，每块使用独立的 50 步 UniPC solver、shift 5、CFG 3。过去的已生成 latent 作为零噪声 clean context，重算完整前缀，不使用新的跨步 KV cache。当前块的 clean 占位值被 mask 屏蔽。

CFG 与 flow 到干净样本的关系分别为：

$$
v_{\mathrm{CFG}}=v_{\mathrm{neg}}+
\omega(v_{\mathrm{pos}}-v_{\mathrm{neg}}),
\qquad
\hat X_0=Z^\sigma-\sigma v_{\mathrm{CFG}}.
$$

训练使用真实历史，推理使用自身历史，因此仍有 exposure bias。相机回到相同位置也不保证物体身份、布局或动态状态恢复。当前配方对齐 minWM 的指定训练/采样设置，但数据、尺度约定、batch、预算、EMA 与推理缓存实现不完全相同，不能称为严格复现。

## 5. Stage 3：GeoRecall 长程记忆

### 5.1 逐帧多尺度特征

[ObservationEncoder](../Wan21/stages/stage3/memory.py)对每个历史 latent 独立编码：

```text
16 x 60 x 104
  -> PixelUnshuffle(2): 64 x 30 x 52
  -> residual CNN: fine features
  -> stride-2 CNN + GroupNorm + resize: coarse features
  -> concatenate: 128 x 30 x 52
```

PixelUnshuffle 是无损重排，细节残差末层初始为零；粗尺度分支可学习更大感受野。没有跨时间卷积或 BatchNorm，不让未来帧参与早期特征统计。历史特征在推理时每条观测编码一次，可跨去噪步缓存。

这不是字节压缩：特征元素数约为原 latent 的两倍，124 帧 BF16 特征为 `124 × 128 × 30 × 52 × 2` 字节，约 47.2 MiB（49.5 MB）。收益在于不将全部历史 token 送入大 DiT；投影、缓存及输出视频仍有内存和计算成本。

### 5.2 相机与深度假设确定候选对应

对目标相机 $q$ 和历史相机 $s$：

$$
T_{s\leftarrow q}=E_sE_q^{-1}
=\begin{bmatrix}R_{sq}&t_{sq}\\0&1\end{bmatrix},
\qquad
X_q(d)=dK_q^{-1}\tilde u_q,
$$

$$
\tilde u_s(d)\sim K_s\bigl(R_{sq}X_q(d)+t_{sq}\bigr).
$$

$\tilde u_q$ 是归一化图像坐标中的齐次目标像素。每个 query 使用 8 个对数间隔深度候选，实际深度为有效历史最大相机基线的 `0.02–10` 倍；近零基线采用单位尺度。尺度只统计当前允许的历史。

排除相机后方和图像范围外的候选，用 `grid_sample` 提取来源特征。有平移时，仅靠一个相机变换不能确定唯一的图像 warp，因此需要深度假设。候选合法性不是遮挡真值，也不代表模型已经恢复真实深度。

### 5.3 深度融合、视角融合和去重

令 $f_{qsd}(u)$ 为投影后候选特征，query 特征由当前 noisy latent 编码。候选分数综合内容相似度、相对位姿、历史年龄和深度：

$$
a_{qsd}(u)=
(1-\sigma_q)^2\lambda\,
\operatorname{cos}\bigl(Q_q(u),f_{qsd}(u)\bigr)
+b_\psi(R_{sq},t_{sq},\mathrm{age},\log d)
+p(R_{sq},t_{sq}).
$$

$\lambda$ 是限制在 1–20 的可学习温度系数；$p$ 是位置/旋转的保守先验。高噪声时压低内容相似度作用，避免将随机纹理作为检索依据。

先对**同一视角内的合法深度**做 masked softmax，得到融合特征 $\bar f_{qs}$。视角证据使用候选分数的 log-mean-exp，避免仅因有效深度候选多而增加权重。

相机条件低秩通道适配作用在已投影特征上：

$$
V_{qs}=(I+U_\psi(R_{sq},t_{sq})B)\bar f_{qs},
\qquad U_\psi\in\mathbb R^{128\times4},\quad
B\in\mathbb R^{4\times128}.
$$

$U_\psi$ 的末层零初始化，初始变换为 identity。它不是直接用 $4\times4$ 相机矩阵乘 latent 通道，也不构成严格 SE(3) 等变网络。

近乎相同的相机、内参和内容被识别为重复观测。若来源 $s$ 的重复数量为 $n_{qs}$，视角融合使用：

$$
\beta_{qs}(u)=
\operatorname{MaskedSoftmax}_s
\bigl(\ell_{qs}(u)-\log n_{qs}\bigr),\qquad
F_q(u)=\sum_s\beta_{qs}(u)V_{qs}(u).
$$

对于分数相同的重复记录，$n\exp(\ell-\log n)=\exp(\ell)$，因此复制观测不会额外放大其总质量。计数只使用允许读取的过去，不把不同视角简单当成重复物体删除。

最后经 `1x1 Conv + PixelShuffle(2)` 得到 16 通道 latent-shaped 记忆提示 $r_q$。没有合法投影的位置被覆盖 mask 置零。

### 5.4 记忆如何进入生成器

提示在**原 DiT patch embedding 之前**加到 noisy latent，而不是增加每层 cross-attention 或额外历史 token：

$$
\tilde Z_q^\sigma
=Z_q^\sigma+
\sigma_q\,\tanh(g)\odot r_q\,m_{\mathrm{keep}}.
$$

$g$ 是零初始化的逐通道 gate，$m_{\mathrm{keep}}$ 控制 memory dropout。初始 $g=0$ 时不会改变原 Stage 2 backbone 的输出；几何覆盖不足时仍依赖生成先验。

**扩散状态仍是 $Z^\sigma$，不是 $\tilde Z^\sigma$。** FM 标签及 $\hat X_0=Z^\sigma-\sigma v$ 都按原状态计算，避免把记忆条件残差误当成 ODE 的真实状态变化。新增模块约 0.208M 参数，其小参数量不等于低总计算成本或已证明有效。

### 5.5 因果约束与主损失

每个目标 query 只能读取该块开始之前的观测：

$$
\mathcal H_q=\{s:\operatorname{frame}(s)<
\operatorname{startOfBlock}(q)\}.
$$

约束覆盖特征读取、深度尺度、softmax 和重复计数。训练缓存即使含有较后帧，也不能通过这些统计泄漏到较早目标。

常规前向为 1 个近期块（4 latent）加 4 个目标块（16 latent）。15% bootstrap 使用前 16 latent、无近期前缀，覆盖 T2V 起始。主损失为：

$$
\mathcal L_{\mathrm{FM},3}=
\mathbb E\!\left[
\frac14\sum_{j=0}^{3}
w(\sigma_j)\operatorname{MSE}
\bigl(v_\theta(Z_j^{\sigma_j},\mathcal H_j,c,A),
\epsilon_j-X_j\bigr)
\right].
$$

2026-11-09起，Stage 3 的目标噪声与 Stage 2 对齐：CPU生成工作精度高斯噪声，噪声表索引为`[20,980)`，每四个latent共享索引，按scheduler的sigma在工作精度下混合；文本dropout为0。主干恒定LR `2e-6`，AdamW betas `(0,0.999)`、WD `0.01`、clip `10`。新增约0.208M记忆参数单独使用恒定LR `2e-5`，不对预训练主干普遍加大学习率。

保留长程任务所需的差异：历史噪声上限0.03，半数样本历史完全干净，首块始终干净；memory dropout为0.1。它们是对真实历史的受控扰动，不是来自模型自由生成的完整Self Forcing轨迹。新训练从Stage2/4000 EMA初始化；恢复Stage3时必须加载原始训练权重及对应AdamW/EMA/RNG/数据状态，不能用EMA替换续训主干。

### 5.6 已观察视角回读与回访采样

辅助回读以一个已存观察 $i$ 的相机发出查询，图像 query 设为零，允许读取 $s\le i$，不允许读取 $i$ 之后的观测。其目标是读回已写入的内容：

$$
\mathcal L_{\mathrm{read}}=\operatorname{SmoothL1}(\hat x_i,x_i),
$$

$$
\mathcal L_{\mathrm{edge}}=
\operatorname{mean}|\nabla_h\hat x_i-\nabla_hx_i|
+\operatorname{mean}|\nabla_w\hat x_i-\nabla_wx_i|,
$$

$$
\mathcal L_3=\mathcal L_{\mathrm{FM},3}
+0.1\mathcal L_{\mathrm{read}}
+0.01\mathcal L_{\mathrm{edge}}.
$$

空间差分在 latent 空间计算，不是 RGB 感知损失。回读允许看到已经保存的自身，不等于未来生成可以读取当前块答案；回读收敛也不能证明新视角生成可靠。

数据集在线查找“离开后返回”的位姿候选：至少间隔 16 latent；位置差不超过历史尺度的 10%，旋转差不超过 15°；中途位移 excursion 至少 25% 或旋转 excursion 至少 30°。有候选时以 50% 概率优先选取，其他情况沿真实均匀/尾段窗口采样。`revisit_available` 与 `revisit_selected` 记录实际覆盖，不能将配置概率当成全库真实回环率。

不反转 latent、不拼接不同场景、不复制未来帧来制造回环。

现有库的3236条`fixed_fps`记录均覆盖124 latent；10120条`ordered_images`仍只作为辅助几何来源。课程在已完成步数0/500/1500切换32/64/124 latent，总预算5000步，不重新编码数据。2026-11-09按固定随机种子对每个horizon抽查48条定时来源，分别仅0/1/2条有符合上述阈值的回访候选；这是小样本诊断而非全库比例，不能保证回环训练充分。

### 5.7 推理范围与尺度边界

每四个目标块建立一个局部 backbone 窗口：保留最近一块，随后逐块加入已生成 context；下一组重新保留最近一块。GeoRecall **每块**查询全部允许的历史，CNN 特征可缓存，但依赖 noisy query 的注意力权重不能跨去噪步缓存。

局部backbone与Stage2一样，使用**整个已给定局部相机窗口的最大位移**定尺度：常规窗口20 latent，起始窗口16 latent，窗口内逐块沿用；几何记忆仍使用来源相机做相对投影。旧实现只取“近期前缀＋第一目标块”定尺度，先静止后移动时会把后续平移异常放大。真实启动样本出现约293倍条件放大和PRoPE梯度异常，因此训练与推理已同步修正，不是通过裁掉样本或提高梯度裁剪阈值掩盖问题。

这一接口需要预先给出本局部窗口的相机控制，与Stage2短程接口一致；修改窗口内较后相机可改变归一化尺度，**不承诺未来相机未知时的逐步交互等价性**。未来视频latent仍受因果mask隔离，记忆检索尺度也只用可读历史。它不是统一米制/无限时长控制策略。默认上限128 latent，超限报错而非静默丢弃历史；输出缓存和投影开销随已用长度增长。

推理默认与Stage2统一为50步UniPC、shift5、CFG3，优先使用EMA；配置中的`sampling_solver`实际传入每个块的solver，不再隐式使用Euler。局部窗口会滚动重置，记忆仍覆盖全部合法历史，因此不宣称两阶段全部输入等价。

## 6. 评估原则与后续蒸馏

首先保持相同场景、相机矩阵、初始噪声、分辨率、solver、步数、CFG、负提示词和 raw/EMA 角色，比较画质、动作方向/幅度、块边界跳变、冻结和回访身份一致性。返回朝向不一定返回空间原点，必须核对相机终点。

诊断时区分真实历史条件与自生成历史条件：前者好、后者差主要提示 rollout 分布偏移；两者都差应先排查数据、条件和单步转移。GeoRecall 应同时记录 coverage、memory gate、回读误差，以及同权重 `--no_memory` 对照。该开关不跳过记忆计算，不能用于纯速度收益测量。

已有工程回归覆盖因果边界、共享相机、静止与极端位姿、零 gate、重复质量、梯度、LMDB 和完整恢复；这些不是 20–30 秒质量验收。Stage 3 尚无长程生成质量结论，不能据此承诺回环必然一致。

后续蒸馏应让 teacher/student 读取一致的 memory/camera 状态，并在可靠少步初始化后使用真正的生成历史。当前存在的旧 ODE/CD/DMD 入口不能直接视为兼容 GeoRecall。也不能把偏离原视频布局的自由生成历史，与原下一帧强行配对回归，冒称完整 Self Forcing。

## 7. 实现索引与参考

| 内容 | 实现 |
|---|---|
| 阶段训练与完整恢复 | [common.py](../Wan21/stages/common.py)、[training_resume.py](../Wan21/wan_utils/training_resume.py) |
| Stage 2 数据、目标与采样 | [dataset.py](../Wan21/stages/stage2/dataset.py)、[model.py](../Wan21/stages/stage2/model.py)、[inference.py](../Wan21/stages/stage2/inference.py) |
| 因果 mask 与 PRoPE | [causal_model.py](../Wan21/wan/modules/causal_model.py)、[prope.py](../Wan21/wan/modules/prope.py) |
| 几何、编码与召回 | [geometry.py](../Wan21/stages/stage3/geometry.py)、[memory.py](../Wan21/stages/stage3/memory.py) |
| GeoRecall 损失、取样与 rollout | [model.py](../Wan21/stages/stage3/model.py)、[dataset.py](../Wan21/stages/stage3/dataset.py)、[inference.py](../Wan21/stages/stage3/inference.py) |

主要参考：

- [Wan2.1](https://github.com/Wan-Video/Wan2.1)：DiT、文本编码器和因果 VAE 基座。
- [minWM 固定版本 Wan TF 配方](https://github.com/shengshu-ai/minWM/blob/2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff/configs/wan21/action2v/train/stage1_ar_tf.py)与[推理配置](https://github.com/shengshu-ai/minWM/blob/2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff/configs/wan21/action2v/infer/stage1_ar_tf.py)：短程因果转换和后续蒸馏的阶段分工。
- [WorldPlay](https://github.com/Tencent-Hunyuan/HY-WorldPlay)、[WorldPlay2](https://github.com/WorldPlay2/WorldPlay2)：历史条件、长程监督与蒸馏分离；本项目不是其完整复现。
- [MVSNet](https://arxiv.org/abs/1804.02505)、[IBRNet](https://arxiv.org/abs/2102.13090)：深度假设投影与可学习多视角融合；本实现不引入外部 NeRF/体渲染框架。
- [Self Forcing](https://arxiv.org/abs/2506.08009)、[LongLive](https://github.com/NVlabs/LongLive)：自生成历史与长程训练分布对齐；不应把它们的效果仅归因于一个缓存或 memory 开关。

历史 CCM/PAM-TF 配方仍可通过原配置和对应源码快照追溯，简要索引见[运行指南附录](operations.md#legacy)。
