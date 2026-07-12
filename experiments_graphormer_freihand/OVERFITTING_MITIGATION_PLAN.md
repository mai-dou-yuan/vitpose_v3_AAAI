# FreiHAND Graphormer 过拟合分析与轻量化方案

## 1. 结论摘要

当前训练 MPJPE 约 6 mm、evaluation MPJPE 约 25 mm，确实存在明显泛化差距，但不应只归因于 Graphormer 太大。代码检查显示，优先级更高的问题是：

1. 当前 `FreiHAND_sampled_train_quarter` 并没有保留 32,560 个不同姿态，而是按编号每隔 4 张取一张。FreiHAND 的四组图像中，相隔 32,560 的样本共享同一 3D 姿态。因此当前 32,560 张图实际约只有 **8,140 个不同姿态 × 4 种外观**，姿态覆盖率只有完整训练集的四分之一。这很容易让模型记住有限姿态。
2. Dataset 没有随机几何增强或颜色增强，裁剪框也完全由 GT 关节投影确定且没有抖动。
3. 冻结的 DINOv2-Base 期望 ImageNet mean/std 标准化，而当前输入只做了 `/255`。这会让预训练特征处于错误的输入分布。
4. 模型总参数约 **133.71M**。虽然 86.58M 的 DINOv2-Base 已被冻结，但后端仍有 **47.13M 可训练参数**，对约 8,140 个不同训练姿态而言容量偏大。
5. validation 和 test 在代码中都读取同一个 `evaluation/rgb`（3,960 张），因此当前并没有独立测试集。反复依据该集合调参后，它就不能再作为无偏测试集。

建议先修复数据采样、输入标准化和验证协议，再做解码器轻量化。一个较稳妥的首版目标是：保留冻结骨干，将可训练后端从 47.13M 降到约 3–8M，同时把每个 epoch 看到的不同姿态数从约 8,140 提高到 32,560。

## 2. 当前实现的容量与训练行为

### 2.1 参数主要分布

| 模块 | 总参数 | 可训练参数 | 观察 |
|---|---:|---:|---|
| DINOv2-Base backbone | 86.58M | 0 | 已冻结，但仍主导总参数量和骨干计算量 |
| 3 个 `UpsampleHead4x` | 20.06M | 20.06M | 当前最大的可训练模块 |
| `ViTPoseFusionBlock` | 9.64M | 9.64M | FPN、PAN 和 768 通道拼接卷积较重 |
| 3 个 self/Graphormer 层 | 8.66M | 8.66M | `d_model=512`、FFN=1024 |
| 3 个 cross-attention 层 | 8.66M | 8.66M | 同样使用 512 维三阶段解码 |
| 3D regression head | 0.08M | 0.08M | 不是容量瓶颈 |
| **合计** | **133.71M** | **47.13M** | 冻结大骨干后，后端仍然很大 |

三个 16×16 ViT 特征都被上采样到 64×64、512 通道，再作为 cross-attention memory。对于只输出 21 个关节坐标的任务，这种高分辨率、高通道重建比较昂贵，而且比关节图建模更容易记住训练背景和纹理。

注意：把 attention head 从 8 改成 4，若 `d_model` 不变，几乎不会减少 Q/K/V 和 FFN 参数。因此“只减 head 数”不是有效的轻量化方案；应优先减通道宽度、FFN 宽度、层数和空间特征规模。

### 2.2 数据和评估侧发现

- 完整训练目录有 130,240 张图，3D 姿态每 32,560 张重复一次，共 32,560 个基础姿态和 4 种外观版本。
- quarter 数据包含编号 `0, 4, 8, ...`，所以四个外观版本中只保留了相同的四分之一基础姿态，即约 8,140 个不同姿态。
- train 没有 ColorJitter、模糊、噪声、遮挡、随机旋转、随机缩放或裁剪中心抖动。
- 当前图像是 `[0,1]`，本地 DINOv2 预处理配置要求 mean=`[0.485, 0.456, 0.406]`、std=`[0.229, 0.224, 0.225]`。
- `val_split: evaluation` 和 `test_split: test` 最终都会被 Dataset 映射到 `evaluation/rgb`；二者是同样的数据。
- 训练 loss 监督绝对相机坐标，而 FreiHAND wrapper 的 MPJPE 会先做 wrist-root relative。模型因此花费容量拟合全局平移/深度，但报告指标又忽略这部分，目标和评价并不完全一致。
- `_compute_gnll_loss` 的 `warmup_epochs=999`，而训练最多 120 epoch，所以 log-variance 分支永远不会参与训练。当前输出的额外 3 个 logvar 通道没有实际作用。
- 三个 refinement stage 的训练损失直接相加，所有中间阶段被同权监督；验证只看最终阶段。过强的中间监督可能限制后期修正，也使训练 loss 与验证 loss 的尺度不一致。

## 3. 模型轻量化方案

### 方案 A：直接在 ViT patch 上做小型关节解码（首选）

保留冻结的 DINOv2-Base，先只使用最后一层或“中层 + 最后一层”特征，不再把 16×16 特征上采样到 64×64。

建议结构：

- 通过 `Linear/1×1 Conv: 768 -> 256` 将 patch token 压缩到 256 维；若使用两层特征，先各自投影后用加权求和融合。
- cross-attention 直接关注 16×16=256 个 patch token，而不是 64×64=4,096 个 memory token。
- `d_model: 512 -> 256`，`n_head: 8 -> 4`，`FFN: 1024 -> 512`。
- refinement stage 从 3 层减为 2 层：每层为一次关节 Graphormer/self-attention 加一次 cross-attention。
- 可进一步让两个 stage 共享参数，以循环 refinement 两次。

预计可训练后端约 **1.8–3.5M**（取决于是否共享 stage、使用一层还是两层特征），相较当前 47.13M 减少约 **92%–96%**。它同时删除最重的上采样和 FPN/PAN，预计是参数、显存和速度收益最明显的方案。

风险是 16×16 特征对指尖定位可能偏粗。若精度下降，可只把 feature map 双线性插值到 32×32，或增加一个轻量 depthwise convolution，而不要恢复完整的 64×64、512 通道卷积解码器。

### 方案 B：对当前结构做保守瘦身（低改动）

若希望尽量保持现有数据流和 checkpoint 逻辑，可做以下组合：

- `upsample_dim: 512 -> 256`；上采样隐藏维从 256 降到 96 或 128。
- `ConvTranspose + ResBlock` 替换为 `bilinear upsample + depthwise 3×3 + pointwise 1×1`。
- 三路特征的 concat + 大卷积改成可学习加权求和，或 concat 后只用 1×1 bottleneck。
- refinement stage 从 3 减为 2，`FFN: 1024 -> 512`，attention head 改为 4 以匹配 256 维。
- 最终只保留一个共享 regression head；中间 stage 的辅助 loss 采用较小权重。

预计可训练参数可降到约 **5–10M**。该方案改动较温和，适合作为第一轮结构消融，但空间卷积仍可能比方案 A 更容易拟合训练纹理。

### 方案 C：更换轻量骨干，端到端降低部署成本

方案 A/B 只降低可训练后端，DINOv2-Base 的 86.58M 参数和前向计算仍然存在。如果目标包括部署速度和模型文件大小，应替换骨干：

- 使用 DINOv2-Small（384 维，约 22M）并接方案 A 的 192/256 维解码器。
- 或使用有良好预训练权重的 MobileNetV3、EfficientNet-B0、MobileViT、ConvNeXt-Tiny 等，输出一个或两个低分辨率特征层。
- CNN/mobile backbone 后接 21 个 joint token 的 1–2 层 Graphormer；图结构先验仍保留。

DINOv2-Small + 小解码器的总参数可控制在约 **25–30M**；移动 CNN + 小解码器可进一步控制在约 **5–15M**。更换骨干的分布变化较大，应使用知识蒸馏降低精度损失：以现有大模型的最终 3D 坐标、patch/global feature 或关节 token 为 teacher target。

### 方案 D：以 2D 定位和骨长/深度为主的轻量头

对于 21 个固定拓扑关节，可考虑不使用三层 cross-attention：

1. 轻量卷积头输出 21 个低分辨率 2D heatmap 或 soft-argmax 坐标；
2. 全局池化特征预测 root depth、相对深度或骨长；
3. 用固定手部拓扑进行 1–2 层小型图网络修正 3D 关节。

这种结构显式利用 2D 定位和手部运动学，参数可以很小，也不容易靠背景直接记忆 3D 坐标。不过它改变当前回归范式较多，建议在方案 A/B 后再尝试。

## 4. 非结构性的抗过拟合方案

### 4.1 首先修复 quarter 采样方式

这是当前最值得优先做的改动。

如果每个 epoch 预算仍为 32,560 张，不要固定使用 `0,4,8,...`。应把样本按基础姿态分组：同一姿态的四个编号为 `i`、`i+32560`、`i+65120`、`i+97680`。

- 每个 epoch 对每个基础姿态随机选择一种外观版本，可在同样 32,560 张预算下覆盖全部 32,560 个姿态。
- 或直接使用完整 130,240 张；四种外观可提升对光照、背景和合成方式的鲁棒性。
- 划分训练/验证时必须以基础姿态 ID 分组，不能让同一姿态的不同外观落入不同集合，否则会造成泄漏。

预期这一项可能比单纯减小模型更有效，因为它把不同姿态覆盖率直接扩大为当前的 4 倍。

### 4.2 修正 DINOv2 输入并加入增强

先按照本地 `preprocessor_config.json` 对 `[0,1]` RGB 做 mean/std 标准化。然后只在训练集加入：

- 光度增强：亮度、对比度、饱和度、色相、gamma、白平衡、轻微高斯噪声、模糊和 JPEG 压缩。
- 遮挡增强：小面积 Random Erasing、随机矩形或物体遮挡；避免一次遮掉整只手。
- 裁剪增强：bbox 中心平移约 ±5%–10%，尺度约 0.9–1.2，模拟检测框误差并减少对 GT oracle crop 的依赖。
- 小角度旋转：例如 ±20°–30°。必须对 2D 关节和投影矩阵使用同一仿射变换，保证 2D loss 一致。
- 背景/域随机化：若有手部 mask，可替换或扰动背景；这对 FreiHAND 合成/真实域差异尤其有帮助。

不要直接加入未处理标签的水平翻转。FreiHAND 的手性、关节语义、相机坐标和 3D x 坐标都需要同步处理，否则会制造错误监督。

### 4.3 让训练目标与评价目标一致

当前训练绝对 3D 坐标、评价 root-relative MPJPE。建议做对照实验：

- 主分支直接预测 wrist-relative 21×3 关节，主 loss 与 MPJPE 一致。
- 若确实需要相机空间绝对位置，另设一个小 head 预测 wrist/root translation 或 root depth，使用较低权重单独监督。
- 增加轻量运动学约束：bone-vector loss、bone-length loss、相邻骨骼方向 loss；这些先验通常比扩大 Transformer 更适合小数据手部姿态。
- 将三阶段同权 loss 改为最终 stage 权重 1.0、中间 stage 权重例如 0.2/0.1，或只监督最后阶段做消融。
- `warmup_epochs=999` 使不确定性分支永远不训练。若不需要不确定性，输出从 6 维改成 3 维；若需要，则设置实际可达到的 warmup（例如 5–10 epoch）并监控 logvar。
- 重新按 loss 数值和梯度量级选择 2D loss 权重，不要只沿用固定的 `0.002`。可先记录各项未加权 loss 和共享层梯度范数。

### 4.4 正则化与训练策略

- decoder dropout 从 0.1 对照尝试 0.2、0.3；可在 refinement residual 分支加入 0.05–0.15 DropPath。
- 对 patch memory 做 10%–20% token dropout，或对融合通道做 spatial/channel dropout，迫使模型不依赖局部纹理。
- 当前 AdamW `weight_decay=0.04` 已不低，可试 0.02、0.05、0.1 小网格，不建议无依据继续大幅增加。
- 保留当前基于 `val_mpjpe_3d` 的 early stopping，但记录最佳 epoch。若训练 MPJPE 持续下降而验证已恶化，应缩短 patience 或限制最大 epoch。
- 尝试 EMA 或在训练后期使用 SWA；它们通常比单个最终 checkpoint 更稳定，但不能替代正确的数据采样。
- 若需要适配骨干，先保持完全冻结作为基线；之后只解冻最后 1–2 个 block 的 LayerNorm/LoRA/adapter，并给它们使用 decoder 学习率的 0.05–0.1 倍。不要直接全量微调 DINOv2-Base。

### 4.5 数据扩充和蒸馏

- 优先使用完整 FreiHAND 训练数据和四种外观。
- 可混合 HO3D、DexYCB、InterHand、合成 MANO 数据，但需统一关节顺序、单位、手性和相机坐标。
- 将当前大模型作为 teacher，训练方案 A/C 的 student。蒸馏 target 可包含最终 3D pose、关节 token 和跨增强一致性输出。
- 对同一基础姿态的四个外观施加一致性约束：四张图的 root-relative 预测应接近相同 GT。这正好利用 FreiHAND 的数据组织方式。

## 5. 验证协议建议

当前 validation 和 test 完全相同，建议重新建立协议：

1. 从训练姿态中按基础姿态 ID 分组划出 10%–15% 作为开发验证集，四种外观必须随姿态一起划分。
2. `evaluation/rgb` 只用于最后少量次数的外域测试，或将其固定分成互斥 val/test；所有实验必须使用相同划分和 seed。
3. 同时报告 MPJPE、PA-MPJPE、bone-length error，并明确是否 root-relative、单位是否为 mm。
4. 每个关键实验至少运行 3 个 seed；25 mm 到 20 mm 的变化若只来自单次运行，结论可能不稳。
5. 除精度外报告总参数、可训练参数、FLOPs/延迟和峰值显存，避免“冻结参数少”被误认为“部署模型小”。

## 6. 推荐实验顺序

| 阶段 | 实验 | 目的 | 建议只改变的变量 |
|---|---|---|---|
| E0 | 复现当前结果 | 固定可信基线 | 记录最佳 epoch、3 个 seed |
| E1 | 修复 quarter 采样 + DINO 标准化 | 验证主要数据问题 | 暂不改模型 |
| E2 | E1 + 光度、crop jitter、遮挡增强 | 缩小域差距 | 建立轻/中两档增强 |
| E3 | 方案 B：256 维、2 stage、轻量上采样融合 | 低风险减参 | 目标后端 5–10M |
| E4 | 方案 A：直接 patch cross-attention | 最大幅度减参 | 目标后端 1.8–3.5M |
| E5 | root-relative 主任务 + bone loss | 对齐训练和指标 | 保持 E3/E4 最优结构 |
| E6 | DINOv2-Small + 蒸馏 | 降低总部署成本 | 与 Base 同输入、同解码器比较 |

首个推荐组合是：**正确覆盖 32,560 个基础姿态 + DINO 标准化 + crop/颜色/遮挡增强 + 256 维两阶段直接 patch 解码器 + root-relative 主 loss**。如果该组合的验证精度仍明显差于当前大模型，再逐项恢复第二层 ViT 特征、32×32 memory 或第三个 refinement stage，而不是一次性恢复整个重型后端。

## 7. 判断方案是否有效

轻量模型的训练 MPJPE 从 6 mm 上升到例如 8–10 mm 并不一定是退步；如果 evaluation MPJPE 从 25 mm 明显下降，train/evaluation gap 缩小，说明降低容量和增强起到了预期作用。选择模型时应以独立验证集 MPJPE 为主，而不是追求最低训练误差。

建议为每轮实验保存以下曲线：train/val MPJPE、PA-MPJPE、各 loss 分量、学习率、预测骨长误差，以及不同背景/遮挡/手大小区间的 MPJPE。这样可以区分姿态覆盖不足、背景域偏移、尺度误差和结构容量问题。
