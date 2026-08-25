# DexYCB Light FastViT Graphormer

独立的 DexYCB 训练、验证和测试实验。模型、stage supervision、loss、指标、
optimizer/scheduler、checkpoint 和双 CSV 日志沿用
`experiments_graphormer_freihand_light_fastvit/`；数据路径、DexYCB 标注和相机内参
读取方式沿用 `experiments_graphormer_dexycb/`。

> 目录名称为兼容现有实验命名。当前主模板实际使用可训练的 ViTPose++-B backbone，
> 因此本目录也保持该实现，没有擅自换回旧 FastViT backbone。

## 数据与坐标

- 默认图像/label subset：`dexycb/sampled_30k_3p8k_seed42`。
- MANO metadata/calibration：`dexycb`。
- `joint_3d`、`pose_m` 和 MANO 顶点都保持相机坐标系中的米单位。
- DexYCB `pose_m` 的 45 个手部参数按完整 MANO PCA basis 和 non-flat hand mean
  解码，再结合每个 subject 的 10 个 betas 重建 `[778,3]` 顶点。
- 当前 DexYCB 数据只含右手；loader 会检查 `mano_sides == ["right"]`，遇到左手
  明确报错，而不是静默镜像。
- 构建 split 时仅保留原图内至少 `12/21` 个 joints、hand segmentation 非空，且
  未裁剪 bbox 与原图相交的样例；过滤结果写入可复用缓存。
- 验证/测试直接根据投影关节构造方形 crop。训练增强先同步 camera-Z 旋转原图、
  3D joints 和 mesh，再按旋转后的 joints 重算 bbox，最后执行 center/scale jitter、
  crop 和 resize；2D joints 与相机内参始终同步更新。

每个 batch 的核心字段为：

- `img [B,3,H,W]`
- `gt_pose [B,21,3]`、`gt_pose_2d [B,21,2]`
- `gt_vertices [B,778,3]`
- `origin_3d [B,3]`、`cam_k [B,3,3]`
- `joint_valid [B,21]`、`vertex_valid [B,778]`、`is_right [B]`

## Loss 与指标

三个 Transformer refinement stages 的 token joint predictions 分别计算 joint 2D/3D
loss，stage 原始权重为 `[0.1, 0.3, 1.0]`，计算时归一化为
`[1/14, 3/14, 10/14]`。总 loss 为：

```text
1.0 * stage-weighted joint 3D
+ 0.02 * stage-weighted projected joint 2D
+ 0.1 * initial 2D coordinate-head loss
+ 10.0 * final-stage mesh vertex L1 loss
```

mesh loss 只作用于 `mesh_token_projection(curr_tokens)` 后、最终 stage 的 778 顶点。
mesh 回归得到的 joints 只用于 MPJPE/PA-MPJPE 指标，不再计算 joint loss，避免重复监督。

MPJPE、PA-MPJPE、MPVPE、PA-MPVPE 与 FreiHAND 模板完全同名并保持米单位；训练日志
同时记录 step/epoch 指标，验证和测试记录 epoch 聚合值。详细 CSV 保存全部 loss 和诊断，
summary CSV 只保留最终四项指标及各 stage 3D loss。

## 命令

```bash
conda run -n vit python -m experiments_graphormer_dexycb_light_fastvit.train \
  --config experiments_graphormer_dexycb_light_fastvit/configs/dexycb_graphormer.yaml

conda run -n vit python -m experiments_graphormer_dexycb_light_fastvit.test \
  --config experiments_graphormer_dexycb_light_fastvit/configs/dexycb_graphormer.yaml \
  --checkpoint /path/to/model.ckpt
```

也可在已激活的 `vit` 环境中使用 `scripts/run_train.sh` 和 `scripts/run_test.sh`。
