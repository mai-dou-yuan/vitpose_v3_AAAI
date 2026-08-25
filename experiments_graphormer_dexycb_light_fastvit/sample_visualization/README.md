# DexYCB random input visualization

`visualize_random_samples.py` 从训练 split 无放回随机抽样，并对每个样例输出四张图：

1. `01_original.jpg`：DexYCB 原始 RGB 图像；
2. `02_model_input_augmented.jpg`：完成 crop 和随机数据增强后，实际送入模型的图像；
3. `03_joints_3d_projection.jpg`：将增强后的 camera-space 3D joints 用同步更新后的
   `cam_k` 投影到同一模型输入图像；
4. `04_hand_mesh_projection.jpg`：将同一增强后的 778 个 MANO 顶点及 1538 个面投影
   到模型输入图像。

每次未指定 `--seed` 时会从系统随机源生成新 seed。输出目录中的 `manifest.json` 和
`manifest.csv` 保存 seed、dataset index、源路径、crop 参数和投影有效数量，便于复现。
抽样总体会先应用训练配置的数据质量过滤：原图内至少有 12/21 个 joints、hand
segmentation 非空，并且未裁剪的 hand bbox 与原图相交。几何增强先旋转图像和
camera-space 3D 标注，再根据旋转后的 joints 重新计算 crop。

```bash
conda run -n vit python \
  experiments_graphormer_dexycb_light_fastvit/sample_visualization/visualize_random_samples.py \
  --count 50
```
