# FreiHAND Graphormer with trainable FastViT-MA36

This directory provides a standalone training/testing entry for FreiHAND while
using a trainable timm FastViT-MA36 backbone. The official ImageNet-1K weights
are loaded locally from `fastvit_ma36_timm/weights/fastvit_ma36.apple_in1k.pth`;
training does not download model weights.

FastViT's ImageNet classifier is removed after strict checkpoint loading. Its
final `forward_features` map is projected to the Graphormer memory dimension,
and all backbone parameters remain trainable.

## Training regularization

The default FreiHAND config enables train-only augmentation:

- center/scale crop jitter and camera-Z rotation with synchronized 2D, 3D and
  camera-intrinsic updates;
- moderate color jitter and one randomly selected blur/noise/JPEG degradation;
- one light, hand-centered occlusion rectangle;
- grouped background sampling: one of FreiHAND's four image variants is drawn
  for each of the 32,560 distinct poses on every epoch.

Validation and test images keep the original deterministic preprocessing. The
FastViT backbone is frozen (including BatchNorm statistics) for the configured
warm-up epochs and then fine-tuned with a lower learning rate than the pose
decoder. Validation/test logs also include scale-aligned MPJPE, axis MAE, bone
length error and predicted/ground-truth scale ratio for diagnosing metric-scale
errors.


## Commands

Train:

```bash
conda run -n vit python -m experiments_graphormer_freihand_light_fastvit.train --config experiments_graphormer_freihand_light_fastvit/configs/freihand_graphormer.yaml
```

Test:

```bash
conda run -n vit python -m experiments_graphormer_freihand_light_fastvit.test --config experiments_graphormer_freihand_light_fastvit/configs/freihand_graphormer.yaml --checkpoint /path/to/model.ckpt
```

Offline integration check (strict weight loading, forward, backward and
optimizer membership):

```bash
conda run -n vit python -m experiments_graphormer_freihand_light_fastvit.verify_fastvit_integration
```
