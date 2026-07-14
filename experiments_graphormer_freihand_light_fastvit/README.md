# FreiHAND Graphormer with trainable ViTPose++-B

This directory provides a standalone training/testing entry for FreiHAND while
using the backbone-only ViTPose++-B implementation from
`pretrain_vitpose_pkl_and_call`. The local multi-task checkpoint is loaded
without constructing a neck, heatmap head or 2D keypoint estimator; training
does not download model weights.

The existing FreiHAND dataset still supplies square `[0, 1]` RGB crops. The
backbone adapter resizes them to the checkpoint's canonical `256x192` input,
applies its configured ImageNet normalization, and routes every sample to the
WholeBody expert (`dataset_source=5`). The resulting `[B, 768, 16, 12]` map is
projected to the unchanged Graphormer memory dimension.

## Training regularization

The default FreiHAND config enables train-only augmentation:

- center/scale crop jitter and camera-Z rotation with synchronized 2D, 3D and
  camera-intrinsic updates;
- moderate color jitter and one randomly selected blur/noise/JPEG degradation;
- one light, hand-centered occlusion rectangle;
- grouped background sampling: one of FreiHAND's four image variants is drawn
  for each of the 32,560 distinct poses on every epoch.

Validation and test images keep the original deterministic preprocessing. The
The ViTPose backbone is frozen for the configured warm-up epochs and then
fine-tuned with a lower learning rate than the pose decoder. Validation/test
logs also include scale-aligned MPJPE, axis MAE, bone length error and
predicted/ground-truth scale ratio for diagnosing metric-scale errors.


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
conda run -n vit python -m experiments_graphormer_freihand_light_fastvit.verify_vitpose_integration
```

Checkpoints produced by the former FastViT version are not architecture
compatible with this ViTPose++-B version; start a new run or resume only from a
checkpoint produced by this code.
