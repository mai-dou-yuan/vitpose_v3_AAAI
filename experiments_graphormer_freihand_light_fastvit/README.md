# FreiHAND Graphormer with trainable FastViT-MA36

This directory provides a standalone training/testing entry for FreiHAND while
using a trainable timm FastViT-MA36 backbone. The official ImageNet-1K weights
are loaded locally from `fastvit_ma36_timm/weights/fastvit_ma36.apple_in1k.pth`;
training does not download model weights.

FastViT's ImageNet classifier is removed after strict checkpoint loading. Its
final `forward_features` map is projected to the Graphormer memory dimension,
and all backbone parameters remain trainable.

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
