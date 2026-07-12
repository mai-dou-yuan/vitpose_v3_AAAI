"""Minimal offline verification for the trainable FastViT integration."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch


THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Import the Lightning module before config_utils loads the repository's local
# `datasets` package; transformers probes that package name during import.
from experiments_graphormer_freihand_light_fastvit.lightning_module import (
    FreiHANDPoseLightningModule,
)
from experiments_graphormer_freihand_light_fastvit.config_utils import (
    load_config,
    normalize_config_paths,
)


def main():
    config_path = THIS_DIR / "configs" / "freihand_graphormer.yaml"
    config = normalize_config_paths(load_config(config_path))
    weights_path = config["model"]["fastvit_weights_path"]

    model = FreiHANDPoseLightningModule(
        lr=config["training"]["learning_rate"],
        fastvit_weights_path=weights_path,
        num_joints=21,
        use_gradient_checkpointing=False,
    )
    model.train()

    backbone_params = list(model.vitmodel.backbone.parameters())
    assert backbone_params, "FastViT has no parameters"
    assert all(param.requires_grad for param in backbone_params), "FastViT is frozen"

    # configure_optimizers reads max_epochs from the attached Trainer. A small
    # stand-in is sufficient here because no Lightning training loop is started.
    model._trainer = SimpleNamespace(max_epochs=10)
    optimizer = model.configure_optimizers()["optimizer"]
    optimizer_param_ids = {
        id(param) for group in optimizer.param_groups for param in group["params"]
    }
    missing_from_optimizer = [
        name
        for name, param in model.vitmodel.backbone.named_parameters()
        if id(param) not in optimizer_param_ids
    ]
    assert not missing_from_optimizer, (
        f"FastViT parameters missing from optimizer: {missing_from_optimizer[:5]}"
    )

    captured = {}

    def capture_feature_shape(_module, _inputs, output):
        captured["feature_shape"] = tuple(output.shape)

    hook = model.vitmodel.register_forward_hook(capture_feature_shape)
    images = torch.rand(1, 3, config["data"]["image_size"], config["data"]["image_size"])
    results = model(images, images)
    hook.remove()

    assert results["pose3d"].shape == (1, 21, 3)
    loss = results["pose3d"].square().mean()
    loss.backward()

    params_with_grad = sum(param.grad is not None for param in backbone_params)
    assert params_with_grad > 0, "No FastViT parameter received a gradient"

    print(f"checkpoint={weights_path}")
    print(f"feature_map_shape={captured['feature_shape']}")
    print(f"graphormer_output_shape={tuple(results['pose3d'].shape)}")
    print(f"fastvit_trainable_params={sum(p.numel() for p in backbone_params):,}")
    print(f"fastvit_tensors_with_grad={params_with_grad}/{len(backbone_params)}")
    print("fastvit_in_optimizer=True")
    print("verification=PASSED")


if __name__ == "__main__":
    main()
