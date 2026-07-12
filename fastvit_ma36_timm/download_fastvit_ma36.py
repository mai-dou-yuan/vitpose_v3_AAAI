"""Download Apple FastViT-MA36 through timm and save its weights locally.

Run with:
    conda run -n vit python download_fastvit_ma36.py
"""

from pathlib import Path

import torch
import timm


MODEL_NAME = "fastvit_ma36"
WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "fastvit_ma36.apple_in1k.pth"


def main() -> None:
    # `pretrained=True` makes timm retrieve the official Apple ImageNet-1K
    # checkpoint (timm/fastvit_ma36.apple_in1k) when it is not cached yet.
    model = timm.create_model(MODEL_NAME, pretrained=True)
    model.eval()

    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": MODEL_NAME,
            "pretrained_cfg": model.pretrained_cfg,
            "state_dict": model.state_dict(),
        },
        WEIGHTS_PATH,
    )

    # Verify that the saved local checkpoint can be loaded into a fresh model.
    checkpoint = torch.load(WEIGHTS_PATH, map_location="cpu")
    local_model = timm.create_model(MODEL_NAME, pretrained=False)
    local_model.load_state_dict(checkpoint["state_dict"], strict=True)
    local_model.eval()

    print(f"Loaded pretrained {MODEL_NAME} with timm.")
    print(f"Saved local checkpoint: {WEIGHTS_PATH}")
    print(f"Checkpoint size: {WEIGHTS_PATH.stat().st_size / 1024 / 1024:.1f} MiB")


if __name__ == "__main__":
    main()
