"""Load the locally saved timm FastViT-MA36 pretrained checkpoint.

Run from this directory:
    conda run -n vit python load_fastvit_ma36.py
"""

from pathlib import Path

import timm
import torch


MODEL_NAME = "fastvit_ma36"
WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "fastvit_ma36.apple_in1k.pth"


def main() -> None:
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(
            f"Local checkpoint not found: {WEIGHTS_PATH}\n"
            "Run download_fastvit_ma36.py first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create the model architecture without downloading anything.
    model = timm.create_model(MODEL_NAME, pretrained=False)

    # Restore the state dictionary saved by download_fastvit_ma36.py.
    checkpoint = torch.load(WEIGHTS_PATH, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model = model.to(device).eval()

    # FastViT-MA36's timm pretrained configuration uses 256 x 256 inputs.
    image = torch.randn(1, 3, 256, 256, device=device)
    with torch.inference_mode():
        logits = model(image)

    print(f"Model: {MODEL_NAME}")
    print(f"Weights: {WEIGHTS_PATH}")
    print(f"Device: {device}")
    print(f"Logits shape: {tuple(logits.shape)}")
    print(f"Predicted ImageNet class index: {logits.argmax(dim=1).item()}")


if __name__ == "__main__":
    main()
