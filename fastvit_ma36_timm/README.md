# FastViT-MA36 with timm

This example downloads the ImageNet-1K pretrained Apple FastViT-MA36 checkpoint
through `timm`, loads it, and saves a reusable local checkpoint.

From this directory, run:

```bash
export http_proxy=http://127.0.0.1:10808
export https_proxy=http://127.0.0.1:10808
export HTTP_PROXY=http://127.0.0.1:10808
export HTTPS_PROXY=http://127.0.0.1:10808
conda run -n vit python download_fastvit_ma36.py
```

The resulting file is saved at `weights/fastvit_ma36.apple_in1k.pth`. It contains
the model state dictionary and the `timm` pretrained configuration; the script
also reloads it into a new `fastvit_ma36` instance to verify it.
