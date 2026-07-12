#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def collect_stems(split_dir: Path) -> list[str]:
    stems = []
    for json_path in sorted(split_dir.glob("*.json")):
        stem = json_path.stem
        jpg_path = split_dir / f"{stem}.jpg"
        if jpg_path.is_file():
            stems.append(stem)
    if not stems:
        raise RuntimeError(f"No valid samples found in {split_dir}")
    return stems


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def link_split(src_dir: Path, dst_dir: Path, stems: list[str]) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        for suffix in (".json", ".jpg"):
            src_path = src_dir / f"{stem}{suffix}"
            dst_path = dst_dir / f"{stem}{suffix}"
            dst_path.symlink_to(src_path.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample FreiHAND dataset with symlinks.")
    parser.add_argument("--src", default="FreiHAND", help="Source FreiHAND root directory.")
    parser.add_argument(
        "--dst",
        default="FreiHAND_sampled_train_quarter",
        help="Destination sampled dataset root directory.",
    )
    parser.add_argument(
        "--train-stride",
        type=int,
        default=4,
        help="Keep one training sample every N sorted samples.",
    )
    args = parser.parse_args()

    src_root = Path(args.src).resolve()
    dst_root = Path(args.dst).resolve()
    train_src = src_root / "training" / "rgb"
    eval_src = src_root / "evaluation" / "rgb"

    train_stems = collect_stems(train_src)
    eval_stems = collect_stems(eval_src)
    sampled_train_stems = train_stems[:: args.train_stride]

    ensure_clean_dir(dst_root)
    link_split(train_src, dst_root / "training" / "rgb", sampled_train_stems)
    link_split(eval_src, dst_root / "evaluation" / "rgb", eval_stems)

    summary = dst_root / "sampling_summary.txt"
    summary.write_text(
        "\n".join(
            [
                f"source={src_root}",
                f"destination={dst_root}",
                f"train_total={len(train_stems)}",
                f"train_sampled={len(sampled_train_stems)}",
                f"train_stride={args.train_stride}",
                f"evaluation_total={len(eval_stems)}",
                f"evaluation_sampled={len(eval_stems)}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Created sampled dataset at: {dst_root}")
    print(f"Training samples: {len(sampled_train_stems)} / {len(train_stems)}")
    print(f"Evaluation samples: {len(eval_stems)} / {len(eval_stems)}")


if __name__ == "__main__":
    main()
