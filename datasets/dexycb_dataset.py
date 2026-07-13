import os
import random
import shutil

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset


class DexYCBDataset(Dataset):
    # Assumptions:
    # 1. DexYCB intrinsics files use the original 640x480 image size.
    # 2. If the requested total sample count exceeds valid samples, all valid
    #    samples are distributed across train/val/test using target ratios.
    DEFAULT_TARGET_SIZES = {
        "train": 30000,
        "val": 3800,
        "test": 3800,
    }

    def __init__(
        self,
        data_root="dexycb",
        split="train",
        img_size=518,
        target_size=None,
        random_seed=42,
        split_dir_name="splits_30k_3p8k_seed42",
    ):
        super().__init__()

        if split not in ("train", "val", "test"):
            raise ValueError(f"Unsupported split: {split}")

        self.data_root = data_root
        self.split = split
        self.img_size = img_size
        self.random_seed = random_seed
        self.split_dir = os.path.join(self.data_root, split_dir_name)
        self.target_sizes = self.DEFAULT_TARGET_SIZES.copy()
        if target_size is not None:
            self.target_sizes[split] = int(target_size)

        self.split_files = {
            "train": os.path.join(self.split_dir, "train.txt"),
            "val": os.path.join(self.split_dir, "val.txt"),
            "test": os.path.join(self.split_dir, "test.txt"),
        }
        self.intrinsics_map = self._load_intrinsics()
        self.samples = self._build_or_load_split()

    def _load_intrinsics(self):
        intrinsics_dir = os.path.join(self.data_root, "calibration", "intrinsics")
        if not os.path.isdir(intrinsics_dir):
            raise FileNotFoundError(f"Intrinsics directory not found: {intrinsics_dir}")

        intrinsics_map = {}
        for file_name in os.listdir(intrinsics_dir):
            if not file_name.endswith(".yml"):
                continue

            serial = file_name.split("_")[0]
            intr_path = os.path.join(intrinsics_dir, file_name)
            with open(intr_path, "r") as f:
                intr_data = yaml.load(f, Loader=yaml.FullLoader)

            color_intr = intr_data["color"]
            intrinsics_map[serial] = np.array(
                [
                    [color_intr["fx"], 0.0, color_intr["ppx"]],
                    [0.0, color_intr["fy"], color_intr["ppy"]],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )

        if not intrinsics_map:
            raise RuntimeError(f"No intrinsics files found under: {intrinsics_dir}")

        return intrinsics_map

    def _scan_valid_samples(self):
        valid_samples = []
        reserved_dirs = {"calibration", "models", "bop", os.path.basename(self.split_dir)}

        for subject_name in sorted(os.listdir(self.data_root)):
            if subject_name in reserved_dirs:
                continue

            subject_dir = os.path.join(self.data_root, subject_name)
            if not os.path.isdir(subject_dir):
                continue

            for sequence_name in sorted(os.listdir(subject_dir)):
                sequence_dir = os.path.join(subject_dir, sequence_name)
                if not os.path.isdir(sequence_dir):
                    continue

                for camera_serial in sorted(os.listdir(sequence_dir)):
                    camera_dir = os.path.join(sequence_dir, camera_serial)
                    if not os.path.isdir(camera_dir):
                        continue
                    if camera_serial not in self.intrinsics_map:
                        continue

                    for file_name in sorted(os.listdir(camera_dir)):
                        if not (file_name.startswith("labels_") and file_name.endswith(".npz")):
                            continue

                        label_path = os.path.join(camera_dir, file_name)
                        frame_id = file_name[len("labels_"):-len(".npz")]
                        color_name = f"color_{frame_id}.jpg"
                        color_path = os.path.join(camera_dir, color_name)

                        if not os.path.isfile(color_path) or not os.path.isfile(label_path):
                            continue

                        try:
                            with np.load(label_path) as label_data:
                                joint_3d = np.asarray(label_data["joint_3d"], dtype=np.float32).reshape(-1, 3)
                                joint_2d = np.asarray(label_data["joint_2d"], dtype=np.float32).reshape(-1, 2)
                        except Exception:
                            continue

                        if joint_3d.shape != (21, 3) or joint_2d.shape != (21, 2):
                            continue
                        if np.all(joint_3d == -1) or np.all(joint_2d == -1):
                            continue

                        rel_color_path = os.path.relpath(color_path, self.data_root)
                        valid_samples.append(rel_color_path)

        if not valid_samples:
            raise RuntimeError("No valid DexYCB samples found after filtering.")

        return valid_samples

    def _compute_split_counts(self, total_valid):
        train_target = self.target_sizes["train"]
        val_target = self.target_sizes["val"]
        test_target = self.target_sizes["test"]
        total_target = train_target + val_target + test_target

        if total_valid >= total_target:
            return {
                "train": train_target,
                "val": val_target,
                "test": test_target,
            }

        ratios = {
            "train": train_target / total_target,
            "val": val_target / total_target,
            "test": test_target / total_target,
        }
        raw_counts = {k: total_valid * v for k, v in ratios.items()}
        counts = {k: int(np.floor(v)) for k, v in raw_counts.items()}

        assigned = sum(counts.values())
        remainders = sorted(
            ((raw_counts[k] - counts[k], k) for k in counts),
            reverse=True,
        )
        for _, split_name in remainders[: total_valid - assigned]:
            counts[split_name] += 1

        return counts

    def _build_or_load_split(self):
        if all(os.path.isfile(path) for path in self.split_files.values()):
            return self._read_split_file(self.split_files[self.split])

        os.makedirs(self.split_dir, exist_ok=True)

        valid_samples = self._scan_valid_samples()
        rng = random.Random(self.random_seed)
        rng.shuffle(valid_samples)

        split_counts = self._compute_split_counts(len(valid_samples))

        start = 0
        split_samples = {}
        for split_name in ("train", "val", "test"):
            count = split_counts[split_name]
            end = start + count
            split_samples[split_name] = valid_samples[start:end]
            start = end

        for split_name, file_path in self.split_files.items():
            with open(file_path, "w") as f:
                for rel_path in split_samples[split_name]:
                    f.write(rel_path + "\n")

        return split_samples[self.split]

    def _read_split_file(self, file_path):
        samples = []
        with open(file_path, "r") as f:
            for line in f:
                rel_path = line.strip()
                if rel_path:
                    samples.append(rel_path)
        return samples

    def _resolve_label_relative_path(self, img_relative_path):
        label_relative_path = img_relative_path.replace(os.sep + "color_", os.sep + "labels_")
        return os.path.splitext(label_relative_path)[0] + ".npz"

    def _link_or_copy_file(self, src_path, dst_path):
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        if os.path.exists(dst_path):
            return
        try:
            os.link(src_path, dst_path)
        except OSError:
            shutil.copy2(src_path, dst_path)

    def materialize_subset(self, output_dir_name="sampled_30k_3p8k_seed42"):
        output_root = os.path.join(self.data_root, output_dir_name)
        os.makedirs(output_root, exist_ok=True)

        split_samples = {
            split_name: self._read_split_file(split_file)
            for split_name, split_file in self.split_files.items()
        }

        used_serials = set()
        for split_name, rel_paths in split_samples.items():
            split_root = os.path.join(output_root, split_name)
            os.makedirs(split_root, exist_ok=True)

            split_list_path = os.path.join(output_root, f"{split_name}.txt")
            with open(split_list_path, "w") as split_f:
                for img_relative_path in rel_paths:
                    label_relative_path = self._resolve_label_relative_path(img_relative_path)
                    img_src = os.path.join(self.data_root, img_relative_path)
                    label_src = os.path.join(self.data_root, label_relative_path)

                    img_dst = os.path.join(split_root, img_relative_path)
                    label_dst = os.path.join(split_root, label_relative_path)

                    self._link_or_copy_file(img_src, img_dst)
                    self._link_or_copy_file(label_src, label_dst)

                    split_f.write(img_relative_path + "\n")
                    used_serials.add(img_relative_path.split(os.sep)[2])

        intr_out_dir = os.path.join(output_root, "calibration", "intrinsics")
        os.makedirs(intr_out_dir, exist_ok=True)
        intr_in_dir = os.path.join(self.data_root, "calibration", "intrinsics")
        for serial in sorted(used_serials):
            src_name = None
            for file_name in os.listdir(intr_in_dir):
                if file_name.startswith(serial + "_") and file_name.endswith(".yml"):
                    src_name = file_name
                    break
            if src_name is None:
                continue
            src_path = os.path.join(intr_in_dir, src_name)
            dst_path = os.path.join(intr_out_dir, src_name)
            self._link_or_copy_file(src_path, dst_path)

        for split_name, split_file in self.split_files.items():
            dst_split_file = os.path.join(output_root, "splits", os.path.basename(split_file))
            self._link_or_copy_file(split_file, dst_split_file)

        return output_root

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_relative_path = self.samples[idx]
        img_path = os.path.join(self.data_root, img_relative_path)

        label_relative_path = self._resolve_label_relative_path(img_relative_path)
        label_path = os.path.join(self.data_root, label_relative_path)

        camera_serial = img_relative_path.split(os.sep)[2]
        cam_k_original = self.intrinsics_map[camera_serial].copy()

        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        old_h, old_w = img.shape[:2]
        img = cv2.resize(img, (self.img_size, self.img_size))

        with np.load(label_path) as label_data:
            pose_gt_3d = np.asarray(label_data["joint_3d"], dtype=np.float32).reshape(21, 3)
            gt_pose_2d = np.asarray(label_data["joint_2d"], dtype=np.float32).reshape(21, 2)

        hand_central_3d = pose_gt_3d[0].copy()

        scale_x = self.img_size / old_w
        scale_y = self.img_size / old_h

        cam_k_new = cam_k_original.copy()
        cam_k_new[0, 0] *= scale_x
        cam_k_new[0, 2] *= scale_x
        cam_k_new[1, 1] *= scale_y
        cam_k_new[1, 2] *= scale_y

        gt_pose_2d = gt_pose_2d.copy()
        gt_pose_2d[:, 0] *= scale_x
        gt_pose_2d[:, 1] *= scale_y

        img = img.transpose((2, 0, 1))
        img_tensor = torch.from_numpy(img.astype(np.float32) / 255.0)

        return {
            "img": img_tensor,
            "gt_pose": torch.from_numpy(pose_gt_3d).float(),
            "origin_3d": torch.from_numpy(hand_central_3d).float(),
            "cam_k": torch.from_numpy(cam_k_new).float(),
            "dataset_idx": img_relative_path,
            "gt_pose_2d": torch.from_numpy(gt_pose_2d).float(),
        }
