import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.dataset import Unrealego3DPoseDataset


class FreiHANDDataset(Dataset):
    """
    FreiHAND 单目手部姿态数据集加载器。

    当前本地 FreiHAND 数据采用每张图对应一个同名 json 的形式，json 中直接提供:
    - uv: 21 个 2D 关键点
    - xyz: 21 个 3D 关键点
    - K: 3x3 相机内参
    - image_path: 原始图像路径描述
    """

    SPLIT_ALIASES = {
        "train": "train",
        "training": "train",
        "val": "val",
        "valid": "val",
        "validation": "val",
        "test": "test",
        "eval": "evaluation",
        "evaluation": "evaluation",
    }

    def __init__(
        self,
        data_root="FreiHAND",
        split="train",
        img_size=518,
        val_ratio=0.1,
        random_seed=42,
        use_annotation_uv=True,
    ):
        super().__init__()

        split_key = self.SPLIT_ALIASES.get(split)
        if split_key is None:
            raise ValueError(f"Unsupported split: {split}")
        if not 0.0 < float(val_ratio) < 1.0:
            raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

        self.data_root = data_root
        self.split = split_key
        self.img_size = img_size
        self.val_ratio = float(val_ratio)
        self.random_seed = int(random_seed)
        self.use_annotation_uv = use_annotation_uv
        self.samples = self._build_samples()

    def _list_sample_stems(self, split_dir):
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"FreiHAND split directory not found: {split_dir}")

        stems = []
        for file_name in sorted(os.listdir(split_dir)):
            if not file_name.endswith(".json"):
                continue

            stem = os.path.splitext(file_name)[0]
            img_path = os.path.join(split_dir, stem + ".jpg")
            json_path = os.path.join(split_dir, file_name)
            if not os.path.isfile(img_path) or not os.path.isfile(json_path):
                continue
            stems.append(stem)

        if not stems:
            raise RuntimeError(f"No FreiHAND samples found under: {split_dir}")
        return stems

    def _build_train_val_samples(self):
        train_rgb_dir = os.path.join(self.data_root, "training", "rgb")
        stems = self._list_sample_stems(train_rgb_dir)

        rng = np.random.default_rng(self.random_seed)
        indices = np.arange(len(stems))
        rng.shuffle(indices)

        val_count = max(1, int(round(len(stems) * self.val_ratio)))
        val_indices = set(indices[:val_count].tolist())

        train_samples = []
        val_samples = []
        for idx, stem in enumerate(stems):
            rel_img_path = os.path.join("training", "rgb", stem + ".jpg")
            rel_json_path = os.path.join("training", "rgb", stem + ".json")
            sample = {
                "img_relative_path": rel_img_path,
                "ann_relative_path": rel_json_path,
            }
            if idx in val_indices:
                val_samples.append(sample)
            else:
                train_samples.append(sample)

        return train_samples, val_samples

    def _build_samples(self):
        train_samples, val_samples = self._build_train_val_samples()

        if self.split == "train":
            return train_samples
        if self.split == "val":
            return val_samples

        eval_rgb_dir = os.path.join(self.data_root, "evaluation", "rgb")
        eval_stems = self._list_sample_stems(eval_rgb_dir)
        eval_samples = [
            {
                "img_relative_path": os.path.join("evaluation", "rgb", stem + ".jpg"),
                "ann_relative_path": os.path.join("evaluation", "rgb", stem + ".json"),
            }
            for stem in eval_stems
        ]

        if self.split in ("test", "evaluation"):
            return eval_samples
        raise ValueError(f"Unhandled split: {self.split}")

    def _load_annotation(self, ann_path):
        with open(ann_path, "r", encoding="utf-8") as f:
            ann = json.load(f)

        # FreiHAND 标注已按单样本拆开，直接从 json 映射到项目字段语义。
        pose_gt_3d = np.asarray(ann["xyz"], dtype=np.float32).reshape(21, 3)
        cam_k = np.asarray(ann["K"], dtype=np.float32).reshape(3, 3)

        gt_pose_2d = None
        if "uv" in ann and ann["uv"] is not None:
            gt_pose_2d = np.asarray(ann["uv"], dtype=np.float32).reshape(21, 2)

        return ann, pose_gt_3d, cam_k, gt_pose_2d

    def _project_3d_to_pixel(self, joints_3d, cam_k):
        # FreiHAND 标注中未提供畸变参数，因此按无畸变针孔模型投影。
        return Unrealego3DPoseDataset._project_3d_to_pixel(self, joints_3d, cam_k, dist_coeffs=None)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_relative_path = sample["img_relative_path"]
        ann_relative_path = sample["ann_relative_path"]

        img_path = os.path.join(self.data_root, img_relative_path)
        ann_path = os.path.join(self.data_root, ann_relative_path)

        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        old_h, old_w = img.shape[:2]

        ann, pose_gt_3d, cam_k_original, gt_pose_2d = self._load_annotation(ann_path)

        # FreiHAND 的 3D 根节点使用第 0 个关节，与项目中 origin_3d 语义对齐。
        hand_central_3d = pose_gt_3d[0].copy()

        img = cv2.resize(img, (self.img_size, self.img_size))

        # 与现有 dataset.py 一致，仅做 resize 时同步缩放相机内参。
        scale_x = self.img_size / old_w
        scale_y = self.img_size / old_h

        cam_k_new = cam_k_original.copy()
        cam_k_new[0, 0] *= scale_x
        cam_k_new[0, 2] *= scale_x
        cam_k_new[1, 1] *= scale_y
        cam_k_new[1, 2] *= scale_y

        # FreiHAND json 通常直接给 uv；若缺失或禁用，则由 3D + K 投影生成 2D。
        if self.use_annotation_uv and gt_pose_2d is not None:
            gt_pose_2d = gt_pose_2d.copy()
            gt_pose_2d[:, 0] *= scale_x
            gt_pose_2d[:, 1] *= scale_y
        else:
            gt_pose_2d = self._project_3d_to_pixel(pose_gt_3d, cam_k_new)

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
