"""Randomly sample DexYCB model inputs and export four aligned visualizations."""

import argparse
import csv
import json
from pathlib import Path
import random
import secrets
import sys

import cv2
import numpy as np
import torch


THIS_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = THIS_DIR.parent
ROOT_DIR = EXPERIMENT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments_graphormer_dexycb_light_fastvit.config_utils import (
    build_dataset,
    load_config,
    normalize_config_paths,
)
from experiments_graphormer_dexycb_light_fastvit.dataset import HAND_EDGES


FINGER_COLORS_RGB = (
    (255, 96, 96),
    (255, 184, 72),
    (80, 220, 130),
    (64, 180, 255),
    (190, 120, 255),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Randomly visualize processed DexYCB model inputs."
    )
    parser.add_argument(
        "--config",
        default=str(EXPERIMENT_DIR / "configs" / "dexycb_graphormer.yaml"),
    )
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional reproducibility seed; omitted means a new random seed.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to outputs/random_XX_seed_YYYYYYYYYY under this folder.",
    )
    return parser.parse_args()


def tensor_image_to_rgb(image_tensor):
    image = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    return np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)


def save_rgb(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Failed to write image: {path}")


def project_camera_points(points_3d, cam_k):
    points_3d = np.asarray(points_3d, dtype=np.float32)
    cam_k = np.asarray(cam_k, dtype=np.float32)
    homogeneous = points_3d @ cam_k.T
    depth = homogeneous[:, 2]
    valid = np.isfinite(homogeneous).all(axis=1) & (depth > 1e-6)
    points_2d = np.full((len(points_3d), 2), np.nan, dtype=np.float32)
    points_2d[valid] = homogeneous[valid, :2] / depth[valid, None]
    valid &= np.isfinite(points_2d).all(axis=1)
    return points_2d, depth, valid


def draw_projected_joints(image, joints_2d, valid):
    canvas = image.copy()
    height, width = canvas.shape[:2]
    in_frame = (
        valid
        & (joints_2d[:, 0] >= 0)
        & (joints_2d[:, 0] < width)
        & (joints_2d[:, 1] >= 0)
        & (joints_2d[:, 1] < height)
    )
    for edge_index, (start, end) in enumerate(HAND_EDGES):
        if not (in_frame[start] and in_frame[end]):
            continue
        finger_index = min(edge_index // 4, len(FINGER_COLORS_RGB) - 1)
        color = FINGER_COLORS_RGB[finger_index]
        start_point = tuple(np.rint(joints_2d[start]).astype(int))
        end_point = tuple(np.rint(joints_2d[end]).astype(int))
        cv2.line(canvas, start_point, end_point, color, 3, cv2.LINE_AA)
    for joint_index, point in enumerate(joints_2d):
        if not in_frame[joint_index]:
            continue
        center = tuple(np.rint(point).astype(int))
        cv2.circle(canvas, center, 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, center, 3, (20, 20, 20), -1, cv2.LINE_AA)
    return canvas, in_frame


def mano_edges(faces):
    edge_pairs = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
    )
    return np.unique(np.sort(edge_pairs, axis=1), axis=0)


def draw_projected_mesh(image, vertices_2d, depths, valid, faces, edges):
    height, width = image.shape[:2]
    renderable = (
        valid
        & (vertices_2d[:, 0] >= -width)
        & (vertices_2d[:, 0] < 2 * width)
        & (vertices_2d[:, 1] >= -height)
        & (vertices_2d[:, 1] < 2 * height)
    )
    in_frame = (
        valid
        & (vertices_2d[:, 0] >= 0)
        & (vertices_2d[:, 0] < width)
        & (vertices_2d[:, 1] >= 0)
        & (vertices_2d[:, 1] < height)
    )
    face_valid = renderable[faces].all(axis=1)
    face_indices = np.flatnonzero(face_valid)
    if len(face_indices):
        mean_depth = depths[faces[face_indices]].mean(axis=1)
        face_indices = face_indices[np.argsort(mean_depth)[::-1]]

    filled = image.copy()
    for face_index in face_indices:
        polygon = np.rint(vertices_2d[faces[face_index]]).astype(np.int32)
        cv2.fillConvexPoly(filled, polygon, (45, 190, 255), cv2.LINE_AA)
    canvas = cv2.addWeighted(filled, 0.34, image, 0.66, 0.0)

    for start, end in edges:
        if not (renderable[start] and renderable[end]):
            continue
        p1 = tuple(np.rint(vertices_2d[start]).astype(int))
        p2 = tuple(np.rint(vertices_2d[end]).astype(int))
        cv2.line(canvas, p1, p2, (15, 95, 150), 1, cv2.LINE_AA)
    return canvas, in_frame, len(face_indices)


def labelled_tile(image, title, size=224):
    tile = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    tile = np.pad(tile, ((28, 0), (0, 0), (0, 0)), constant_values=18)
    cv2.putText(
        tile,
        title,
        (6, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return tile


def write_overview(output_dir, rows, chunk_size=10):
    headers = ("original", "model input", "3D joints", "MANO mesh")
    for chunk_start in range(0, len(rows), chunk_size):
        chunk = rows[chunk_start : chunk_start + chunk_size]
        rendered_rows = []
        for sample_number, images in chunk:
            tiles = [
                labelled_tile(image, f"{sample_number:03d} {header}")
                for image, header in zip(images, headers)
            ]
            rendered_rows.append(np.concatenate(tiles, axis=1))
        overview = np.concatenate(rendered_rows, axis=0)
        page = chunk_start // chunk_size + 1
        save_rgb(output_dir / f"overview_{page:02d}.jpg", overview)


def main():
    args = parse_args()
    if args.count <= 0:
        raise ValueError("--count must be positive")
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)

    config = normalize_config_paths(load_config(args.config))
    dataset = build_dataset(config, "train")
    if args.count > len(dataset):
        raise ValueError(
            f"Requested {args.count} samples from a dataset of size {len(dataset)}"
        )
    indices = random.Random(seed).sample(range(len(dataset)), args.count)

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else THIS_DIR / "outputs" / f"random_{args.count:02d}_seed_{seed:010d}"
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    samples_dir = output_dir / "samples"

    faces = dataset.mano_model.faces
    edges = mano_edges(faces)
    manifest = {
        "seed": seed,
        "split": "train",
        "count": args.count,
        "config": str(Path(args.config).resolve()),
        "output_dir": str(output_dir),
        "samples": [],
    }
    overview_rows = []

    for sample_number, dataset_index in enumerate(indices, start=1):
        dataset_record = dataset.samples[dataset_index]
        original_bgr = cv2.imread(str(dataset_record["img_path"]), cv2.IMREAD_COLOR)
        if original_bgr is None:
            raise FileNotFoundError(dataset_record["img_path"])
        original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)

        processed = dataset[dataset_index]
        model_input = tensor_image_to_rgb(processed["img"])
        gt_joints = processed["gt_pose"].numpy()
        gt_vertices = processed["gt_vertices"].numpy()
        cam_k = processed["cam_k"].numpy()

        joints_2d, _, joint_projectable = project_camera_points(gt_joints, cam_k)
        joints_view, joints_in_frame = draw_projected_joints(
            model_input, joints_2d, joint_projectable & processed["joint_valid"].numpy()
        )
        vertices_2d, vertex_depths, vertex_projectable = project_camera_points(
            gt_vertices, cam_k
        )
        mesh_view, vertices_in_frame, rendered_faces = draw_projected_mesh(
            model_input,
            vertices_2d,
            vertex_depths,
            vertex_projectable & processed["vertex_valid"].numpy(),
            faces,
            edges,
        )

        sample_dir = samples_dir / f"sample_{sample_number:03d}"
        file_names = (
            "01_original.jpg",
            "02_model_input_augmented.jpg",
            "03_joints_3d_projection.jpg",
            "04_hand_mesh_projection.jpg",
        )
        images = (original_rgb, model_input, joints_view, mesh_view)
        for file_name, image in zip(file_names, images):
            save_rgb(sample_dir / file_name, image)
        overview_rows.append((sample_number, images))

        manifest["samples"].append(
            {
                "sample_number": sample_number,
                "dataset_index": dataset_index,
                "source": dataset_record["img_relative_path"],
                "output_folder": str(sample_dir.relative_to(output_dir)),
                "files": list(file_names),
                "crop_center": processed["crop_center"].tolist(),
                "crop_scale": float(processed["crop_scale"]),
                "valid_joints_in_frame": int(joints_in_frame.sum()),
                "valid_vertices_in_frame": int(vertices_in_frame.sum()),
                "rendered_mesh_faces": int(rendered_faces),
            }
        )
        print(
            f"[{sample_number:02d}/{args.count}] index={dataset_index} "
            f"joints={int(joints_in_frame.sum())}/21 "
            f"vertices={int(vertices_in_frame.sum())}/778"
        )

    write_overview(output_dir, overview_rows)
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, ensure_ascii=False, indent=2)
    with (output_dir / "manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as csv_file:
        field_names = (
            "sample_number",
            "dataset_index",
            "source",
            "output_folder",
            "valid_joints_in_frame",
            "valid_vertices_in_frame",
            "rendered_mesh_faces",
        )
        writer = csv.DictWriter(csv_file, fieldnames=field_names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(manifest["samples"])

    print(f"seed={seed}")
    print(f"output_dir={output_dir}")
    print(f"samples={len(manifest['samples'])}")
    print("visualization=PASSED")


if __name__ == "__main__":
    main()
