import sys
from pathlib import Path

import torch
import torch.nn.functional as F


THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments_graphormer_freihand_light_fastvit.pl_system_v6_graphormer import (
    PoseLightningModule,
)


class FreiHANDPoseLightningModule(PoseLightningModule):
    """
    FreiHAND-specific wrapper around the original Graphormer LightningModule.

    The upstream training_step/validation_step/test_step assume extra fields
    from other datasets. This wrapper narrows the batch contract to FreiHAND's
    RGB, 2D/3D joints, MANO vertices and intrinsics.
    """
    root_joint_idx = 0
    hand_bones = (
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
    )

    def _make_root_relative(self, joints):
        root = joints[:, self.root_joint_idx : self.root_joint_idx + 1, :]
        return joints - root

    def _project_3d_to_2d(self, joints_3d, cam_k, eps=1e-6):
        points_homo = torch.matmul(joints_3d, cam_k.transpose(1, 2))
        z = points_homo[..., 2:3].clamp_min(eps)
        return points_homo[..., :2] / z

    def _joint_valid_mask(self, batch, gt_joints_3d):
        valid = torch.isfinite(gt_joints_3d).all(dim=-1)
        for key in ("joint_valid", "joints_valid", "joint_mask", "visibility", "valid"):
            if key not in batch:
                continue
            batch_valid = batch[key].to(device=gt_joints_3d.device)
            if batch_valid.ndim == 1:
                batch_valid = batch_valid[:, None]
            if batch_valid.ndim == 3 and batch_valid.shape[-1] == 1:
                batch_valid = batch_valid.squeeze(-1)
            if batch_valid.ndim != 2:
                raise ValueError(f"Unsupported {key} mask shape: {tuple(batch_valid.shape)}")
            valid = valid & batch_valid.bool().expand_as(valid)
            break
        return valid

    def _compute_initial_2d_metrics(
        self, pred_normalized, gt_joints_2d, image_size, valid_mask=None
    ):
        """Compute the supervised loss and pixel EPE for the initial 2D head."""
        if pred_normalized.shape != gt_joints_2d.shape:
            raise ValueError(
                "Initial 2D prediction and target shapes must match, got "
                f"{tuple(pred_normalized.shape)} and {tuple(gt_joints_2d.shape)}"
            )
        image_h, image_w = image_size
        pixel_scale = pred_normalized.new_tensor(
            (float(image_w) - 1.0, float(image_h) - 1.0)
        ).clamp_min(1.0)
        gt_joints_2d = gt_joints_2d.to(
            device=pred_normalized.device, dtype=pred_normalized.dtype
        )
        gt_normalized = gt_joints_2d / pixel_scale
        valid = (
            torch.isfinite(pred_normalized).all(dim=-1)
            & torch.isfinite(gt_normalized).all(dim=-1)
            & (gt_normalized >= 0.0).all(dim=-1)
            & (gt_normalized <= 1.0).all(dim=-1)
        )
        if valid_mask is not None:
            valid = valid & valid_mask.to(device=valid.device, dtype=torch.bool)

        if not torch.any(valid):
            zero = pred_normalized.nan_to_num().sum() * 0.0
            return {
                "loss": zero,
                "epe_px": zero.detach(),
            }

        per_joint_loss = F.l1_loss(
            pred_normalized,
            gt_normalized,
            reduction="none",
        ).mean(dim=-1)
        pred_pixels = pred_normalized * pixel_scale
        epe_px = torch.linalg.vector_norm(pred_pixels - gt_joints_2d, dim=-1)
        return {
            "loss": per_joint_loss[valid].mean(),
            "epe_px": epe_px[valid].mean().detach(),
        }

    def _log_initial_2d_metrics(self, prefix, metrics, batch_size):
        self.log(f"{prefix}_initial_2d_loss", metrics["loss"], prog_bar=False)
        self.log(
            f"{prefix}_initial_2d_epe_px",
            metrics["epe_px"],
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=batch_size,
        )

    def _compute_mpjpe_3d(self, pred, gt, valid_mask=None):
        pred_rel = self._make_root_relative(pred)
        gt_rel = self._make_root_relative(gt)
        return super()._compute_mpjpe_3d(pred_rel, gt_rel, valid_mask)

    def _compute_pa_mpjpe_3d(self, pred, gt):
        pred_rel = self._make_root_relative(pred)
        gt_rel = self._make_root_relative(gt)
        return super()._compute_pa_mpjpe_3d(pred_rel, gt_rel)

    def _compute_root_rigid_mpjpe_3d(self, pred, gt):
        pred_rel = self._make_root_relative(pred)
        gt_rel = self._make_root_relative(gt)
        return super()._compute_root_rigid_mpjpe_3d(pred_rel, gt_rel)

    def _compute_scale_diagnostics(self, pred, gt, valid_mask=None, eps=1e-8):
        pred_rel = self._make_root_relative(pred)
        gt_rel = self._make_root_relative(gt)
        if valid_mask is None:
            valid_mask = torch.ones_like(pred_rel[..., 0], dtype=torch.bool)
        valid = valid_mask.to(device=pred.device, dtype=torch.bool)
        valid_xyz = valid.unsqueeze(-1).expand_as(pred_rel)

        pred_masked = torch.where(valid_xyz, pred_rel, torch.zeros_like(pred_rel))
        gt_masked = torch.where(valid_xyz, gt_rel, torch.zeros_like(gt_rel))
        numerator = (pred_masked * gt_masked).sum(dim=(1, 2))
        denominator = pred_masked.square().sum(dim=(1, 2)).clamp_min(eps)
        scale = numerator / denominator
        pred_scale_aligned = pred_rel * scale[:, None, None]
        joint_error = torch.linalg.vector_norm(pred_scale_aligned - gt_rel, dim=-1)
        n_mpjpe = joint_error.masked_select(valid).mean()

        coordinate_error = (pred_rel - gt_rel).abs()
        axis_mae = []
        for axis in range(3):
            axis_mae.append(coordinate_error[..., axis].masked_select(valid).mean())

        pred_rms = torch.sqrt(
            pred_masked.square().sum(dim=(1, 2))
            / valid_xyz.sum(dim=(1, 2)).clamp_min(1)
        )
        gt_rms = torch.sqrt(
            gt_masked.square().sum(dim=(1, 2))
            / valid_xyz.sum(dim=(1, 2)).clamp_min(1)
        )
        scale_ratio = (pred_rms / gt_rms.clamp_min(eps)).mean()

        pred_bone_lengths = torch.stack(
            [torch.linalg.vector_norm(pred_rel[:, a] - pred_rel[:, b], dim=-1)
             for a, b in self.hand_bones],
            dim=1,
        )
        gt_bone_lengths = torch.stack(
            [torch.linalg.vector_norm(gt_rel[:, a] - gt_rel[:, b], dim=-1)
             for a, b in self.hand_bones],
            dim=1,
        )
        bone_valid = torch.stack(
            [valid[:, a] & valid[:, b] for a, b in self.hand_bones], dim=1
        )
        bone_length_error = (
            pred_bone_lengths - gt_bone_lengths
        ).abs().masked_select(bone_valid).mean()

        return {
            "n_mpjpe_3d": n_mpjpe,
            "mae_x_3d": axis_mae[0],
            "mae_y_3d": axis_mae[1],
            "mae_z_3d": axis_mae[2],
            "scale_ratio": scale_ratio,
            "bone_length_error": bone_length_error,
        }

    def _log_scale_diagnostics(self, prefix, pred, gt, valid_mask):
        diagnostics = self._compute_scale_diagnostics(pred, gt, valid_mask)
        for name, value in diagnostics.items():
            self.log(f"{prefix}_{name}", value, prog_bar=False)

    @staticmethod
    def _masked_l1_loss(pred, target, valid_mask=None):
        if pred.shape != target.shape:
            raise ValueError(
                f"L1 prediction and target shapes must match, got "
                f"{tuple(pred.shape)} and {tuple(target.shape)}"
            )
        finite = torch.isfinite(pred).all(dim=-1) & torch.isfinite(target).all(dim=-1)
        if valid_mask is not None:
            finite = finite & valid_mask.to(device=finite.device, dtype=torch.bool)
        if not torch.any(finite):
            return pred.nan_to_num().sum() * 0.0
        per_point_loss = F.l1_loss(pred, target, reduction="none").mean(dim=-1)
        return per_point_loss[finite].mean()

    def _mesh_supervision_targets(self, batch):
        if "gt_vertices" not in batch:
            raise KeyError(
                "FreiHAND mesh supervision requires batch['gt_vertices'] with "
                "shape [B, 778, 3]"
            )
        gt_pose = batch["gt_pose"]
        gt_vertices = batch["gt_vertices"].to(
            device=gt_pose.device, dtype=gt_pose.dtype
        )
        if gt_vertices.ndim != 3 or tuple(gt_vertices.shape[1:]) != (778, 3):
            raise ValueError(
                f"gt_vertices must have shape [B, 778, 3], got "
                f"{tuple(gt_vertices.shape)}"
            )
        gt_wrist = gt_pose[:, self.root_joint_idx : self.root_joint_idx + 1, :]
        return self._make_root_relative(gt_pose), gt_vertices - gt_wrist

    def _compute_mesh_losses(self, batch, results, image_size):
        gt_pose_relative, gt_vertices_relative = self._mesh_supervision_targets(batch)
        joint_valid = self._joint_valid_mask(batch, batch["gt_pose"])
        vertex_valid = torch.isfinite(gt_vertices_relative).all(dim=-1)
        loss_2d = self._compute_initial_2d_metrics(
            results["initial_pose2d_normalized"],
            batch["gt_pose_2d"],
            image_size,
            joint_valid,
        )
        loss_3d = self._masked_l1_loss(
            results["pred_mesh_joints"], gt_pose_relative, joint_valid
        )
        loss_vert = self._masked_l1_loss(
            results["pred_vertices"], gt_vertices_relative, vertex_valid
        )
        total_loss = (
            self.uv_loss_weight * loss_2d["loss"]
            + self.joints_loss_weight * loss_3d
            + self.vertices_loss_weight * loss_vert
        )
        return {
            "loss_2d": loss_2d["loss"],
            "loss_3d": loss_3d,
            "loss_vert": loss_vert,
            "total_loss": total_loss,
            "initial_2d_metrics": loss_2d,
            "gt_pose_relative": gt_pose_relative,
            "joint_valid": joint_valid,
        }

    def _log_mesh_losses(self, prefix, losses, batch_size):
        self.log(f"{prefix}_loss_2d", losses["loss_2d"], prog_bar=False)
        self.log(f"{prefix}_loss_3d", losses["loss_3d"], prog_bar=False)
        self.log(f"{prefix}_loss_vert", losses["loss_vert"], prog_bar=False)
        self.log(f"{prefix}_total_loss", losses["total_loss"], prog_bar=True)
        self._log_initial_2d_metrics(
            prefix, losses["initial_2d_metrics"], batch_size=batch_size
        )

    def training_step(self, batch, batch_idx):
        imgs = batch["img"]
        results = self(
            imgs, imgs, cam_k=batch["cam_k"], root_3d=batch["origin_3d"]
        )
        losses = self._compute_mesh_losses(batch, results, imgs.shape[-2:])
        train_mpjpe_3d = super()._compute_mpjpe_3d(
            results["pred_mesh_joints"],
            losses["gt_pose_relative"],
            losses["joint_valid"],
        )
        self.log("train_loss", losses["total_loss"], prog_bar=True)
        self._log_mesh_losses("train", losses, batch_size=imgs.shape[0])
        self.log("train_mpjpe_3d", train_mpjpe_3d, prog_bar=True)
        self.log(
            "train_mpjpe_3d_epoch",
            train_mpjpe_3d,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=imgs.shape[0],
        )
        with torch.no_grad():
            pa_mpjpe_3d = self._compute_pa_mpjpe_3d(
                results["pred_mesh_joints"], losses["gt_pose_relative"]
            )
            self.log("train_pa_mpjpe_3d", pa_mpjpe_3d, prog_bar=False)
            self.log(
                "train_pa_mpjpe_3d_epoch",
                pa_mpjpe_3d,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                batch_size=imgs.shape[0],
            )
        return losses["total_loss"]

    def validation_step(self, batch, batch_idx):
        imgs = batch["img"]
        results = self(
            imgs, imgs, cam_k=batch["cam_k"], root_3d=batch["origin_3d"]
        )
        losses = self._compute_mesh_losses(batch, results, imgs.shape[-2:])
        pred_mesh_joints = results["pred_mesh_joints"]
        val_mpjpe_3d = super()._compute_mpjpe_3d(
            pred_mesh_joints,
            losses["gt_pose_relative"],
            losses["joint_valid"],
        )
        val_pa_mpjpe_3d = self._compute_pa_mpjpe_3d(
            pred_mesh_joints, losses["gt_pose_relative"]
        )

        self.log("val_loss", losses["total_loss"], prog_bar=True)
        self._log_mesh_losses("val", losses, batch_size=imgs.shape[0])
        self.log("val_mpjpe_3d", val_mpjpe_3d, prog_bar=True)
        self.log("val_pa_mpjpe_3d", val_pa_mpjpe_3d, prog_bar=False)
        self._log_scale_diagnostics(
            "val",
            pred_mesh_joints,
            losses["gt_pose_relative"],
            losses["joint_valid"],
        )

    def test_step(self, batch, batch_idx):
        imgs = batch["img"]
        results = self(
            imgs, imgs, cam_k=batch["cam_k"], root_3d=batch["origin_3d"]
        )
        losses = self._compute_mesh_losses(batch, results, imgs.shape[-2:])
        pred_mesh_joints = results["pred_mesh_joints"]
        test_mpjpe_3d = super()._compute_mpjpe_3d(
            pred_mesh_joints,
            losses["gt_pose_relative"],
            losses["joint_valid"],
        )
        test_pa_mpjpe_3d = self._compute_pa_mpjpe_3d(
            pred_mesh_joints, losses["gt_pose_relative"]
        )
        test_root_rigid_mpjpe_3d = self._compute_root_rigid_mpjpe_3d(
            pred_mesh_joints, losses["gt_pose_relative"]
        )

        self.log("test_loss", losses["total_loss"], prog_bar=True)
        self._log_mesh_losses("test", losses, batch_size=imgs.shape[0])
        self.log("test_mpjpe_3d", test_mpjpe_3d, prog_bar=True)
        self.log("test_pa_mpjpe_3d", test_pa_mpjpe_3d, prog_bar=True)
        self.log("test_root_rigid_mpjpe_3d", test_root_rigid_mpjpe_3d, prog_bar=True)
        self._log_scale_diagnostics(
            "test",
            pred_mesh_joints,
            losses["gt_pose_relative"],
            losses["joint_valid"],
        )
