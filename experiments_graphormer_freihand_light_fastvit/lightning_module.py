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
    from other datasets. FreiHAND only provides RGB, 3D joints, 2D joints and
    intrinsics, so this wrapper narrows the batch contract without changing the
    original model definition or checkpoint structure.
    """
    root_joint_idx = 0
    joint_2d_loss_weight = 0.02
    initial_2d_loss_weight = 0.1
    initial_2d_pck_threshold = 0.05
    stage_supervision_weights = (0.1, 0.3, 1.0)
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

    def _compute_joint_2d_loss(
        self, pred_joints_3d, gt_joints_2d, cam_k, image_size, valid_mask=None
    ):
        pred_joints_2d = self._project_3d_to_2d(pred_joints_3d, cam_k)
        valid = torch.isfinite(pred_joints_2d).all(dim=-1) & torch.isfinite(gt_joints_2d).all(dim=-1)
        if valid_mask is not None:
            valid = valid & valid_mask.to(device=valid.device, dtype=torch.bool)

        if not torch.any(valid):
            return pred_joints_2d.nan_to_num().sum() * 0.0

        image_scale = float(max(image_size))
        loss = F.smooth_l1_loss(
            pred_joints_2d / image_scale,
            gt_joints_2d / image_scale,
            reduction="none",
            beta=1.0,
        ).mean(dim=-1)
        return loss[valid].mean()

    def _compute_initial_2d_metrics(
        self, pred_normalized, gt_joints_2d, image_size, valid_mask=None
    ):
        """Compute direct-coordinate loss and diagnostics for the initial head."""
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
                "epe_normalized": zero.detach(),
                "pck": zero.detach(),
                "saturation_ratio": zero.detach(),
            }

        per_joint_loss = F.smooth_l1_loss(
            pred_normalized,
            gt_normalized,
            reduction="none",
            beta=0.05,
        ).mean(dim=-1)
        pred_pixels = pred_normalized * pixel_scale
        epe_px = torch.linalg.vector_norm(pred_pixels - gt_joints_2d, dim=-1)
        epe_normalized = torch.linalg.vector_norm(
            pred_normalized - gt_normalized, dim=-1
        )
        valid_coordinates = valid.unsqueeze(-1).expand_as(pred_normalized)
        saturated = (pred_normalized <= 0.01) | (pred_normalized >= 0.99)
        threshold_pixels = self.initial_2d_pck_threshold * float(
            max(image_h - 1, image_w - 1)
        )
        return {
            "loss": per_joint_loss[valid].mean(),
            "epe_px": epe_px[valid].mean().detach(),
            "epe_normalized": epe_normalized[valid].mean().detach(),
            "pck": (epe_px[valid] <= threshold_pixels).float().mean().detach(),
            "saturation_ratio": saturated[valid_coordinates].float().mean().detach(),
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
        self.log(
            f"{prefix}_initial_2d_epe_normalized",
            metrics["epe_normalized"],
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=batch_size,
        )
        self.log(
            f"{prefix}_initial_2d_pck",
            metrics["pck"],
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=batch_size,
        )
        self.log(
            f"{prefix}_initial_2d_saturation_ratio",
            metrics["saturation_ratio"],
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

    def _compute_l1_loss(self, pred_mu, pred_logvar, gt):
        """
        L1 Loss:
        不使用 pred_logvar，只监督坐标 pred_mu。
        """
        loss = F.l1_loss(pred_mu, gt, reduction='none')
        return loss.mean()


    def _compute_l2_loss(self, pred_mu, pred_logvar, gt):
        """
        L2 Loss / MSE Loss:
        不使用 pred_logvar，只监督坐标 pred_mu。
        """
        loss = F.mse_loss(pred_mu, gt, reduction='none')
        return loss.mean()

    def _normalized_stage_weights(self, num_stages, reference_tensor):
        """Return increasing, normalized weights for deep supervision."""
        configured_weights = self.stage_supervision_weights
        if num_stages < 1:
            raise ValueError("Deep supervision requires at least one prediction stage")
        if num_stages > len(configured_weights):
            raise ValueError(
                f"Configured {len(configured_weights)} stage weights, but the model "
                f"returned {num_stages} prediction stages"
            )

        # Preserve the stronger late-stage weights in one/two-stage ablations.
        weights = reference_tensor.new_tensor(configured_weights[-num_stages:])
        return weights / weights.sum()
    
    def training_step(self, batch, batch_idx):
        imgs = batch["img"]
        gt_pose = batch["gt_pose"]
        gt_pose_2d = batch["gt_pose_2d"]
        cam_k = batch["cam_k"]
        results = self(
            imgs, imgs, cam_k=cam_k, root_3d=batch["origin_3d"]
        )
        gt_pose_relative = self._make_root_relative(gt_pose)
        valid_mask = self._joint_valid_mask(batch, gt_pose)
        gt_wrist = gt_pose[:, self.root_joint_idx : self.root_joint_idx + 1, :]

        all_stage_preds = results["all_stage_pose3d"]
        stage_weights = self._normalized_stage_weights(
            len(all_stage_preds), all_stage_preds[0]
        )
        compute_base_mpjpe = super()._compute_mpjpe_3d
        stage_3d_losses = [
            compute_base_mpjpe(pred_mu, gt_pose_relative, valid_mask)
            for pred_mu in all_stage_preds
        ]
        loss_3d_pose = (torch.stack(stage_3d_losses) * stage_weights).sum()
        main_mpjpe_loss = stage_3d_losses[-1]

        stage_2d_losses = []
        for pred_mu in all_stage_preds:
            pred_camera_coordinates = pred_mu + gt_wrist
            stage_2d_losses.append(
                self._compute_joint_2d_loss(
                    pred_camera_coordinates,
                    gt_pose_2d,
                    cam_k,
                    imgs.shape[-2:],
                    valid_mask=valid_mask,
                )
            )
        loss_2d_pose = (torch.stack(stage_2d_losses) * stage_weights).sum()
        initial_2d_metrics = self._compute_initial_2d_metrics(
            results["initial_pose2d_normalized"],
            gt_pose_2d,
            imgs.shape[-2:],
            valid_mask,
        )

        train_loss = (
            loss_3d_pose
            + self.joint_2d_loss_weight * loss_2d_pose
            + self.initial_2d_loss_weight * initial_2d_metrics["loss"]
        )

        self.log("train_loss", train_loss, prog_bar=True)
        self.log("train_deep_3d_loss", loss_3d_pose, prog_bar=False)
        self.log("train_main_mpjpe_loss", main_mpjpe_loss, prog_bar=True)
        self.log("train_2d_aux_loss", loss_2d_pose, prog_bar=False)
        self._log_initial_2d_metrics(
            "train", initial_2d_metrics, batch_size=imgs.shape[0]
        )
        self.log(
            "train_initial_2d_weighted_ratio",
            self.initial_2d_loss_weight
            * initial_2d_metrics["loss"].detach()
            / loss_3d_pose.detach().clamp_min(1e-8),
            prog_bar=False,
        )
        self.log(
            "train_weighted_2d_ratio",
            self.joint_2d_loss_weight
            * loss_2d_pose.detach()
            / loss_3d_pose.detach().clamp_min(1e-8),
            prog_bar=False,
        )
        for stage_idx, stage_loss in enumerate(stage_3d_losses, start=1):
            self.log(
                f"train_stage{stage_idx}_mpjpe_3d_epoch",
                stage_loss,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                batch_size=imgs.shape[0],
            )
        self.log("train_mpjpe_3d", main_mpjpe_loss, prog_bar=True)
        self.log(
            "train_mpjpe_3d_epoch",
            main_mpjpe_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=imgs.shape[0],
        )
        with torch.no_grad():
            pa_mpjpe_3d = self._compute_pa_mpjpe_3d(results["pose3d"], gt_pose_relative)
            self.log("train_pa_mpjpe_3d", pa_mpjpe_3d, prog_bar=False)
            self.log(
                "train_pa_mpjpe_3d_epoch",
                pa_mpjpe_3d,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                batch_size=imgs.shape[0],
            )

        return train_loss

    def validation_step(self, batch, batch_idx):
        imgs = batch["img"]
        gt_pose = batch["gt_pose"]
        gt_pose_2d = batch["gt_pose_2d"]
        cam_k = batch["cam_k"]
        results = self(
            imgs, imgs, cam_k=cam_k, root_3d=batch["origin_3d"]
        )
        gt_pose_relative = self._make_root_relative(gt_pose)
        valid_mask = self._joint_valid_mask(batch, gt_pose)
        gt_wrist = gt_pose[:, self.root_joint_idx : self.root_joint_idx + 1, :]

        all_stage_preds = results["all_stage_pose3d"]
        stage_weights = self._normalized_stage_weights(
            len(all_stage_preds), all_stage_preds[0]
        )
        compute_base_mpjpe = super()._compute_mpjpe_3d
        stage_3d_losses = [
            compute_base_mpjpe(pred_mu, gt_pose_relative, valid_mask)
            for pred_mu in all_stage_preds
        ]
        val_loss_3d = (torch.stack(stage_3d_losses) * stage_weights).sum()

        stage_2d_losses = [
            self._compute_joint_2d_loss(
                pred_mu + gt_wrist,
                gt_pose_2d,
                cam_k,
                imgs.shape[-2:],
                valid_mask,
            )
            for pred_mu in all_stage_preds
        ]
        val_loss_2d = (torch.stack(stage_2d_losses) * stage_weights).sum()
        initial_2d_metrics = self._compute_initial_2d_metrics(
            results["initial_pose2d_normalized"],
            gt_pose_2d,
            imgs.shape[-2:],
            valid_mask,
        )

        pred_mu = all_stage_preds[-1]
        val_mpjpe_3d = stage_3d_losses[-1]
        val_loss = (
            val_loss_3d
            + self.joint_2d_loss_weight * val_loss_2d
            + self.initial_2d_loss_weight * initial_2d_metrics["loss"]
        )
        val_pa_mpjpe_3d = self._compute_pa_mpjpe_3d(pred_mu, gt_pose_relative)

        self.log("val_loss", val_loss, prog_bar=True)
        self.log("val_deep_3d_loss", val_loss_3d, prog_bar=False)
        self.log("val_main_mpjpe_loss", val_mpjpe_3d, prog_bar=True)
        self.log("val_2d_aux_loss", val_loss_2d, prog_bar=False)
        self._log_initial_2d_metrics(
            "val", initial_2d_metrics, batch_size=imgs.shape[0]
        )
        self.log(
            "val_initial_2d_weighted_ratio",
            self.initial_2d_loss_weight
            * initial_2d_metrics["loss"].detach()
            / val_loss_3d.detach().clamp_min(1e-8),
            prog_bar=False,
        )
        self.log(
            "val_weighted_2d_ratio",
            self.joint_2d_loss_weight
            * val_loss_2d
            / val_loss_3d.clamp_min(1e-8),
            prog_bar=False,
        )
        for stage_idx, stage_loss in enumerate(stage_3d_losses, start=1):
            self.log(
                f"val_stage{stage_idx}_mpjpe_3d",
                stage_loss,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                batch_size=imgs.shape[0],
            )
        self.log("val_mpjpe_3d", val_mpjpe_3d, prog_bar=True)
        self.log("val_pa_mpjpe_3d", val_pa_mpjpe_3d, prog_bar=False)
        self._log_scale_diagnostics("val", pred_mu, gt_pose_relative, valid_mask)

    def test_step(self, batch, batch_idx):
        imgs = batch["img"]
        gt_pose = batch["gt_pose"]
        gt_pose_2d = batch["gt_pose_2d"]
        cam_k = batch["cam_k"]
        results = self(
            imgs, imgs, cam_k=cam_k, root_3d=batch["origin_3d"]
        )
        gt_pose_relative = self._make_root_relative(gt_pose)
        valid_mask = self._joint_valid_mask(batch, gt_pose)
        gt_wrist = gt_pose[:, self.root_joint_idx : self.root_joint_idx + 1, :]

        pred_mu = results["pose3d"]

        test_mpjpe_3d = super()._compute_mpjpe_3d(pred_mu, gt_pose_relative, valid_mask)
        test_loss_2d = self._compute_joint_2d_loss(
            pred_mu + gt_wrist, gt_pose_2d, cam_k, imgs.shape[-2:], valid_mask
        )
        initial_2d_metrics = self._compute_initial_2d_metrics(
            results["initial_pose2d_normalized"],
            gt_pose_2d,
            imgs.shape[-2:],
            valid_mask,
        )
        test_loss = (
            test_mpjpe_3d
            + self.joint_2d_loss_weight * test_loss_2d
            + self.initial_2d_loss_weight * initial_2d_metrics["loss"]
        )
        test_pa_mpjpe_3d = self._compute_pa_mpjpe_3d(pred_mu, gt_pose_relative)
        test_root_rigid_mpjpe_3d = self._compute_root_rigid_mpjpe_3d(
            pred_mu, gt_pose_relative
        )

        self.log("test_loss", test_loss, prog_bar=True)
        self.log("test_main_mpjpe_loss", test_mpjpe_3d, prog_bar=True)
        self.log("test_2d_aux_loss", test_loss_2d, prog_bar=False)
        self._log_initial_2d_metrics(
            "test", initial_2d_metrics, batch_size=imgs.shape[0]
        )
        self.log("test_mpjpe_3d", test_mpjpe_3d, prog_bar=True)
        self.log("test_pa_mpjpe_3d", test_pa_mpjpe_3d, prog_bar=True)
        self.log("test_root_rigid_mpjpe_3d", test_root_rigid_mpjpe_3d, prog_bar=True)
        self._log_scale_diagnostics("test", pred_mu, gt_pose_relative, valid_mask)
