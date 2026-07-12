import sys
from pathlib import Path

import torch
import torch.nn.functional as F


THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pl_system_v6_graphormer import PoseLightningModule


class FreiHANDPoseLightningModule(PoseLightningModule):
    """
    FreiHAND-specific wrapper around the original Graphormer LightningModule.

    The upstream training_step/validation_step/test_step assume extra fields
    from other datasets. FreiHAND only provides RGB, 3D joints, 2D joints and
    intrinsics, so this wrapper narrows the batch contract without changing the
    original model definition or checkpoint structure.
    """
    root_joint_idx = 0
    joint_2d_loss_weight = 0.002

    def _make_root_relative(self, joints):
        root = joints[:, self.root_joint_idx : self.root_joint_idx + 1, :]
        return joints - root

    def _project_3d_to_2d(self, joints_3d, cam_k, eps=1e-6):
        points_homo = torch.matmul(joints_3d, cam_k.transpose(1, 2))
        z = points_homo[..., 2:3].clamp_min(eps)
        return points_homo[..., :2] / z

    def _compute_joint_2d_loss(self, pred_joints_3d, gt_joints_2d, cam_k, image_size):
        pred_joints_2d = self._project_3d_to_2d(pred_joints_3d, cam_k)
        valid = torch.isfinite(pred_joints_2d).all(dim=-1) & torch.isfinite(gt_joints_2d).all(dim=-1)

        if not torch.any(valid):
            return pred_joints_2d.sum() * 0.0

        image_scale = float(max(image_size))
        loss = F.smooth_l1_loss(
            pred_joints_2d / image_scale,
            gt_joints_2d / image_scale,
            reduction="none",
            beta=1.0,
        ).mean(dim=-1)
        return loss[valid].mean()

    def _compute_mpjpe_3d(self, pred, gt):
        pred_rel = self._make_root_relative(pred)
        gt_rel = self._make_root_relative(gt)
        return super()._compute_mpjpe_3d(pred_rel, gt_rel)

    def _compute_pa_mpjpe_3d(self, pred, gt):
        pred_rel = self._make_root_relative(pred)
        gt_rel = self._make_root_relative(gt)
        return super()._compute_pa_mpjpe_3d(pred_rel, gt_rel)

    def _compute_root_rigid_mpjpe_3d(self, pred, gt):
        pred_rel = self._make_root_relative(pred)
        gt_rel = self._make_root_relative(gt)
        return super()._compute_root_rigid_mpjpe_3d(pred_rel, gt_rel)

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
    
    def training_step(self, batch, batch_idx):
        imgs = batch["img"]
        gt_pose = batch["gt_pose"]
        gt_pose_2d = batch["gt_pose_2d"]
        cam_k = batch["cam_k"]
        results = self(imgs, imgs)

        loss_3d_pose = 0.0
        loss_2d_pose = 0.0
        for pred_mu, pred_logvar in zip(results["all_stage_pose3d"], results["all_stage_logvars"]):
            loss_3d_pose = loss_3d_pose + self._compute_gnll_loss(pred_mu, pred_logvar, gt_pose)
            loss_2d_pose = loss_2d_pose + self._compute_joint_2d_loss(
                pred_mu, gt_pose_2d, cam_k, imgs.shape[-2:]
            )

        train_loss = loss_3d_pose + self.joint_2d_loss_weight * loss_2d_pose

        self.log("train_loss", train_loss, prog_bar=True)
        self.log("train_loss_3d", loss_3d_pose, prog_bar=False)
        self.log("train_loss_2d", loss_2d_pose, prog_bar=True)
        with torch.no_grad():
            mpjpe_3d = self._compute_mpjpe_3d(results["pose3d"], gt_pose)
            pa_mpjpe_3d = self._compute_pa_mpjpe_3d(results["pose3d"], gt_pose)
            self.log("train_mpjpe_3d", mpjpe_3d, prog_bar=True)
            self.log("train_pa_mpjpe_3d", pa_mpjpe_3d, prog_bar=True)

        return train_loss

    def validation_step(self, batch, batch_idx):
        imgs = batch["img"]
        gt_pose = batch["gt_pose"]
        gt_pose_2d = batch["gt_pose_2d"]
        cam_k = batch["cam_k"]
        results = self(imgs, imgs)

        pred_mu = results["pose3d"]
        pred_logvar = results["pose3d_logvar"]

        val_loss_3d = self._compute_gnll_loss(pred_mu, pred_logvar, gt_pose)
        val_loss_2d = self._compute_joint_2d_loss(pred_mu, gt_pose_2d, cam_k, imgs.shape[-2:])
        val_loss = val_loss_3d + self.joint_2d_loss_weight * val_loss_2d
        val_mpjpe_3d = self._compute_mpjpe_3d(pred_mu, gt_pose)
        val_pa_mpjpe_3d = self._compute_pa_mpjpe_3d(pred_mu, gt_pose)

        self.log("val_loss", val_loss, prog_bar=True)
        self.log("val_loss_3d", val_loss_3d, prog_bar=False)
        self.log("val_loss_2d", val_loss_2d, prog_bar=True)
        self.log("val_mpjpe_3d", val_mpjpe_3d, prog_bar=True)
        self.log("val_pa_mpjpe_3d", val_pa_mpjpe_3d, prog_bar=True)

    def test_step(self, batch, batch_idx):
        imgs = batch["img"]
        gt_pose = batch["gt_pose"]
        gt_pose_2d = batch["gt_pose_2d"]
        cam_k = batch["cam_k"]
        results = self(imgs, imgs)

        pred_mu = results["pose3d"]
        pred_logvar = results["pose3d_logvar"]

        test_loss_3d = self._compute_gnll_loss(pred_mu, pred_logvar, gt_pose)
        test_loss_2d = self._compute_joint_2d_loss(pred_mu, gt_pose_2d, cam_k, imgs.shape[-2:])
        test_loss = test_loss_3d + self.joint_2d_loss_weight * test_loss_2d
        test_mpjpe_3d = self._compute_mpjpe_3d(pred_mu, gt_pose)
        test_pa_mpjpe_3d = self._compute_pa_mpjpe_3d(pred_mu, gt_pose)
        test_root_rigid_mpjpe_3d = self._compute_root_rigid_mpjpe_3d(pred_mu, gt_pose)

        self.log("test_loss", test_loss, prog_bar=True)
        self.log("test_loss_3d", test_loss_3d, prog_bar=False)
        self.log("test_loss_2d", test_loss_2d, prog_bar=True)
        self.log("test_mpjpe_3d", test_mpjpe_3d, prog_bar=True)
        self.log("test_pa_mpjpe_3d", test_pa_mpjpe_3d, prog_bar=True)
        self.log("test_root_rigid_mpjpe_3d", test_root_rigid_mpjpe_3d, prog_bar=True)
