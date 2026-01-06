# pl_system.py
import math
import pdb
import torch
import torch.nn as nn
import pytorch_lightning as pl
from models.model_PoseEstimationModel import PoseEstimationModel
from models.model_vit import ViTFeatureExtractor
from models.pose_2d_decoder import ViTPose2D_Decoder
from models.heatmap_decoder import HeatmapDecoder
from models.model_PoseEstimationModel import ViTPoseFusionBlock
from utils.generate_target_heatmaps import generate_target_heatmaps

class PoseLightningModule(pl.LightningModule):
    def __init__(self, lr=1e-3, num_joints=21, local_model_dir=None, feature_dim=768, layers=[3, 6, -1]):
        super().__init__()
        self.save_hyperparameters() 
        self.layers = layers
        # 1. 初始化模型
        self.vitmodel = ViTFeatureExtractor(
            model_name_or_path=local_model_dir, 
            layers_to_extract=[3, 6, -1],
            freeze_backbone=True
        )
        
        # 2. 初始化新的 Decoder
        self.decoder_pose3d = PoseEstimationModel(
            num_joints=num_joints,
            feature_dim=768,      
            img_size=224,         
            patch_size=14,
            layers=[3, 6, -1],     
            # layers=[-1],    
        )
        
        self.decoder_pose2d_heatmap = ViTPose2D_Decoder(
            in_channels=768,
            hidden_channels=256,
            out_channels=num_joints,
            patch_size=14,
            img_size=(224, 224)
        )
        self.decoder_pose2d = HeatmapDecoder(
            use_dark=True,
            sigma=2,
            blur_kernel=11
        )
        in_channels_list = [feature_dim] * len(layers)
        hidden_dim = 256
        fusion_out_dim = 512
        self.fusion_block = ViTPoseFusionBlock(
            in_channels_list=in_channels_list,
            hidden_dim=hidden_dim,
            out_dim=fusion_out_dim
        )
        # 3. 定义损失函数
        self.criterion = nn.MSELoss()

    def forward(self, x):
        
        
        results = {}
        # 特征提取
        features_dict = self.vitmodel(x) # dict_keys([3, 6, -1]), torch.Size([16, 257, 768])
        feature_deep = features_dict[-1] # torch.Size([16, 21, 2])
       
        # 回归2d坐标
        pose2d_heatmap = self.decoder_pose2d_heatmap(feature_deep) # torch.Size([16, 21, 64, 64])
        results["pose2d_heatmap"] = pose2d_heatmap # 保存 heatmap 用于 loss
        img_w = x.shape[3] 
        hm_w = pose2d_heatmap.shape[3]
        scale_factor = img_w / hm_w  # 224 / 64 = 3.5
        pose2d, scores = self.decoder_pose2d.decode(pose2d_heatmap, img_scale_factor=scale_factor) # torch.Size([16, 21, 2])
        
        # token特征重构回图像尺寸
        extracted_features = []
        for layer_id in self.layers:
            feat = features_dict[layer_id]
            patch_tokens = feat[:, 1:, :] # 去除 CLS
            patch_tokens = patch_tokens.transpose(1, 2) # [B, C, N]
            
            B, C, N = patch_tokens.shape
            H = W = int(math.sqrt(N))
            feature_map = patch_tokens.view(B, C, H, W)
            
            extracted_features.append(feature_map)
        
        # 特征融合
        fused_map = self.fusion_block(extracted_features)
        
        
        pose3d = self.decoder_pose3d(features_dict)
        results["pose3d"] = pose3d # torch.Size([16, 21, 3])
        results["pose2d"] = pose2d # torch.Size([16, 21, 2])
        return results

    def _old_compute_mpjpe(self, pred, gt):
        """
        计算 MPJPE (Mean Per Joint Position Error)
        支持 2D ([B, N, 2]) 或 3D ([B, N, 3]) 关节点坐标
        pred: [B, N, D], gt: [B, N, D], where D in {2, 3}
        """
        # 1. 计算每个关节的欧几里得距离 (L2 Norm)
        # dim=-1 表示在 (x,y,z) 维度上计算范数 -> 结果形状 [B, N]
        dist = torch.norm(pred - gt, dim=-1)
        
        # 2. 对所有样本和所有关节求平均 -> 结果形状 Scalar
        return dist.mean()
    def _compute_mpjpe(self, pred, gt):
        """
        pred: [B, N, 2]
        gt:   [B, N, 2] (包含 -1000 的无效值)
        """
        # 1. 定义有效点掩码：必须在图片范围内 (0~224)
        # 这样 -1000 或者是几十亿的异常值都会被排除
        valid_mask = (gt[..., 0] >= 0) & (gt[..., 0] <= 224) & \
                     (gt[..., 1] >= 0) & (gt[..., 1] <= 224)
        
        # 2. 计算距离
        dist = torch.norm(pred - gt, dim=-1) # [B, N]
        
        # 3. 只对有效点求平均
        if valid_mask.sum() > 0:
            # boolean mask indexing 会把 tensor 展平，但这不影响求 mean
            return dist[valid_mask].mean()
        else:
            return torch.tensor(0.0, device=pred.device)
    def training_step(self, batch, batch_idx):
        imgs = batch['img'] 
        gt_pose = batch['gt_pose'] 
        gt_pose_2d = batch['gt_pose_2d']
        
        
        # --- 【插入调试代码】 ---
        # if batch_idx == 0:
        #     print(f"\n[DEBUG] GT Shape: {gt_pose_2d.shape}")
        #     print(f"[DEBUG] GT Max: {gt_pose_2d.max().item()}")
        #     print(f"[DEBUG] GT Min: {gt_pose_2d.min().item()}")
        #     print(f"[DEBUG] Sample GT: {gt_pose_2d[0, 0, :]}") # 打印第一个样本的第一个关节
        results = self.forward(imgs)
        
        pred_pose_3d = results['pose3d']
        pred_heatmap = results['pose2d_heatmap'] # [B, K, 64, 64]
        
        # 计算 3D Loss
        loss_3d_pose = self.criterion(pred_pose_3d, gt_pose)
        
        # 计算 2D Heatmap Loss 
        # 动态生成 Target Heatmaps
        with torch.no_grad(): # GT 生成不需要梯度
            target_heatmap = generate_target_heatmaps(
                gt_pose_2d, 
                input_size=(224, 224), 
                heatmap_size=(64, 64),
                sigma=2
            )
        
        # 使用 MSE 监督 Heatmap
        loss_2d_heatmap = self.criterion(pred_heatmap, target_heatmap)
        
        # 总 Loss
        loss = loss_3d_pose * 1e-3 + loss_2d_heatmap * 1e3
        
        # 记录
        self.log('train_loss', loss, prog_bar=True)
        self.log('loss_3d', loss_3d_pose, prog_bar=True)
        self.log('loss_2d_hm', loss_2d_heatmap, prog_bar=True) # 监控 Heatmap loss
        
        # MPJPE 仅作为指标查看
        with torch.no_grad():
             mpjpe_2d = self._compute_mpjpe(results['pose2d'], gt_pose_2d)
             mpjpe_3d = self._compute_mpjpe(results['pose3d'], gt_pose)
             self.log('train_mpjpe_2d', mpjpe_2d, prog_bar=True)
             self.log('train_mpjpe_3d', mpjpe_3d, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        imgs = batch['img'] 
        gt_pose = batch['gt_pose'] 
        gt_pose_2d = batch['gt_pose_2d']    
        
        results = self.forward(imgs)
        pred_pose_3d = results['pose3d']
        pred_heatmap = results['pose2d_heatmap']
        pred_pose_2d_coords = results['pose2d'] # 这是 decode 出来的坐标
        
        # 计算 Loss
        val_loss_3d = self.criterion(pred_pose_3d, gt_pose)
        
        target_heatmap = generate_target_heatmaps(
                gt_pose_2d, 
                input_size=(224, 224), 
                heatmap_size=(64, 64)
        )
        val_loss_heatmap = self.criterion(pred_heatmap, target_heatmap)
        
        val_loss = val_loss_3d*1e-3 + val_loss_heatmap*1e3
        
        # 计算 MPJPE (此时使用 decode 出来的坐标是安全的，因为不反向传播)
        val_mpjpe_3d = self._compute_mpjpe(pred_pose_3d, gt_pose)
        val_mpjpe_2d = self._compute_mpjpe(pred_pose_2d_coords, gt_pose_2d)
        
        self.log('val_loss', val_loss, prog_bar=True)
        self.log('val_mpjpe_3d', val_mpjpe_3d, prog_bar=True)
        self.log('val_mpjpe_2d', val_mpjpe_2d, prog_bar=True)
        
        return val_loss
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.1, patience=5
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss"
            }
        }