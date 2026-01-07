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
from utils.sample_features_at_points import sample_features_at_points
from models.UpsampleHead4x import UpsampleHead4x
from models.GatedMultiHeadAttention import GatedMultiHeadAttention
from models.ChannelWiseGatedFusion import ChannelWiseGatedFusion
from utils.PositionEmbeddingSine import PositionEmbeddingSine
from models.Pose3DRegressionHead import Pose3DRegressionHead


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return self._norm(x.float()).type_as(x) * self.weight

class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden_dim, bias=False):
        super().__init__()
        # 对应图中的 Gate 路径 和 Up 路径
        # 通常 hidden_dim 会设为 d_model 的 8/3 倍或 4 倍
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=bias)
        self.w_up   = nn.Linear(d_model, hidden_dim, bias=bias)
        
        # 对应图中的 Down 路径
        self.w_down = nn.Linear(hidden_dim, d_model, bias=bias)
        self.act = nn.SiLU() # Qwen/Llama 标配激活函数

    def forward(self, x):
        # 结构：(SiLU(Gate(x)) * Up(x)) -> Down
        return self.w_down(self.act(self.w_gate(x)) * self.w_up(x))

class PoseRefinementLayer(nn.Module):
    def __init__(self, d_model, n_head=8, dim_feedforward=None, dropout=0.1):
        super().__init__()
        
        if dim_feedforward is None:
            dim_feedforward = int(d_model * 4) # 或者 d_model * 8 / 3
        
        # --- 1. Attention 相关的 Norm (Pre-Norm 结构) ---
        self.norm_attn_in = RMSNorm(d_model)
        
        # QK-Norm: 对应图中 Attention 框内部对 Q 和 K 的 RMSNorm
        # 这有助于在大模型或深层网络中稳定 Attention
        self.norm_q = RMSNorm(d_model)
        self.norm_k = RMSNorm(d_model)

        self.cross_attention = GatedMultiHeadAttention(
            d_model=d_model, 
            n_head=n_head, 
            dropout=dropout
        )
        
        # --- 2. MLP 相关的 Norm ---
        self.norm_mlp_in = RMSNorm(d_model)
        
        # --- 3. MLP (SwiGLU 结构) ---
        self.mlp = SwiGLU(d_model, dim_feedforward)
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, point_features, global_feature_map, pos_embed_point, pos_embed_map):
        """
        point_features: [B, N_joints, C] (Query Stream / Residual Stream)
        global_feature_map: [B, C, H, W] (Context)
        """
        
        # ====== Block 1: Attention ======
        # 1. Pre-Norm (对应图中左侧第一个 RMSNorm)
        # 这里只对 Query Stream (point_features) 做 Pre-Norm，因为 Context 是外部输入的
        x_norm = self.norm_attn_in(point_features)
        
        # 2. 准备 Q, K, V
        # Qwen 特性: QK-Norm (对内容进行 Norm)
        
        # --- Query ---
        # Query Content 经过 Q-Norm
        q_content = self.norm_q(x_norm) 
        query = q_content + pos_embed_point # Add PE
        
        # --- Key / Value ---
        # [B, C, H, W] -> [B, H*W, C]
        content_permuted = global_feature_map.permute(0, 2, 3, 1) 
        content_flatten = content_permuted.flatten(1, 2)
        
        # Key Content 经过 K-Norm
        k_content = self.norm_k(content_flatten) 
        
        pos_flatten = pos_embed_map.flatten(2).transpose(1, 2)
        
        key = k_content + pos_flatten # Key = Normed(Content) + PE
        value = content_flatten       # Value 保持原样 (通常 Value 不做 Norm)
        
        # 3. Cross Attention
        attn_out = self.cross_attention(
            query=query,
            key=key,
            value=value,
            is_causal=False
        )
        
        # 4. Residual Connection 1 (对应图中左侧第一个加号)
        # point_features = point_features + Attention(Norm(point_features))
        point_features = point_features + self.dropout(attn_out)
        
        
        # ====== Block 2: MLP (SwiGLU) ======
        # 5. Pre-Norm (对应图中左侧第二个 RMSNorm)
        mlp_in = self.norm_mlp_in(point_features)
        
        # 6. SwiGLU (对应图中下方的 MLP 结构)
        mlp_out = self.mlp(mlp_in)
        
        # 7. Residual Connection 2 (对应图中左侧第二个加号)
        point_features = point_features + self.dropout(mlp_out)
        
        return point_features

class PoseLightningModule(pl.LightningModule):
    def __init__(self, lr=1e-3, num_joints=21, local_model_dir=None, feature_dim=768, layers=[3, 6, -1], upsample_dim=256, num_refine_layers=3):
        super().__init__()
        self.save_hyperparameters() 
        self.layers = layers
        self.upsample_dim = upsample_dim
        
        
        self.point_feature_fusion = ChannelWiseGatedFusion(channel_dim=upsample_dim, num_levels=len(layers))
        # 1. 初始化模型
        self.vitmodel = ViTFeatureExtractor(
            model_name_or_path=local_model_dir, 
            layers_to_extract=[3, 6, -1],
            freeze_backbone=True
        )
        
        # 2. 初始化新的 Decoder
        # self.decoder_pose3d = PoseEstimationModel(
        #     num_joints=num_joints,
        #     feature_dim=768,      
        #     img_size=224,         
        #     patch_size=14,
        #     layers=[3, 6, -1],     
        #     # layers=[-1],    
        # )
        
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
        
        # 冻结 2D 相关模块的参数
        for param in self.decoder_pose2d_heatmap.parameters():
            param.requires_grad = False
        # for param in self.decoder_pose2d.parameters():
        #     param.requires_grad = False
        
        # in_channels_list = [feature_dim] * len(layers)
        # hidden_dim = 256
        # fusion_out_dim = 512
        # self.fusion_block = ViTPoseFusionBlock(
        #     in_channels_list=in_channels_list,
        #     hidden_dim=hidden_dim,
        #     out_dim=fusion_out_dim
        # )
        self.fuse_block = ViTPoseFusionBlock(
            in_channels_list=[self.upsample_dim, self.upsample_dim, self.upsample_dim], 
            hidden_dim=128,  # 中间层维度，可以设为 128 或 256
            out_dim=256      # 你要求的最终输出通道数
        )
        self.upsample_dim = upsample_dim
        self.upsample_heads = nn.ModuleList([
            UpsampleHead4x(
                in_channels=feature_dim, 
                out_channels=self.upsample_dim, 
                hidden_dim=256
            )
            for _ in range(len(layers))
        ])
        
        
        # 1. 位置编码生成器 (输出通道数应为 upsample_dim / 2，因为 x 和 y 拼接后为 upsample_dim)
        # upsample_dim 必须是偶数
        self.pos_embed_layer = PositionEmbeddingSine(num_pos_feats=upsample_dim // 2, normalize=True)
        
        # 2. Gated Attention 模块
        self.cross_attention = GatedMultiHeadAttention(
            d_model=upsample_dim, # 256
            n_head=8, 
            dropout=0.1
        )
        
        # 3. LayerNorm (通常在 Attention 前后加 Norm 是好习惯)
        self.norm_query = nn.LayerNorm(upsample_dim)
        self.norm_context = nn.LayerNorm(upsample_dim)
        
        
        # 定义带 FFN 的 Refinement Layers
        self.refine_layers = nn.ModuleList([
            PoseRefinementLayer(
                d_model=upsample_dim,       # 256
                n_head=8, 
                dim_feedforward=1024,       # 新增: 256 * 4
                dropout=0.1,
                activation="relu"           # 或 "gelu"
            )
            for _ in range(num_refine_layers)
        ])
        
        # --- 新增部分 End ---
        # 初始化 Regression Head
        self.pose_3d_head = Pose3DRegressionHead(
            in_channels=256, 
            mid_channels=128, 
            out_channels=3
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
        # fused_map = self.fusion_block(extracted_features) # torch.Size([16, 512, 16, 16])
        # 对 extracted_features 特征进行上采样,遍历三个层级的特征，分别通过对应的 upsample_head
        upsampled_features = []
        for i, feat in enumerate(extracted_features):
            # feat shape: [B, 768, 16, 16]
            # up_feat shape: [B, 256, 64, 64] (upsample_dim=256)
            up_feat = self.upsample_heads[i](feat)
            upsampled_features.append(up_feat)
        
        
        #  在上采样后的特征图上采样,并在 64x64 的特征图上进行 grid_sample，获得更精细的特征
        joint_features_shallow = sample_features_at_points(upsampled_features[0], pose2d, img_size=(224, 224)) # torch.Size([16, 21, 256])
        joint_features_middle = sample_features_at_points(upsampled_features[1], pose2d, img_size=(224, 224)) # torch.Size([16, 21, 256])
        joint_features_deep   = sample_features_at_points(upsampled_features[2], pose2d, img_size=(224, 224)) # torch.Size([16, 21, 256])
        
        # 可选,拼接这些特征
        # fused_point_features = torch.cat([joint_features_shallow, joint_features_middle, joint_features_deep], dim=-1)
        
        # 将三个特征传入融合模块, used_point_features: [B, 21, 256]
        fused_point_features = self.point_feature_fusion(
            [joint_features_shallow, joint_features_middle, joint_features_deep]
        )

        

        # 将三层 upsampled features 相加融合，作为全局上下文
        # global_feature_map = upsampled_features[0] + upsampled_features[1] + upsampled_features[2] 
        global_feature_map = self.fuse_block(upsampled_features) # [B, 256, 64, 64]



        # 生成位置编码 (Positional Encodings)
        # 1. 生成整个 64x64 特征图的 PE (Map PE)
        # pos_embed_map: [B, 256, 64, 64]
        pos_embed_map = self.pos_embed_layer(global_feature_map)
        
        # 2. 生成 Query 点的 PE (Point PE)
        # 关键技巧：直接在 Map PE 上采样 pose2d 位置，保证 Q 和 K 的位置对齐
        # 使用现有的工具函数 sample_features_at_points
        # pose2d 需要对应到 (224, 224) 的尺度，函数内部处理了归一化
        pos_embed_point = sample_features_at_points(
            pos_embed_map, 
            pose2d, 
            img_size=(224, 224)
        ) 
        # pos_embed_point: [B, 21, 256]

        B, C, H, W = global_feature_map.shape
        
        # Query = 内容(Fused Points) + 位置(Point PE)
        query_content = self.norm_query(fused_point_features)
        query = query_content + pos_embed_point
        
        # [B, C, H, W] -> [B, H*W, C] -> [B, 4096, 256]
        content_permuted = global_feature_map.permute(0, 2, 3, 1) # [B, H, W, C]
        content_flatten = self.norm_context(content_permuted).flatten(1, 2) # [B, H*W, C]
        pos_flatten = pos_embed_map.flatten(2).transpose(1, 2)
        
        
        # 3. 准备 Key 和 Value ("位置编码只加K不加V")
        key = content_flatten + pos_flatten  # Key = Content + PE
        value = content_flatten              # Value = Pure Content
        
        # 4. 执行 Gated Cross Attention
        # query shape: [B, 21, 256]
        # output shape: [B, 21, 256]
        attn_out = self.cross_attention(
            query=query,
            key=key,
            value=value,
            is_causal=False
        )
        
        # 5. 残差连接更新 fused_point_features
        fused_point_features = fused_point_features + attn_out
        curr_point_features = fused_point_features
        for layer in self.refine_layers:
            curr_point_features = layer(
                point_features=curr_point_features,
                global_feature_map=global_feature_map,
                pos_embed_point=pos_embed_point,
                pos_embed_map=pos_embed_map
            )
            
        pred_pose_3d = self.pose_3d_head(curr_point_features)
        
        # 输入: [B, 21, 256] -> 输出: [B, 21, 3]
        pred_pose_3d = self.pose_3d_head(fused_point_features)
    

        pdb.set_trace()
        
        
        
        # pose3d = self.decoder_pose3d(features_dict)
        results["pose3d"] = pred_pose_3d # torch.Size([16, 21, 3])
        results["pose2d"] = pose2d # torch.Size([16, 21, 2])
        return results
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
        
        
        results = self.forward(imgs)
        pred_pose_3d = results['pose3d']
        # pred_heatmap = results['pose2d_heatmap'] # [B, K, 64, 64]
        
        # 计算 3D Loss
        loss_3d_pose = self.criterion(pred_pose_3d, gt_pose)
        loss = loss_3d_pose 
        
        # 记录
        self.log('train_loss', loss, prog_bar=True)
        self.log('loss_3d', loss_3d_pose, prog_bar=True)
        # self.log('loss_2d_hm', loss_2d_heatmap, prog_bar=True) # 监控 Heatmap loss
        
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
        pred_pose_2d_coords = results['pose2d'] # 这是 decode 出来的坐标
        
        # 计算 Loss
        val_loss_3d = self.criterion(pred_pose_3d, gt_pose)
        val_loss = val_loss_3d
        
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