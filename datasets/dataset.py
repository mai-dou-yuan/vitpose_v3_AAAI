import os
import pdb
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
import random
import math
import albumentations as A  
from visibility_occlusion_code.utils.visibility_proxy import (
    HAND_BONES,
    VisibilityConfig,
    classify_joint_visibility,
    visible_joint_ratio,
)


# === 数据分布统计 ===
# 用户: chenmei         -> 贡献帧数: 1002
# 用户: liuzhibing      -> 贡献帧数: 892
# 用户: zhuxingmeng     -> 贡献帧数: 787
# 用户: dingyi          -> 贡献帧数: 754
# 用户: wuxi            -> 贡献帧数: 751
# 用户: liuyuebing      -> 贡献帧数: 745
# 用户: wangjie         -> 贡献帧数: 723
# 用户: wangruiyang     -> 贡献帧数: 655
# 用户: liangbingqian   -> 贡献帧数: 652
# 用户: geyuhua         -> 贡献帧数: 537
# 用户: gaozhiwei       -> 贡献帧数: 518
# 用户: jiangjiacheng   -> 贡献帧数: 366
# 用户: chennenglun     -> 贡献帧数: 341
# 用户: huangxiangdong  -> 贡献帧数: 252
# 用户: wangxingxing    -> 贡献帧数: 200

users_map = {
    'chenmei': 0,
    'chennenglun': 1,
    'dingyi': 2,
    'gaozhiwei': 3,
    'geyuhua': 4,
    'huangxiangdong': 5,
    'jiangjiacheng': 6,
    'liangbingqian': 7,
    'liuyuebing': 8,
    'liuzhibing': 9,
    "wangjie": 10, 
    "wangruiyang": 11, 
    "wangxingxing":12, 
    "wuxi":13,
    "zhuxingmeng":14, 
}


class PoseAugmenter:
    """
    姿态增强器：支持双目同步旋转和像素增强
    """
    def __init__(self, img_size=518):
        self.img_size = img_size
        self.pixel_transform = A.Compose([
        # 1. 颜色增强
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
        # A.OneOf([
        #     # 模拟手部快速移动带来的拖影 
        #     A.MotionBlur(blur_limit=(3, 7), p=1.0), 
            
        #     # 模拟偶尔的失焦 
        #     A.GaussianBlur(blur_limit=(3, 3), p=1.0),
        # ], p=0.2),
        ])
    def augment_pixel(self, img):
        """只改变外观，不改变坐标"""
        return self.pixel_transform(image=img)['image']

    def augment_rotation_stereo(self, img_left, img_right, joints_3d, origin_3d, cam_k, max_degree=30):
        """
        双目几何旋转增强：
        1. 旋转左图和右图 (使用相同的角度)
        2. 旋转 3D 坐标 (joints + origin)
        3. 修正内参 K 中的主点
        """
        if random.random() < 0.5: # 50% 概率不旋转
            return img_left, img_right, joints_3d, origin_3d, cam_k
        
        # 生成唯一的随机角度
        angle = random.uniform(-max_degree, max_degree)
        
        #  图像旋转 (左右图使用相同的 M) 
        h, w = img_left.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0) # 旋转矩阵

        # 旋转左图
        img_left_rot = cv2.warpAffine(
            img_left, M, (w, h), 
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0)
        )
        
        # 旋转右图 (关键：应用完全相同的变换)
        img_right_rot = cv2.warpAffine(
            img_right, M, (w, h), 
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0)
        )

        # === 3. 3D 坐标旋转 (绕 Camera Z 轴) ===
        theta = -np.deg2rad(angle) 
        cos_a = np.cos(theta)
        sin_a = np.sin(theta)
        rot_matrix_z = np.array([
            [cos_a, -sin_a, 0],
            [sin_a,  cos_a, 0],
            [0,      0,     1]
        ], dtype=np.float32)

        # 旋转关节坐标 (N, 3)
        joints_3d_rotated = joints_3d @ rot_matrix_z.T
        
        # 旋转中心点坐标 (3,) -> (1, 3) -> (3,)
        origin_3d_rotated = (origin_3d.reshape(1, 3) @ rot_matrix_z.T).reshape(3)

        # 更新相机内参 K (主点旋转) 
        cx, cy = cam_k[0, 2], cam_k[1, 2]
        original_principal_point = np.array([cx, cy, 1.0])
        new_principal_point = M @ original_principal_point # 使用同一个 M
        
        cam_k_new = cam_k.copy()
        cam_k_new[0, 2] = new_principal_point[0]
        cam_k_new[1, 2] = new_principal_point[1]
        
        return img_left_rot, img_right_rot, joints_3d_rotated, origin_3d_rotated, cam_k_new

DEFAULT_VISIBILITY_PROFILE = {
    "finger_scale": 0.12,
    "finger_min": 0.5,
    "finger_max": 3.5,
    "palm_scale": 2.0,
    "palm_min": 1.0,
    "palm_max": 6.5,
    "depth_scale": 1.0,
    "depth_min": 0.5,
    "depth_max": 3.5,
}


class Unrealego3DPoseDataset(Dataset):
    """
    Unrealego 3D 姿态估计数据集加载器 (含旋转与像素增强)
    """
    def __init__(
        self,
        data_root,
        img_size=518,
        is_train=True,
        target_user_ids=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        visibility_profile=None,
    ):
        super(Unrealego3DPoseDataset, self).__init__()
        self.data_root = data_root
        self.img_size = img_size
        self.is_train = is_train  # 是否为训练模式
        self.target_user_ids = target_user_ids  # 保存目标用户ID列表
        self.visibility_profile = DEFAULT_VISIBILITY_PROFILE.copy()
        if visibility_profile is not None:
            self.visibility_profile.update(visibility_profile)
        # 初始化数据增强器
        if self.is_train:
            self.augmenter = PoseAugmenter(img_size)

        # 收集文件列表
        self.img_left_files, self.img_right_files, self.seg_files, self.pkl_files = self._collect_dataset(data_root)
        self._filter_by_users()
        assert len(self.img_left_files) == len(self.pkl_files), "图片和标签文件数量不匹配"
        self.visibility_image_size = (img_size, img_size)

    def _collect_dataset(self, data_root):
        """扫描数据根目录，收集并排序各类文件的路径"""
        data_origin_left = []
        data_origin_right = []
        data_seg = []
        data_pkl = []
        # # === 调试代码 START ===
        # if not os.path.exists(data_root):
        #     print(f"[ERROR] 数据路径不存在: {data_root}")
        #     return [], [], [], []
            
        # all_files = os.listdir(data_root)
        # print(f"[DEBUG] 在路径 {data_root} 下找到了 {len(all_files)} 个文件/文件夹")
        # if len(all_files) > 0:
        #     print(f"[DEBUG] 前5个文件名为: {all_files[:5]}")
        # # === 调试代码 END ===

        for file_name in os.listdir(data_root):
            if file_name.endswith("_origin_left.jpg"):
                data_origin_left.append(file_name)
            elif file_name.endswith("_origin_right.jpg"):
                data_origin_right.append(file_name)
            elif file_name.endswith("_seg.jpg"):
                data_seg.append(file_name)
            elif file_name.endswith(".pkl"):
                data_pkl.append(file_name)
        
        # 排序确保一一对应
        data_origin_left.sort(key=lambda x: int(x[:6]))
        data_origin_right.sort(key=lambda x: int(x[:6]))
        data_seg.sort(key=lambda x: int(x[:6]))
        data_pkl.sort(key=lambda x: int(x[:6]))

        return data_origin_left, data_origin_right, data_seg, data_pkl

    # def _project_3d_to_pixel(self, joints_3d, camk):
    #     """将相机坐标系下的3D点投影到像素坐标系，包含安全检查"""
    #     joints_3d = np.array(joints_3d)
    #     camk = np.array(camk)
        
    #     # 投影 P_uvz = K * P_xyz
    #     points_homo = joints_3d @ camk.T
    #     z = points_homo[:, 2:3]
        
    #     # 1. 建立掩码：只有 Z > 1cm (0.01m) 的点才是有效的
    #     valid_z_mask = z > 1e-2 
        
    #     # 2. 安全除法
    #     z_safe = np.maximum(z, 1e-8) 
    #     uv = points_homo[:, :2] / z_safe
        
    #     # 3. 强制覆盖：将深度无效的点，坐标设为 -1000
    #     uv[~valid_z_mask.squeeze()] = -1000.0
        
    #     return uv
    # 在 dataset.py 的 Unrealego3DPoseDataset 类中

    def _project_3d_to_pixel(self, joints_3d, camk, dist_coeffs=None):
        """
        将相机坐标系下的3D点投影到像素坐标系，支持畸变处理。
        :param joints_3d: (N, 3) numpy array
        :param camk: (3, 3) numpy array
        :param dist_coeffs: (5,) or (8,) numpy array, default None
        """
        joints_3d = np.array(joints_3d, dtype=np.float32)
        camk = np.array(camk, dtype=np.float32)
        
        # 1. 深度有效性检查 (Z > 10mm)
        # 注意：这里我们只用 Z 来判断是否在相机前方，不参与投影计算
        z = joints_3d[:, 2:3]
        valid_z_mask = z > 1e-2 
        
        # 2. 投影计算
        if dist_coeffs is not None and np.any(dist_coeffs):
            dist_coeffs = np.array(dist_coeffs, dtype=np.float32)
            # cv2.projectPoints 需要:
            # objectPoints: (N, 1, 3) 或 (N, 3)
            # rvec, tvec: 这里的 joints_3d 已经是相机坐标系了，所以 r=0, t=0
            r_vec = np.zeros((3, 1), dtype=np.float32)
            t_vec = np.zeros((3, 1), dtype=np.float32)
            
            # 返回值 imagePoints shape 为 (N, 1, 2)
            uv_distorted, _ = cv2.projectPoints(joints_3d, r_vec, t_vec, camk, dist_coeffs)
            uv = uv_distorted.squeeze() # -> (N, 2)
        else:
            # 无畸变时的标准针孔投影 (兼容无畸变的逻辑)
            points_homo = joints_3d @ camk.T
            z_safe = np.maximum(z, 1e-8)
            uv = points_homo[:, :2] / z_safe

        # 3. 处理无效点
        # 将 Z <= threshold 的点坐标强制设为 -1000
        # 注意 valid_z_mask 的维度匹配
        if uv.ndim == 1: # 处理只有一个点的情况
            uv = uv[np.newaxis, :]
            
        uv[~valid_z_mask.squeeze()] = -1000.0
        
        return uv
    def _filter_by_users(self):
        """
        内部方法：遍历所有pkl文件，检查用户ID，剔除不在 target_user_ids 中的样本。
        """
        valid_indices = []
        
        for idx, f_pkl in enumerate(self.pkl_files):
            path_pkl = os.path.join(self.data_root, f_pkl)
            try:
                with open(path_pkl, "rb") as f:

                    pkl_data = pickle.load(f)
                    
                username = pkl_data.get("user", "")
                user_id = users_map.get(username, -1) # 获取用户ID，未知用户设为-1
                # # 添加调试打印（只打印前5个文件）
                # if idx < 15:
                #     print(f"[DEBUG] File: {f_pkl}, User: {username}, Mapped ID: {user_id}")

                if user_id in self.target_user_ids:
                    valid_indices.append(idx)
                    
            except Exception as e:
                print(f"Error reading {path_pkl}: {e}")
                continue

        # 根据有效索引更新所有文件列表
        self.img_left_files = [self.img_left_files[i] for i in valid_indices]
        self.img_right_files = [self.img_right_files[i] for i in valid_indices]
        # self.seg_files = [self.seg_files[i] for i in valid_indices]
        self.pkl_files = [self.pkl_files[i] for i in valid_indices]

    def _build_visibility_config(self, pose_gt_3d):
        pose = np.asarray(pose_gt_3d, dtype=np.float32)
        bone_lengths = []
        for start_idx, end_idx in HAND_BONES:
            bone_length = np.linalg.norm(pose[start_idx] - pose[end_idx])
            if np.isfinite(bone_length) and bone_length > 1e-6:
                bone_lengths.append(float(bone_length))

        if bone_lengths:
            median_bone = float(np.median(bone_lengths))
        else:
            median_bone = 25.0

        profile = self.visibility_profile
        finger_radius = float(np.clip(
            median_bone * profile["finger_scale"],
            profile["finger_min"],
            profile["finger_max"],
        ))
        joint_radius = finger_radius
        palm_radius = float(np.clip(
            finger_radius * profile["palm_scale"],
            profile["palm_min"],
            profile["palm_max"],
        ))
        depth_margin = float(np.clip(
            finger_radius * profile["depth_scale"],
            profile["depth_min"],
            profile["depth_max"],
        ))
        return VisibilityConfig(
            image_size=self.visibility_image_size,
            finger_radius=finger_radius,
            joint_radius=joint_radius,
            palm_radius=palm_radius,
            depth_margin=depth_margin,
        )

    def _compute_visibility_targets(self, pose_gt_3d, cam_k, dist_coeffs):
        coeffs = None if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float32).reshape(-1)
        visibility_config = self._build_visibility_config(pose_gt_3d)
        result = classify_joint_visibility(
            pose_gt_3d,
            cam_k,
            coeffs,
            visibility_config,
        )
        ratio = visible_joint_ratio(result.labels[np.newaxis, :]).astype(np.float32)
        return result.labels, result.in_view_mask, ratio

    def __len__(self):
        return len(self.img_left_files)

    def __getitem__(self, idx):
        f_left = self.img_left_files[idx]
        f_right = self.img_right_files[idx]
        f_pkl = self.pkl_files[idx]

        path_left = os.path.join(self.data_root, f_left)
        path_right = os.path.join(self.data_root, f_right)
        path_pkl = os.path.join(self.data_root, f_pkl)

        # 读取原始图片 
        img_left = cv2.imread(path_left)
        img_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2RGB)
        
        img_right = cv2.imread(path_right)
        img_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2RGB)
        
        old_h, old_w = img_left.shape[:2]
        
        # 读取标签
        with open(path_pkl, "rb") as f:
            pkl_data = pickle.load(f)
        pose_gt_3d = pkl_data["frames_info"][:, :]  
        hand_central_3d = pkl_data["frames_info"][0, :] # 根节点
        # 读取相机参数
        if 2 in pkl_data["cam_info"]:
                current_cam_id = 2
        elif 6 in pkl_data["cam_info"]:
                current_cam_id = 6
        elif 4 in pkl_data["cam_info"]:
                current_cam_id = 4
        elif 1 in pkl_data["cam_info"]:
                current_cam_id = 1
        
        # cam_k_original = pkl_data["cam_info"][2]['cam_k'].copy()
        # dist_coeffs = pkl_data["cam_info"][2]['dist_coeffs']
        cam_k_original = pkl_data["cam_info"][current_cam_id]['cam_k'].copy()
        dist_coeffs = pkl_data["cam_info"][current_cam_id]['dist_coeffs']
        
        # 读取用户名
        username = pkl_data["user"]

        # Resize 预处理
        img_left = cv2.resize(img_left, (self.img_size, self.img_size))
        img_right = cv2.resize(img_right, (self.img_size, self.img_size))
        
        # 内参调整 (针对 Resize)
        scale_x = self.img_size / old_w
        scale_y = self.img_size / old_h
        
        cam_k_new = cam_k_original.copy()
        cam_k_new[0, 0] *= scale_x 
        cam_k_new[0, 2] *= scale_x 
        cam_k_new[1, 1] *= scale_y 
        cam_k_new[1, 2] *= scale_y 

        # 数据增强 
        if self.is_train:
            # 几何增强 (双目同步旋转)，传入 left, right, joints, origin
            img_left, img_right, pose_gt_3d, hand_central_3d, cam_k_new = \
                self.augmenter.augment_rotation_stereo(
                    img_left, img_right, pose_gt_3d, hand_central_3d, cam_k_new
                )

            # 像素增强 (左右图独立增强，增加鲁棒性)
            img_left = self.augmenter.augment_pixel(img_left)
            img_right = self.augmenter.augment_pixel(img_right)


        # 3. 转 Tensor 并归一化
        img_left = img_left.transpose((2, 0, 1))
        img_tensor = torch.from_numpy(img_left.astype(np.float32) / 255.0)

        img_right = img_right.transpose((2, 0, 1))
        hand_back_tensor = torch.from_numpy(img_right.astype(np.float32) / 255.0)

        # 4. 重新投影生成 2D GT (使用增强后的 3D 和 K)
        gt_pose_2d = self._project_3d_to_pixel(pose_gt_3d, cam_k_new, dist_coeffs=dist_coeffs)
        visibility_label, in_view_mask, visible_ratio = self._compute_visibility_targets(
            pose_gt_3d,
            cam_k_new,
            dist_coeffs,
        )

        ret_data = {
            "img": img_tensor,
            "hand_back": hand_back_tensor,  
            "origin_3d": torch.from_numpy(hand_central_3d).float(), 
            "gt_pose": torch.from_numpy(pose_gt_3d).float(),
            "cam_k": torch.from_numpy(cam_k_new).float(),
            "dist_coeffs": dist_coeffs,
            "dataset_idx": idx, 
            "gt_pose_2d": torch.from_numpy(gt_pose_2d).float(),
            "visibility_label": torch.from_numpy(visibility_label).long(),
            "in_view_mask": torch.from_numpy(in_view_mask).bool(),
            "visible_joint_ratio": torch.from_numpy(visible_ratio).float(),
        }
        return ret_data
    
    
    


























