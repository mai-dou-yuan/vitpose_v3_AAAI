import os
import pdb
import pickle
from random import random
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
import albumentations as A
import random
import math
# 用于处理旋转矩阵
from scipy.spatial.transform import Rotation as R


class PoseAugmenter:
    def __init__(self, img_size=224):
        self.img_size = img_size
        
        # 1. 光度/像素增强 (不影响坐标)
        self.pixel_transform = A.Compose([
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.GaussianBlur(blur_limit=(3, 5), p=0.3),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.ToGray(p=0.1),
        ])

    def augment_pixel(self, img):
        """只改变外观，不改变坐标"""
        # img: numpy array (H, W, 3) RGB
        return self.pixel_transform(image=img)['image']

    def augment_rotation(self, img, joints_3d, cam_k, max_degree=30):
        """
        几何旋转增强：
        1. 旋转图像
        2. 绕 Z 轴旋转 3D 坐标
        3. (通常不需要修改内参，除非旋转中心不是光心)
        """
        if random.random() < 0.5: # 50% 概率不旋转
            return img, joints_3d, cam_k
        
        angle = random.uniform(-max_degree, max_degree)
        h, w = img.shape[:2]
        center = (w // 2, h // 2)

        # 1. 图像旋转
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        img_rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))

        # 2. 3D 坐标旋转 (绕 Z 轴 - Optical Axis)
        # 角度转弧度 (注意：图像逆时针旋转 angle，相当于坐标点顺时针旋转，或者坐标系逆时针旋转)
        # 在相机坐标系下，Z 是光轴。通常我们认为旋转图像平面等同于让物体绕 Z 轴旋转。
        # 注意方向：OpenCV 的旋转是逆时针为正。
        theta = -np.deg2rad(angle) 
        
        # 构建绕 Z 轴的旋转矩阵
        cos_a = np.cos(theta)
        sin_a = np.sin(theta)
        rot_matrix_z = np.array([
            [cos_a, -sin_a, 0],
            [sin_a,  cos_a, 0],
            [0,      0,     1]
        ], dtype=np.float32)

        # joints_3d shape: (N, 3) -> (3, N) -> rot * coords -> (N, 3)
        joints_3d_rotated = joints_3d @ rot_matrix_z.T
        
        return img_rotated, joints_3d_rotated, cam_k


class Unrealego3DPoseDataset(Dataset):
    """
    Unrealego 3D 姿态估计数据集加载器
    """
    def __init__(self, data_root, img_size=224, is_train=True):
        super(Unrealego3DPoseDataset, self).__init__()
        self.data_root = data_root
        self.img_size = img_size
        self.is_train = is_train  # 记录是否为训练模式
        # 初始化增强器
        if self.is_train:
            self.augmenter = PoseAugmenter(img_size)
        
        # 在初始化时一次性加载并排序所有文件名，避免在 __getitem__ 中重复扫描文件夹
        self.img_left_files, self.img_right_files, self.seg_files, self.pkl_files = self._collect_dataset(data_root)

        # 检查文件数量是否一致
        assert len(self.img_left_files) == len(self.pkl_files), "图片和标签文件数量不匹配"

    def _collect_dataset(self, data_root):
        """
        扫描数据根目录，收集并排序各类文件的路径
        """
        data_origin_left = []
        data_origin_right = []
        data_seg = []
        data_pkl = []

        # 遍历目录
        for file_name in os.listdir(data_root):
            if file_name.endswith("_origin_left.jpg"):
                data_origin_left.append(file_name)
            elif file_name.endswith("_origin_right.jpg"):
                data_origin_right.append(file_name)
            elif file_name.endswith("_seg.jpg"):
                data_seg.append(file_name)
            elif file_name.endswith(".pkl"): # 增加具体的后缀检查，防止读取到系统隐藏文件
                data_pkl.append(file_name)
        
        # 根据文件名前6位数字进行排序 (假设格式为 000001_xxxx.jpg)
        # 这一步非常重要，保证图片和标签一一对应
        data_origin_left.sort(key=lambda x: int(x[:6]))
        data_origin_right.sort(key=lambda x: int(x[:6]))
        data_seg.sort(key=lambda x: int(x[:6]))
        data_pkl.sort(key=lambda x: int(x[:6]))

        return data_origin_left, data_origin_right, data_seg, data_pkl
    def _old_project_3d_to_pixel(self, joints_3d, camk):
        """
        将相机坐标系下的3D点投影到像素坐标系 (u, v)。
        
        参数:
            joints_3d: np.ndarray, shape (N, 3) 或 (21, 3)
                    包含点的 (X, Y, Z) 坐标。
            camk:      np.ndarray, shape (3, 3)
                    相机内参矩阵 K。
                    [[fx, s, cx],
                        [0, fy, cy],
                        [0,  0,  1]]
        
        返回:
            joints_2d: np.ndarray, shape (N, 2)
                    包含投影后的 (u, v) 坐标。
        """
        # 确保输入是 numpy 数组
        joints_3d = np.array(joints_3d)
        camk = np.array(camk)
        
        # 验证维度
        assert joints_3d.shape[-1] == 3, "joints_3d 最后一维必须是 3 (X, Y, Z)"
        assert camk.shape == (3, 3), "camk 形状必须是 (3, 3)"
        
        # 矩阵乘法投影
        # 公式: P_uvz = K * P_xyz
        # 代码中因为 joints_3d 是 (N, 3)，所以我们用 (joints_3d @ camk.T)
        # 维度变化: (N, 3) @ (3, 3).T -> (N, 3)
        points_homo = joints_3d @ camk.T
        
        # 获取 Z 坐标用于透视除法
        # slice range 2:3 是为了保持维度为 (N, 1)，方便广播
        z = points_homo[:, 2:3]
        
        # 处理 Z=0 的情况（防止除以0报错，虽然实际数据中不应有Z=0的点）
        # 这里添加一个小 epsilon 或者仅仅依靠 numpy 的广播除法
        # 为了安全起见，通常会加一个极小值，或者假设 Z > 0
        z = np.maximum(z, 1e-8) 
        
        # 透视除法: u = X'/Z', v = Y'/Z'
        uv = points_homo[:, :2] / z
        
        return uv
    
    def _project_3d_to_pixel(self, joints_3d, camk):
        # ... 前面保持不变 ...
        joints_3d = np.array(joints_3d)
        camk = np.array(camk)
        
        points_homo = joints_3d @ camk.T
        z = points_homo[:, 2:3]
        
        # --- 【修改开始】 ---
        
        # 1. 建立掩码：只有 Z > 1cm (0.01) 的点才是有效的
        # (假设你的单位是米或毫米，如果是毫米这里改大点，比如 10)
        valid_z_mask = z > 1e-2 
        
        # 2. 安全除法 (防止除以 0 报错)
        z_safe = np.maximum(z, 1e-8) 
        uv = points_homo[:, :2] / z_safe
        
        # 3. 强制覆盖：将深度无效的点，坐标设为 -1000
        # squeeze() 是为了把 (N, 1) 变成 (N,) 匹配索引
        uv[~valid_z_mask.squeeze()] = -1000.0
        
        # --- 【修改结束】 ---
        
        return uv
    def __len__(self):
        return len(self.img_left_files)

    def __getitem__(self, idx):
        f_left = self.img_left_files[idx]
        f_right = self.img_right_files[idx]
        f_pkl = self.pkl_files[idx]

        path_left = os.path.join(self.data_root, f_left)
        path_right = os.path.join(self.data_root, f_right)
        path_pkl = os.path.join(self.data_root, f_pkl)

        # 1. 读取原始图片 (为了获取原始尺寸)
        img_left = cv2.imread(path_left)
        img_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2RGB) # torch.Size([16, 3, 480, 640])
        
        # 获取原始尺寸 (Height, Width)
        old_h, old_w = img_left.shape[:2]
        
        # 2. Resize 到 224x224
        # self.img_size 是你设定的 new_size (例如 224)
        img_left = cv2.resize(img_left, (self.img_size, self.img_size))
        
        # HWC -> CHW 并归一化
        img_left = img_left.transpose((2, 0, 1))
        img_tensor = torch.from_numpy(img_left.astype(np.float32) / 255.0)

        # 处理右眼图 (同样的 Resize 逻辑)
        img_right = cv2.imread(path_right)
        img_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2RGB)
        img_right = cv2.resize(img_right, (self.img_size, self.img_size))
        img_right = img_right.transpose((2, 0, 1))
        hand_back_tensor = torch.from_numpy(img_right.astype(np.float32) / 255.0)

        # 3. 处理标签与内参
        with open(path_pkl, "rb") as f:
            pkl_data = pickle.load(f)
        pose_gt = pkl_data["frames_info"][:, :]  
        hand_central_3d = pkl_data["frames_info"][0, :]
        # pose_gt_2d = pkl_data["joints_2d"][:, :] 

        # # 处理 2D 坐标缩放 
        # # 计算缩放比例
        # # 注意：old_w, old_h 在前面读取 img_left 时已经获取
        # scale_x = self.img_size / old_w
        # scale_y = self.img_size / old_h
        # # 复制一份数据，避免修改原始数据
        # pose_gt_2d_rescaled = pose_gt_2d.copy()
        # # 对 X 轴坐标 (第0列) 乘以宽度缩放比
        # pose_gt_2d_rescaled[:, 0] *= scale_x
        # # 对 Y 轴坐标 (第1列) 乘以高度缩放比
        # pose_gt_2d_rescaled[:, 1] *= scale_y
        # # 2d坐标处理结束
        
        # 获取原始内参 (注意：必须使用 .copy() 以防修改原始缓存或引用)
        cam_k_original = pkl_data["cam_info"][2]['cam_k'].copy()
        dist_coeffs = pkl_data["cam_info"][2]['dist_coeffs']

        # ============== 核心修改：调整内参 ==============
        # 计算缩放比例
        scale_x = self.img_size / old_w
        scale_y = self.img_size / old_h
        
        cam_k_new = cam_k_original.copy()
        # 调整 fx, cx (x轴方向)
        cam_k_new[0, 0] *= scale_x
        cam_k_new[0, 2] *= scale_x
        # 调整 fy, cy (y轴方向)
        cam_k_new[1, 1] *= scale_y
        cam_k_new[1, 2] *= scale_y

        
        
        
        gt_pose_2d = self._project_3d_to_pixel(pose_gt, cam_k_new)
        
        ret_data = {
            "img": img_tensor,
            "hand_back": hand_back_tensor,
            "origin_3d": torch.from_numpy(hand_central_3d).float(),
            "gt_pose": torch.from_numpy(pose_gt).float(), # torch.Size([16, 21, 3])
            "cam_k": torch.from_numpy(cam_k_new).float(), # 返回新的内参
            "dist_coeffs": dist_coeffs,
            "dataset_idx": idx, 
            "gt_pose_2d": torch.from_numpy(gt_pose_2d).float(),
        }

        return ret_data