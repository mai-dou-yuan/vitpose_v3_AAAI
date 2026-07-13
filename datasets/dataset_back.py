import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2

class Unrealego3DPoseDataset(Dataset):
    """
    Unrealego 3D 姿态估计数据集加载器
    """
    def __init__(self, data_root):
        super(Unrealego3DPoseDataset, self).__init__()
        self.data_root = data_root
        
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

    def __len__(self):
        return len(self.img_left_files)

    def __getitem__(self, idx):
        # 1. 获取当前索引对应的文件名
        f_left = self.img_left_files[idx]
        f_right = self.img_right_files[idx]
        # f_seg = self.seg_files[idx] # 如果暂时不用分割图，可以注释掉以节省IO
        f_pkl = self.pkl_files[idx]

        # 2. 拼接完整路径
        path_left = os.path.join(self.data_root, f_left)
        path_right = os.path.join(self.data_root, f_right)
        path_pkl = os.path.join(self.data_root, f_pkl)

        # 3. 读取并处理左眼图像
        img_left = cv2.imread(path_left)
        img_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2RGB) # BGR 转 RGB
        
        # 图像预处理: (H, W, C) -> (C, H, W)
        img_left = img_left.transpose((2, 0, 1))
        
        # 转换为 float32。
        # 注意: 此时像素值范围仍是 0-255。如果模型需要 0-1，需要除以 255.0
        # 原代码使用了 np.newaxis 增加了一个维度变成 (1, C, H, W)，通常这是不必要的，
        # 因为 PyTorch DataLoader 会自动堆叠出 Batch 维度。这里我去掉了 np.newaxis。
        img_tensor = torch.from_numpy(img_left.astype(np.float32)) 

        # 4. 读取右眼图像 (作为 hand_back 使用)
        img_right = cv2.imread(path_right)
        img_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2RGB)
        img_right = img_right.transpose((2, 0, 1))
        hand_back_tensor = torch.from_numpy(img_right.astype(np.float32))

        # 5. 读取 Pickle 标签数据
        with open(path_pkl, "rb") as f:
            pkl_data = pickle.load(f)

        # 提取关键信息
        # 假设 frames_info 结构为 [Num_Joints, 3]
        pose_gt = pkl_data["frames_info"][:, :] 
        hand_central_3d = pkl_data["frames_info"][0, :] # 假设第一个点是手部中心
        
        # 提取相机参数 (注意这里硬编码了索引 [2]，请确保数据格式固定)
        cam_k = pkl_data["cam_info"][2]['cam_k']
        dist_coeffs = pkl_data["cam_info"][2]['dist_coeffs']

        # 6. 构造返回字典
        ret_data = {
            "img": img_tensor,              # Shape: [3, H, W]
            "hand_back": hand_back_tensor,  # Shape: [3, H, W]
            "origin_3d": torch.from_numpy(hand_central_3d),
            "gt_pose": torch.from_numpy(pose_gt),
            "cam_k": cam_k,
            "dist_coeffs": dist_coeffs,
            "dataset_idx": idx
        }

        return ret_data