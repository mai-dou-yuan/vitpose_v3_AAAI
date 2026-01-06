import os
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
import yaml

# 导入之前写好的类
from datasets.dataset import Unrealego3DPoseDataset
from pl_system import PoseLightningModule

def load_config(config_path="configs/config.yaml"):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def main():
    # ================= 加载配置 =================
    config = load_config()

    # 从配置文件中读取参数
    DATA_ROOT = config['data']['root']
    TRAIN_DIR = os.path.join(DATA_ROOT, config['data']['train_dir'])
    VAL_DIR = os.path.join(DATA_ROOT, config['data']['val_dir'])
    TEST_DIR = os.path.join(DATA_ROOT, config['data']['test_dir'])

    BATCH_SIZE = config['training']['batch_size']
    MAX_EPOCHS = config['training']['max_epochs']
    NUM_WORKERS = config['training']['num_workers']
    LEARNING_RATE = config['training']['learning_rate']
    local_model_dir = config['model']['local_model_dir']
    image_size = config['data']['image_size']

    pl.seed_everything(config['seed'])

    # ================= 准备数据 =================
    print(f"正在加载训练集: {TRAIN_DIR}")
    train_dataset = Unrealego3DPoseDataset(data_root=TRAIN_DIR, img_size=image_size)

    print(f"正在加载验证集: {VAL_DIR}")
    val_dataset = Unrealego3DPoseDataset(data_root=VAL_DIR, img_size=image_size)

    print(f"正在加载测试集: {TEST_DIR}")
    test_dataset = Unrealego3DPoseDataset(data_root=TEST_DIR, img_size=image_size)

    # 创建 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,  # 训练集需要打乱
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False, # 验证集不需要打乱
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False, # 测试集不需要打乱
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    print(f"数据加载完成 -> 训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}, 测试集: {len(test_dataset)}")

    # ================= 1. 初始化模型 =================
    system = PoseLightningModule(lr=LEARNING_RATE, local_model_dir=local_model_dir)

    # ================= 2. 手动加载预训练权重 (关键修改) =================
    # 目的：加载 ViT 和 2D Decoder 的权重，忽略新加的 fusion 和 3d decoder
    ckpt_path = "checkpoints/pose2d.ckpt"
    if os.path.exists(ckpt_path):
        print(f"正在加载预训练权重: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        
        # 加载 state_dict，使用 strict=False 来忽略不匹配的键 (即 fusion_block 等)
        keys = system.load_state_dict(checkpoint['state_dict'], strict=False)
        
        print(f"成功加载部分权重")
        print(f"丢失的键 (这是正常的，对应新加的模块): {keys.missing_keys}")
        print(f"多余的键: {keys.unexpected_keys}")
    else:
        print(f"警告: 未找到 {ckpt_path}，将使用随机初始化开始训练！")

    # ================= 配置 Trainer =================
    checkpoint_callback = ModelCheckpoint(
        dirpath='checkpoints',
        filename='pose-{epoch:02d}-{val_loss:.4f}',
        save_top_k=1,
        monitor='val_loss',
        mode='min'
    )

    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        patience=10,
        mode='min'
    )

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="auto",
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        log_every_n_steps=10
    )

    
    
    
    # ================= 开始训练 =================
    # 传入 train 和 val 加载器
    # trainer.fit(model=system, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path="checkpoints/pose-epoch=49-val_loss=167.0163.ckpt" )
    trainer.fit(model=system, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # ================= 开始测试 =================
    # 训练结束后，自动加载表现最好的 checkpoint 进行测试
    # print("\n开始在 Test 集上评估最佳模型...")
    # trainer.test(model=system, dataloaders=test_loader, ckpt_path="best")

if __name__ == "__main__":
    main()