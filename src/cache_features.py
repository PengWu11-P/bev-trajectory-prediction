"""
特征缓存：用冻结的 ResNet18 把每张 BEV 图压缩成 512 个特征，一次算好存到硬盘。
之后训练只需要读特征、跑 head，速度快几十倍。

在项目根目录（traj-prediction/）下运行：
    python src/cache_features.py
"""
import os
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import BEVDataset
from models import BEVNet

DATA_DIR = 'data/processed_full'
OUT_DIR = 'data/features_full'
SPLITS = ['train', 'train_val', 'val']
BATCH_SIZE = 64


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def main():
    device = get_device()
    os.makedirs(OUT_DIR, exist_ok=True)

    # 和训练时完全相同的 backbone：ImageNet 预训练权重，考试模式（BatchNorm 不变）
    backbone = BEVNet().backbone.to(device).eval()

    for split in SPLITS:
        start = time.time()
        # shuffle=False：保证特征的顺序和 futures、states 文件一一对应
        loader = DataLoader(BEVDataset(DATA_DIR, split), batch_size=BATCH_SIZE, shuffle=False)
        feats = []
        with torch.no_grad():
            for imgs, _, _ in loader:
                f = backbone(imgs.to(device)).flatten(1)      # (B, 512)
                feats.append(f.cpu().numpy().astype(np.float32))
        feats = np.concatenate(feats)
        np.save(os.path.join(OUT_DIR, f'{split}_feats.npy'), feats)
        print(f'{split}: {feats.shape}，用时 {(time.time() - start) / 60:.1f} 分钟', flush=True)


if __name__ == '__main__':
    main()
