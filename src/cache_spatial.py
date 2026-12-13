"""
空间特征缓存：保存全局平均池化"之前"的 layer4 输出（512 x 8 x 8），保留位置信息。
用 float16 边算边写入硬盘，不占满内存。训练集约 2.1 GB。

在项目根目录（traj-prediction/）下运行：
    python src/cache_spatial.py
"""
import os
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import BEVDataset
from models import BEVNet

DATA_DIR = 'data/processed_full'
OUT_DIR = 'data/features_spatial'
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

    # backbone 的最后一层是全局平均池化，[:-1] 把它去掉，输出 (B, 512, 8, 8)
    backbone = BEVNet().backbone[:-1].to(device).eval()

    for split in SPLITS:
        start = time.time()
        ds = BEVDataset(DATA_DIR, split)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
        out = None
        n = 0
        with torch.no_grad():
            for imgs, _, _ in loader:
                f = backbone(imgs.to(device)).cpu().numpy().astype(np.float16)
                if out is None:
                    out = np.lib.format.open_memmap(
                        os.path.join(OUT_DIR, f'{split}_spatial.npy'), mode='w+',
                        dtype=np.float16, shape=(len(ds),) + f.shape[1:])
                out[n:n + len(f)] = f
                n += len(f)
                if (n // BATCH_SIZE) % 100 == 0:
                    print(f'{split}: {n}/{len(ds)}  已用 {(time.time() - start) / 60:.1f} 分钟', flush=True)
        out.flush()
        print(f'{split}: {out.shape}，用时 {(time.time() - start) / 60:.1f} 分钟', flush=True)
        del out


if __name__ == '__main__':
    main()
