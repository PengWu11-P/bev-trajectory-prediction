"""
距离场缓存：从 BEV 图提取可行驶区域，计算每个像素离最近路面的距离（米），存成 float16。
路面上的像素距离为 0。训练集约 4 GB，三个划分合计约 6 GB。

在项目根目录（traj-prediction/）下运行：
    python src/cache_distance.py
"""
import os
import time
import numpy as np
from scipy.ndimage import distance_transform_edt

DATA_DIR = 'data/processed_full'
OUT_DIR = 'data/distance_full'
SPLITS = ['train', 'train_val', 'val']
PIXEL = 0.2     # 每个像素代表 0.2 米


def drivable_mask(img):
    """白色路面、灰色人行横道、画在路上的车道线和车辆都算可行驶；黑色和蓝色人行道不算。"""
    img = img.astype(np.int16)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    black = img.max(-1) < 40
    walkway = (b > 150) & (r < 80) & (g < 80)
    return ~(black | walkway)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for split in SPLITS:
        start = time.time()
        imgs = np.load(f'{DATA_DIR}/{split}_images.npy', mmap_mode='r')
        out = np.lib.format.open_memmap(f'{OUT_DIR}/{split}_dist.npy', mode='w+',
                                        dtype=np.float16, shape=imgs.shape[:3])
        for i in range(len(imgs)):
            out[i] = distance_transform_edt(~drivable_mask(imgs[i])) * PIXEL
            if (i + 1) % 2000 == 0:
                print(f'{split}: {i + 1}/{len(imgs)}  已用 {(time.time() - start) / 60:.1f} 分钟', flush=True)
        out.flush()
        print(f'{split}: 完成 {out.shape}，用时 {(time.time() - start) / 60:.1f} 分钟', flush=True)
        del out


if __name__ == '__main__':
    main()
