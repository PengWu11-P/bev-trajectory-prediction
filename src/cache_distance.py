"""Build half-precision road distance fields in meters from RGB rasters."""
import os
import time
import numpy as np
from scipy.ndimage import distance_transform_edt

DATA_DIR = 'data/processed_full'
OUT_DIR = 'data/distance_full'
SPLITS = ['train', 'train_val', 'val']
PIXEL = 0.2     # Meters per pixel.


def drivable_mask(img):
    """Treat dark background and blue walkways as non-drivable."""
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
                print(f'{split}: {i + 1}/{len(imgs)}  elapsed {(time.time() - start) / 60:.1f} min', flush=True)
        out.flush()
        print(f'{split}: done {out.shape}, elapsed {(time.time() - start) / 60:.1f} min', flush=True)
        del out


if __name__ == '__main__':
    main()
