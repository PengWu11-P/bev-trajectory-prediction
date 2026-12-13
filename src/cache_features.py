"""Cache frozen ImageNet ResNet18 features in prediction split order."""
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

    # Freeze batch normalization statistics during extraction.
    backbone = BEVNet().backbone.to(device).eval()

    for split in SPLITS:
        start = time.time()
        # Preserve the row order shared by states, images and targets.
        loader = DataLoader(BEVDataset(DATA_DIR, split), batch_size=BATCH_SIZE, shuffle=False)
        feats = []
        with torch.no_grad():
            for imgs, _, _ in loader:
                f = backbone(imgs.to(device)).flatten(1)      # (B, 512)
                feats.append(f.cpu().numpy().astype(np.float32))
        feats = np.concatenate(feats)
        np.save(os.path.join(OUT_DIR, f'{split}_feats.npy'), feats)
        print(f'{split}: {feats.shape}, elapsed {(time.time() - start) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
