import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class BEVDataset(Dataset):
    def __init__(self, data_dir, split):
        self.images = np.load(f'{data_dir}/{split}_images.npy', mmap_mode='r')
        self.futures = np.load(f'{data_dir}/{split}_futures.npy')
        self.states = np.load(f'{data_dir}/{split}_states.npy')

    def __len__(self):
        return len(self.futures)

    def __getitem__(self, idx):
        img = np.array(self.images[idx], dtype=np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        img = torch.from_numpy(img).permute(2, 0, 1)

        state = torch.from_numpy(self.states[idx])
        future = torch.from_numpy(self.futures[idx])
        return img, state, future
