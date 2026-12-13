"""Compress spatial features with a 1x1 convolution before predicting residual paths."""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Spatial ablation settings.
RUN_NAME = 'S5'
NUM_MODES = 5
REDUCED_CHANNELS = 8       # Output channels of the pointwise convolution.
NORMALIZE_STATES = False    # Optionally standardize motion inputs.
LR = 1e-3
EPOCHS = 20
BATCH_SIZE = 16
SEED = 0
ACC_LIMIT = 8.0             # Clip acceleration outliers in m/s².
YAW_LIMIT = 1.0
DROPOUT = 0.3
WEIGHT_DECAY = 1e-4
# -------------------------------------------------------

FEAT_DIR = 'data/features_spatial'
DATA_DIR = 'data/processed_full'
TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT = 'train', 'train_val', 'val'
STEPS = 12
T = torch.arange(1, STEPS + 1) * 0.5


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_split(split):
    """Keep features memory-mapped and load motion states and targets into RAM."""
    feats = np.load(f'{FEAT_DIR}/{split}_spatial.npy', mmap_mode='r')
    states = torch.from_numpy(np.load(f'{DATA_DIR}/{split}_states.npy'))
    futures = torch.from_numpy(np.load(f'{DATA_DIR}/{split}_futures.npy'))
    assert len(feats) == len(states) == len(futures), f'{split}: feature and target counts differ'
    states[:, 1].clamp_(-ACC_LIMIT, ACC_LIMIT)
    states[:, 2].clamp_(-YAW_LIMIT, YAW_LIMIT)
    return feats, states, futures


def get_batch(feats, states, futures, idx, device):
    idx = np.sort(np.asarray(idx))             # Read memory-mapped rows in order.
    f = torch.from_numpy(np.asarray(feats[idx], dtype=np.float32)).to(device)
    return f, states[idx].to(device), futures[idx].to(device)


def constant_velocity(states):
    cv = torch.zeros(len(states), STEPS, 2, device=states.device)
    cv[:, :, 1] = states[:, :1] * T.to(states.device)
    return cv


def kmeans_anchors(residuals, k, iters=30, seed=0):
    rng = np.random.default_rng(seed)
    x = residuals.reshape(len(residuals), -1)
    centers = x[rng.choice(len(x), k, replace=False)]
    for _ in range(iters):
        labels = ((x[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (labels == j).any():
                centers[j] = x[labels == j].mean(0)
    return torch.from_numpy(centers.reshape(k, STEPS, 2).astype(np.float32))


class SpatialHead(nn.Module):
    """Flatten the compressed feature map and append the three motion inputs."""

    def __init__(self, num_modes, anchors=None, state_mean=None, state_std=None):
        super().__init__()
        self.M = num_modes
        C = REDUCED_CHANNELS
        self.reduce = nn.Sequential(nn.Conv2d(512, C, kernel_size=1), nn.ReLU())
        n_out = num_modes * STEPS * 2 + (num_modes if num_modes > 1 else 0)
        self.net = nn.Sequential(nn.Linear(C * 8 * 8 + 3, 256), nn.ReLU(), nn.Dropout(DROPOUT),
                                 nn.Linear(256, n_out))
        # Restore normalization statistics with the model as non-trainable buffers.
        self.register_buffer('state_mean', state_mean if state_mean is not None else torch.zeros(3))
        self.register_buffer('state_std', state_std if state_std is not None else torch.ones(3))
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        if anchors is not None:
            with torch.no_grad():
                last.bias[: self.M * STEPS * 2] = anchors.flatten()

    def forward(self, feat, state):
        x = self.reduce(feat).flatten(1)                          # (B, 2048)
        s = (state - self.state_mean) / self.state_std           # Identity transformation when normalization is disabled.
        out = self.net(torch.cat([x, s], dim=1))
        k = self.M * STEPS * 2
        traj = out[:, :k].view(-1, self.M, STEPS, 2) + constant_velocity(state)[:, None]
        logits = out[:, k:] if self.M > 1 else torch.zeros(len(out), 1, device=out.device)
        return traj, logits


def mtp_loss(traj, logits, gt):
    ade = torch.linalg.norm(traj - gt[:, None], dim=-1).mean(-1)
    best = ade.argmin(1)
    reg = ade[torch.arange(len(gt)), best].mean()
    if traj.shape[1] == 1:
        return reg
    return reg + F.cross_entropy(logits, best)


@torch.no_grad()
def evaluate(model, feats, states, futures, device, batch=256):
    model.eval()
    out = {k: [] for k in ['ade1', 'fde1', 'minade', 'minfde', 'miss']}
    for i in range(0, len(futures), batch):
        idx = np.arange(i, min(i + batch, len(futures)))
        f, s, gt = get_batch(feats, states, futures, idx, device)
        traj, logits = model(f, s)
        d = torch.linalg.norm(traj - gt[:, None], dim=-1)
        ade, fde = d.mean(-1), d[..., -1]
        rows, top = torch.arange(len(gt)), logits.argmax(1)
        out['ade1'].append(ade[rows, top])
        out['fde1'].append(fde[rows, top])
        out['minade'].append(ade.min(1).values)
        out['minfde'].append(fde.min(1).values)
        out['miss'].append((d.max(-1).values.min(1).values > 2).float())
    return {k: torch.cat(v).mean().item() for k, v in out.items()}


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = get_device()
    print(f'run: {RUN_NAME} | M = {NUM_MODES} | C = {REDUCED_CHANNELS} | '
          f'normalize states: {NORMALIZE_STATES} | device: {device}', flush=True)

    tr = load_split(TRAIN_SPLIT)
    va = load_split(VAL_SPLIT)
    tr_s, tr_y = tr[1], tr[2]

    anchors = None
    if NUM_MODES > 1:
        anchors = kmeans_anchors((tr_y - constant_velocity(tr_s)).numpy(), NUM_MODES, seed=SEED)
    mean = std = None
    if NORMALIZE_STATES:
        mean, std = tr_s.mean(0), tr_s.std(0) + 1e-6

    model = SpatialHead(NUM_MODES, anchors, mean, std).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f'Trainable parameters: {n_param:,}', flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    os.makedirs('checkpoints', exist_ok=True)
    ckpt = f'checkpoints/{RUN_NAME}.pt'
    best, best_epoch = float('inf'), 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = np.random.permutation(len(tr_y))
        total = 0.0
        for i in range(0, len(perm), BATCH_SIZE):
            f, s, y = get_batch(*tr, perm[i:i + BATCH_SIZE], device)
            traj, logits = model(f, s)
            loss = mtp_loss(traj, logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)

        m = evaluate(model, *va, device)
        print(f'epoch {epoch:2d} | train loss {total / len(perm):5.2f} | train_val '
              f'ADE {m["ade1"]:.2f} FDE {m["fde1"]:.2f} | '
              f'minADE {m["minade"]:.2f} minFDE {m["minfde"]:.2f} | miss {m["miss"]:.2f}', flush=True)
        if m['minade'] < best:
            best, best_epoch = m['minade'], epoch
            torch.save(model.state_dict(), ckpt)
            print('  -> saved best model', flush=True)

    model.load_state_dict(torch.load(ckpt, map_location=device))
    m = evaluate(model, *load_split(TEST_SPLIT), device)
    print(f'Validation (best epoch {best_epoch}, M = {NUM_MODES})', flush=True)
    print(f'  Top-1 ADE {m["ade1"]:.2f} m | FDE {m["fde1"]:.2f} m', flush=True)
    print(f'  {NUM_MODES} modes, best of set: minADE {m["minade"]:.2f} m | minFDE {m["minfde"]:.2f} m | '
          f'Miss Rate {m["miss"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
