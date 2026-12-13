"""Train one or more trajectory modes on cached image embeddings."""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Cached-feature ablation settings.
RUN_NAME = 'M1_cached'
NUM_MODES = 1           # Number of candidate trajectories.
LR = 1e-3
EPOCHS = 15
BATCH_SIZE = 16
SEED = 0
# -------------------------------------------------------

FEAT_DIR = 'data/features_full'
DATA_DIR = 'data/processed_full'
TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT = 'train', 'train_val', 'val'
STEPS = 12
T = torch.arange(1, STEPS + 1) * 0.5          # Half-second prediction steps through six seconds.


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_split(split, device):
    feats = torch.from_numpy(np.load(f'{FEAT_DIR}/{split}_feats.npy'))
    states = torch.from_numpy(np.load(f'{DATA_DIR}/{split}_states.npy'))
    futures = torch.from_numpy(np.load(f'{DATA_DIR}/{split}_futures.npy'))
    assert len(feats) == len(states) == len(futures), f'{split}: feature and target counts differ'
    return feats.to(device), states.to(device), futures.to(device)


def constant_velocity(states):
    """Project constant speed along the forward y axis. Output shape is (B, 12, 2)."""
    cv = torch.zeros(len(states), STEPS, 2, device=states.device)
    cv[:, :, 1] = states[:, :1] * T.to(states.device)
    return cv


def kmeans_anchors(residuals, k, iters=30, seed=0):
    """Cluster training residuals relative to constant velocity to initialize the modes."""
    rng = np.random.default_rng(seed)
    x = residuals.reshape(len(residuals), -1)
    centers = x[rng.choice(len(x), k, replace=False)]
    for _ in range(iters):
        labels = ((x[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (labels == j).any():
                centers[j] = x[labels == j].mean(0)
    return torch.from_numpy(centers.reshape(k, STEPS, 2).astype(np.float32))


class Head(nn.Module):
    """Map visual and motion features to trajectory corrections and mode logits."""

    def __init__(self, num_modes, anchors=None):
        super().__init__()
        self.M = num_modes
        n_out = num_modes * STEPS * 2 + (num_modes if num_modes > 1 else 0)
        self.net = nn.Sequential(nn.Linear(512 + 3, 256), nn.ReLU(), nn.Linear(256, n_out))
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        if anchors is not None:
            # Initialize each trajectory bias with a different residual cluster center.
            with torch.no_grad():
                last.bias[: self.M * STEPS * 2] = anchors.flatten()

    def forward(self, feat, state):
        out = self.net(torch.cat([feat, state], dim=1))
        k = self.M * STEPS * 2
        traj = out[:, :k].view(-1, self.M, STEPS, 2) + constant_velocity(state)[:, None]
        if self.M > 1:
            logits = out[:, k:]
        else:
            logits = torch.zeros(len(out), 1, device=out.device)
        return traj, logits            # (B, M, 12, 2), (B, M)


def mtp_loss(traj, logits, gt):
    """Regress the nearest path and supervise the score of the winning mode."""
    ade = torch.linalg.norm(traj - gt[:, None], dim=-1).mean(-1)     # (B, M)
    best = ade.argmin(1)                                              # Minimum ADE per example.
    reg = ade[torch.arange(len(gt)), best].mean()
    if traj.shape[1] == 1:
        return reg
    return reg + F.cross_entropy(logits, best)


@torch.no_grad()
def evaluate(model, feats, states, futures, batch=1024):
    model.eval()
    out = {k: [] for k in ['ade1', 'fde1', 'minade', 'minfde', 'miss']}
    for i in range(0, len(feats), batch):
        traj, logits = model(feats[i:i + batch], states[i:i + batch])
        gt = futures[i:i + batch]
        d = torch.linalg.norm(traj - gt[:, None], dim=-1)            # (B, M, 12)
        ade, fde = d.mean(-1), d[..., -1]                             # (B, M)
        idx, top = torch.arange(len(gt)), logits.argmax(1)            # Most probable mode.
        out['ade1'].append(ade[idx, top])
        out['fde1'].append(fde[idx, top])
        out['minade'].append(ade.min(1).values)
        out['minfde'].append(fde.min(1).values)
        # A miss means every path exceeds 2 m at least once.
        out['miss'].append((d.max(-1).values.min(1).values > 2).float())
    return {k: torch.cat(v).mean().item() for k, v in out.items()}


def main():
    torch.manual_seed(SEED)
    device = get_device()
    print(f'run: {RUN_NAME} | M = {NUM_MODES} | device: {device}', flush=True)

    tr_f, tr_s, tr_y = load_split(TRAIN_SPLIT, device)
    va_f, va_s, va_y = load_split(VAL_SPLIT, device)

    anchors = None
    if NUM_MODES > 1:
        residuals = (tr_y - constant_velocity(tr_s)).cpu().numpy()
        anchors = kmeans_anchors(residuals, NUM_MODES, seed=SEED)

    model = Head(NUM_MODES, anchors).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    os.makedirs('checkpoints', exist_ok=True)
    ckpt = f'checkpoints/{RUN_NAME}.pt'
    best, best_epoch = float('inf'), 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(tr_f), device=device)
        total = 0.0
        for i in range(0, len(perm), BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            traj, logits = model(tr_f[b], tr_s[b])
            loss = mtp_loss(traj, logits, tr_y[b])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(b)

        m = evaluate(model, va_f, va_s, va_y)
        print(f'epoch {epoch:2d} | train loss {total / len(perm):5.2f} | train_val '
              f'ADE {m["ade1"]:.2f} FDE {m["fde1"]:.2f} | '
              f'minADE {m["minade"]:.2f} minFDE {m["minfde"]:.2f} | miss {m["miss"]:.2f}', flush=True)
        if m['minade'] < best:
            best, best_epoch = m['minade'], epoch
            torch.save(model.state_dict(), ckpt)
            print('  -> saved best model', flush=True)

    model.load_state_dict(torch.load(ckpt, map_location=device))
    te_f, te_s, te_y = load_split(TEST_SPLIT, device)
    m = evaluate(model, te_f, te_s, te_y)
    print(f'Validation (best epoch {best_epoch}, M = {NUM_MODES})', flush=True)
    print(f'  Top-1 ADE {m["ade1"]:.2f} m | FDE {m["fde1"]:.2f} m', flush=True)
    print(f'  {NUM_MODES} modes, best of set: minADE {m["minade"]:.2f} m | minFDE {m["minfde"]:.2f} m | '
          f'Miss Rate {m["miss"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
