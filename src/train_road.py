"""Train the BEV residual head with optional road loss and score adjustment."""
from copy import deepcopy
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Training defaults. The CLI selects modes, weight and seed.
RUN_NAME = 'R1_w0_s0'
NUM_MODES = 1
ROAD_WEIGHT = 0      # Road loss multiplier.
ROAD_TOL = 0.5          # Tolerance in meters shared with ROR.
LR = 1e-3
EPOCHS = 20
BATCH_SIZE = 16
SEED = 0
ACC_LIMIT = 8.0
YAW_LIMIT = 1.0
LAMBDAS = [0.0, 0.5, 1.0, 2.0, 5.0]     # Candidate penalties for validation.
# -------------------------------------------------------

FEAT_DIR = 'data/features_full'
DATA_DIR = 'data/processed_full'
DIST_DIR = 'data/distance_full'
TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT = 'train', 'train_val', 'val'
STEPS = 12
T = torch.arange(1, STEPS + 1) * 0.5
SIZE, ROW0, COL0, PIXEL = 250, 200, 125, 0.2     # Raster size, origin and resolution in meters per pixel.


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_split(split, device):
    feats = torch.from_numpy(np.load(f'{FEAT_DIR}/{split}_feats.npy')).to(device)
    states = torch.from_numpy(np.load(f'{DATA_DIR}/{split}_states.npy'))
    states[:, 1].clamp_(-ACC_LIMIT, ACC_LIMIT)
    states[:, 2].clamp_(-YAW_LIMIT, YAW_LIMIT)
    futures = torch.from_numpy(np.load(f'{DATA_DIR}/{split}_futures.npy')).to(device)
    dist = np.load(f'{DIST_DIR}/{split}_dist.npy', mmap_mode='r')     # Read only the current batch.
    assert len(feats) == len(states) == len(futures) == len(dist), f'{split}: mismatched cache lengths'
    return feats, states.to(device), futures, dist


def get_dist(dist, idx, device):
    idx = np.sort(np.asarray(idx))
    return torch.from_numpy(np.asarray(dist[idx], dtype=np.float32)).to(device), idx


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


class Head(nn.Module):
    """Residual trajectory and classification head for cached visual features."""

    def __init__(self, num_modes, anchors=None, *, feature_dim=512):
        super().__init__()
        self.M = num_modes
        self.feature_dim = feature_dim
        n_out = num_modes * STEPS * 2 + (num_modes if num_modes > 1 else 0)
        self.net = nn.Sequential(nn.Linear(feature_dim + 3, 256), nn.ReLU(), nn.Linear(256, n_out))
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        if anchors is not None:
            with torch.no_grad():
                last.bias[: self.M * STEPS * 2] = anchors.flatten()

    def forward(self, feat, state):
        inputs = torch.cat([feat, state], dim=1) if self.feature_dim else state
        out = self.net(inputs)
        k = self.M * STEPS * 2
        traj = out[:, :k].view(-1, self.M, STEPS, 2) + constant_velocity(state)[:, None]
        logits = out[:, k:] if self.M > 1 else torch.zeros(len(out), 1, device=out.device)
        return traj, logits


def sample_distance(traj, dist, mode):
    """Sample the road field in meters. Bilinear interpolation supplies training gradients."""
    B, M = traj.shape[:2]
    col = COL0 + traj[..., 0] / PIXEL
    row = ROW0 - traj[..., 1] / PIXEL
    grid = torch.stack([col / (SIZE - 1) * 2 - 1, row / (SIZE - 1) * 2 - 1], dim=-1)
    d = F.grid_sample(dist[:, None], grid.view(B, M * STEPS, 1, 2), mode=mode,
                      padding_mode='zeros', align_corners=True)
    return d.view(B, M, STEPS)


def total_loss(traj, logits, gt, dist, road_weight=0.0):
    ade = torch.linalg.norm(traj - gt[:, None], dim=-1).mean(-1)
    best = ade.argmin(1)
    loss = ade[torch.arange(len(gt)), best].mean()
    if traj.shape[1] > 1:
        loss = loss + F.cross_entropy(logits, best)
    road = torch.zeros((), device=gt.device)
    if road_weight > 0:
        # Penalize every mode, including non-winners.
        road = F.relu(sample_distance(traj, dist, 'bilinear') - ROAD_TOL).mean()
        loss = loss + road_weight * road
    return loss, road


@torch.no_grad()
def predict(model, data, device, batch=512):
    """Return FDE, ADE, peak error, probability and peak road distance per candidate."""
    feats, states, futures, dist = data
    model.eval()
    fde, maxd, ade, prob, off = [], [], [], [], []
    for i in range(0, len(futures), batch):
        idx = np.arange(i, min(i + batch, len(futures)))
        d_field, _ = get_dist(dist, idx, device)
        traj, logits = model(feats[idx], states[idx])
        gt = futures[idx]
        d = torch.linalg.norm(traj - gt[:, None], dim=-1)                       # (B, M, 12)
        fde.append(d[..., -1]); ade.append(d.mean(-1)); maxd.append(d.max(-1).values)
        prob.append(torch.softmax(logits, 1))
        off.append(sample_distance(traj, d_field, 'nearest').max(-1).values)    # (B, M)
    return [torch.cat(x).cpu() for x in (fde, ade, maxd, prob, off)]


def metrics(pred, lam=0.0):
    fde, ade, maxd, prob, off = pred
    rows = torch.arange(len(fde))
    top = (prob * torch.exp(-lam * off)).argmax(1)
    return {
        'minade': ade.min(1).values.mean().item(),
        'minfde': fde.min(1).values.mean().item(),
        'miss': (maxd.min(1).values > 2).float().mean().item(),
        'top1_fde': fde[rows, top].mean().item(),
        'offroad_all': (off > ROAD_TOL).float().mean().item(),
        'offroad_top1': (off[rows, top] > ROAD_TOL).float().mean().item(),
    }


def save_best(model, best_state, ckpt):
    """Publish the best weights only after the training loop finishes."""
    # Keep a prior completed run intact if training stops early.
    if best_state is None:
        raise RuntimeError("No valid checkpoint. Check epoch count and validation loss.")
    model.load_state_dict(best_state)
    temporary = f"{ckpt}.{os.getpid()}.tmp"
    torch.save(best_state, temporary)
    os.replace(temporary, ckpt)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = get_device()
    print(f'run: {RUN_NAME} | M = {NUM_MODES} | road weight = {ROAD_WEIGHT} | device: {device}', flush=True)

    tr = load_split(TRAIN_SPLIT, device)
    va = load_split(VAL_SPLIT, device)
    tr_f, tr_s, tr_y, tr_d = tr

    anchors = None
    if NUM_MODES > 1:
        anchors = kmeans_anchors((tr_y - constant_velocity(tr_s)).cpu().numpy(), NUM_MODES, seed=SEED)
    model = Head(NUM_MODES, anchors).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    os.makedirs('checkpoints', exist_ok=True)
    ckpt = f'checkpoints/{RUN_NAME}.pt'
    best, best_epoch = float('inf'), 0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = np.random.permutation(len(tr_y))
        total, total_road = 0.0, 0.0
        for i in range(0, len(perm), BATCH_SIZE):
            idx = np.sort(perm[i:i + BATCH_SIZE])
            d_field = None
            if ROAD_WEIGHT > 0:
                d_field, idx = get_dist(tr_d, idx, device)
            traj, logits = model(tr_f[idx], tr_s[idx])
            loss, road = total_loss(traj, logits, tr_y[idx], d_field, ROAD_WEIGHT)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
            total_road += road.item() * len(idx)

        m = metrics(predict(model, va, device))
        print(f'epoch {epoch:2d} | loss {total / len(perm):5.2f} (road {total_road / len(perm):.3f}) | '
              f'train_val minADE {m["minade"]:.2f} minFDE {m["minfde"]:.2f} miss {m["miss"]:.2f} | '
              f'Top-1 FDE {m["top1_fde"]:.2f} | ROR {m["offroad_all"]:.3f}', flush=True)
        if m['minade'] < best:
            best, best_epoch = m['minade'], epoch
            best_state = deepcopy(model.state_dict())
            print('  -> updated best validation state', flush=True)

    save_best(model, best_state, ckpt)

    # Select lambda on train_val by top-1 FDE before evaluating val.
    va_pred = predict(model, va, device)
    best_lam = min(LAMBDAS, key=lambda l: metrics(va_pred, l)['top1_fde'])
    te_pred = predict(model, load_split(TEST_SPLIT, device), device)
    m0, m1 = metrics(te_pred, 0.0), metrics(te_pred, best_lam)

    print(f'\nValidation (best epoch {best_epoch}, M = {NUM_MODES}, road weight {ROAD_WEIGHT})', flush=True)
    print(f'  minADE {m0["minade"]:.2f} m | minFDE {m0["minfde"]:.2f} m | Miss Rate {m0["miss"]:.2f} | '
          f'ROR (all modes) {m0["offroad_all"]:.3f}', flush=True)
    print(f'  Original scores: Top-1 FDE {m0["top1_fde"]:.2f} m | Top-1 ROR {m0["offroad_top1"]:.3f}', flush=True)
    print(f'  Reranked (train_val lambda = {best_lam}): Top-1 FDE {m1["top1_fde"]:.2f} m | '
          f'Top-1 ROR {m1["offroad_top1"]:.3f}', flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Train the BEV residual head on cached features.")
    parser.add_argument("--modes", type=int, choices=[1, 5, 10], default=1)
    parser.add_argument("--weight", type=int, choices=[0, 1, 5, 10], default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    NUM_MODES, ROAD_WEIGHT, SEED = args.modes, args.weight, args.seed
    suffix = "" if NUM_MODES == 5 and SEED == 0 else f"_s{SEED}"
    RUN_NAME = f"R{NUM_MODES}_w{ROAD_WEIGHT}{suffix}"
    main()
