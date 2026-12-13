"""
在缓存的特征上训练 head。NUM_MODES = 1 为单轨迹，NUM_MODES > 1 为多轨迹（MTP）。

在项目根目录（traj-prediction/）下运行：
    python src/train_cached.py
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- 实验设置：每次只改这里 ----------------
RUN_NAME = 'M1_cached'
NUM_MODES = 1           # 输出几条轨迹
LR = 1e-3
EPOCHS = 15
BATCH_SIZE = 16
SEED = 0
# -------------------------------------------------------

FEAT_DIR = 'data/features_full'
DATA_DIR = 'data/processed_full'
TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT = 'train', 'train_val', 'val'
STEPS = 12
T = torch.arange(1, STEPS + 1) * 0.5          # 0.5, 1.0, ..., 6.0 秒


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
    assert len(feats) == len(states) == len(futures), f'{split}: 特征和标签数量不一致'
    return feats.to(device), states.to(device), futures.to(device)


def constant_velocity(states):
    """恒速轨迹：速度 × 时间，沿车头（y 轴）直行。返回 (B, 12, 2)。"""
    cv = torch.zeros(len(states), STEPS, 2, device=states.device)
    cv[:, :, 1] = states[:, :1] * T.to(states.device)
    return cv


def kmeans_anchors(residuals, k, iters=30, seed=0):
    """把训练集的"修正量"（真实轨迹 − 恒速轨迹）聚成 k 类，每类中心作为一条轨迹的起点。"""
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
    """拼接 512 个图片特征和 3 个车辆状态 → 隐藏层 256 → M 条轨迹的修正量 + M 个概率得分。"""

    def __init__(self, num_modes, anchors=None):
        super().__init__()
        self.M = num_modes
        n_out = num_modes * STEPS * 2 + (num_modes if num_modes > 1 else 0)
        self.net = nn.Sequential(nn.Linear(512 + 3, 256), nn.ReLU(), nn.Linear(256, n_out))
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        if anchors is not None:
            # 每条轨迹从不同的聚类中心出发，避免 M 条轨迹一开始完全相同、永远学成一样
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
    """只让离真实轨迹最近的那条去学习这个答案；同时训练概率去预测"哪条最近"。"""
    ade = torch.linalg.norm(traj - gt[:, None], dim=-1).mean(-1)     # (B, M)
    best = ade.argmin(1)                                              # 每个样本最近的那条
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
        idx, top = torch.arange(len(gt)), logits.argmax(1)            # 概率最高的那条
        out['ade1'].append(ade[idx, top])
        out['fde1'].append(fde[idx, top])
        out['minade'].append(ade.min(1).values)
        out['minfde'].append(fde.min(1).values)
        # 漏检：M 条轨迹中，没有一条在所有 12 个点上都偏差不超过 2 米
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
    print(f'最终成绩（val，第 {best_epoch} 轮，M = {NUM_MODES}）', flush=True)
    print(f'  最高概率那条：ADE {m["ade1"]:.2f} m | FDE {m["fde1"]:.2f} m', flush=True)
    print(f'  {NUM_MODES} 条取最好：minADE {m["minade"]:.2f} m | minFDE {m["minfde"]:.2f} m | '
          f'Miss Rate {m["miss"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
