"""
多轨迹预测 + 道路约束。
训练：原始 MTP 损失 + ROAD_WEIGHT x 道路越界损失（距离场）。ROAD_WEIGHT = 0 即为原模型。
评估：minADE / minFDE / Miss Rate / Top-1 FDE / 越界率；并在 train_val 上选择重新排序的 λ，
再到 val 上报告重新排序后的 Top-1 成绩。

在项目根目录（traj-prediction/）下运行：
    python src/train_road.py
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- 实验设置：每次只改这里 ----------------
RUN_NAME = 'R1_w0_s0'
NUM_MODES = 1
ROAD_WEIGHT = 0      # 道路损失的权重
ROAD_TOL = 0.5          # 离路面 0.5 米以内不罚（和越界率的容差一致）
LR = 1e-3
EPOCHS = 20
BATCH_SIZE = 16
SEED = 0
ACC_LIMIT = 8.0
YAW_LIMIT = 1.0
LAMBDAS = [0.0, 0.5, 1.0, 2.0, 5.0]     # 重新排序时尝试的 λ
# -------------------------------------------------------

FEAT_DIR = 'data/features_full'
DATA_DIR = 'data/processed_full'
DIST_DIR = 'data/distance_full'
TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT = 'train', 'train_val', 'val'
STEPS = 12
T = torch.arange(1, STEPS + 1) * 0.5
SIZE, ROW0, COL0, PIXEL = 250, 200, 125, 0.2     # BEV 图尺寸、目标车所在像素、每像素米数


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
    dist = np.load(f'{DIST_DIR}/{split}_dist.npy', mmap_mode='r')     # 太大，留在硬盘上
    assert len(feats) == len(states) == len(futures) == len(dist), f'{split}: 数量不一致'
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
    """与 train_cached.py 中的 Head 完全相同，保证对比公平。"""

    def __init__(self, num_modes, anchors=None):
        super().__init__()
        self.M = num_modes
        n_out = num_modes * STEPS * 2 + (num_modes if num_modes > 1 else 0)
        self.net = nn.Sequential(nn.Linear(512 + 3, 256), nn.ReLU(), nn.Linear(256, n_out))
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        if anchors is not None:
            with torch.no_grad():
                last.bias[: self.M * STEPS * 2] = anchors.flatten()

    def forward(self, feat, state):
        out = self.net(torch.cat([feat, state], dim=1))
        k = self.M * STEPS * 2
        traj = out[:, :k].view(-1, self.M, STEPS, 2) + constant_velocity(state)[:, None]
        logits = out[:, k:] if self.M > 1 else torch.zeros(len(out), 1, device=out.device)
        return traj, logits


def sample_distance(traj, dist, mode):
    """在距离场上查出每个预测点离路面多远（米）。视野外的点返回 0（没有地图信息，不罚）。
    mode='bilinear' 可求导，用于训练；mode='nearest' 与 notebook 中的越界率统计一致。"""
    B, M = traj.shape[:2]
    col = COL0 + traj[..., 0] / PIXEL
    row = ROW0 - traj[..., 1] / PIXEL
    grid = torch.stack([col / (SIZE - 1) * 2 - 1, row / (SIZE - 1) * 2 - 1], dim=-1)
    d = F.grid_sample(dist[:, None], grid.view(B, M * STEPS, 1, 2), mode=mode,
                      padding_mode='zeros', align_corners=True)
    return d.view(B, M, STEPS)


def total_loss(traj, logits, gt, dist):
    ade = torch.linalg.norm(traj - gt[:, None], dim=-1).mean(-1)
    best = ade.argmin(1)
    loss = ade[torch.arange(len(gt)), best].mean()
    if traj.shape[1] > 1:
        loss = loss + F.cross_entropy(logits, best)
    road = torch.zeros((), device=gt.device)
    if ROAD_WEIGHT > 0:
        # 对所有候选轨迹施加约束：离路面超过 ROAD_TOL 的部分按距离惩罚
        road = F.relu(sample_distance(traj, dist, 'bilinear') - ROAD_TOL).mean()
        loss = loss + ROAD_WEIGHT * road
    return loss, road


@torch.no_grad()
def predict(model, data, device, batch=512):
    """返回 (FDE, ADE 最大点距离, 概率, 每条候选的越界距离)，用于各种指标和重新排序。"""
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

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = np.random.permutation(len(tr_y))
        total, total_road = 0.0, 0.0
        for i in range(0, len(perm), BATCH_SIZE):
            d_field, idx = get_dist(tr_d, perm[i:i + BATCH_SIZE], device)
            traj, logits = model(tr_f[idx], tr_s[idx])
            loss, road = total_loss(traj, logits, tr_y[idx], d_field)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
            total_road += road.item() * len(idx)

        m = metrics(predict(model, va, device))
        print(f'epoch {epoch:2d} | loss {total / len(perm):5.2f} (road {total_road / len(perm):.3f}) | '
              f'train_val minADE {m["minade"]:.2f} minFDE {m["minfde"]:.2f} miss {m["miss"]:.2f} | '
              f'Top-1 FDE {m["top1_fde"]:.2f} | 越界率 {m["offroad_all"]:.3f}', flush=True)
        if m['minade'] < best:
            best, best_epoch = m['minade'], epoch
            torch.save(model.state_dict(), ckpt)
            print('  -> saved best model', flush=True)

    model.load_state_dict(torch.load(ckpt, map_location=device))

    # 在 train_val 上选重新排序的 λ（以 Top-1 FDE 为准），再到 val 上报告
    va_pred = predict(model, va, device)
    best_lam = min(LAMBDAS, key=lambda l: metrics(va_pred, l)['top1_fde'])
    te_pred = predict(model, load_split(TEST_SPLIT, device), device)
    m0, m1 = metrics(te_pred, 0.0), metrics(te_pred, best_lam)

    print(f'\n最终成绩（val，第 {best_epoch} 轮，M = {NUM_MODES}，道路权重 {ROAD_WEIGHT}）', flush=True)
    print(f'  minADE {m0["minade"]:.2f} m | minFDE {m0["minfde"]:.2f} m | Miss Rate {m0["miss"]:.2f} | '
          f'越界率（所有候选）{m0["offroad_all"]:.3f}', flush=True)
    print(f'  不重新排序：Top-1 FDE {m0["top1_fde"]:.2f} m | Top-1 越界率 {m0["offroad_top1"]:.3f}', flush=True)
    print(f'  重新排序（train_val 选出 λ = {best_lam}）：Top-1 FDE {m1["top1_fde"]:.2f} m | '
          f'Top-1 越界率 {m1["offroad_top1"]:.3f}', flush=True)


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
