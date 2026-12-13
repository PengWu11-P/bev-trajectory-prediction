"""
对照实验：只用车辆状态 (速度, 加速度, 转向角速度) 的 MLP，不看 BEV 图。
除了输入不同，其余全部与 train_road.py 相同：
  同样的残差形式（恒速 + 修正量）、同样的 k-means 锚点、同样的损失（道路权重固定为 0）、
  同样的优化器 / 学习率 / batch / 轮数 / 状态截断、同样以 train_val 的 minADE 选最佳轮次。
这样 "BEV + 状态" 与 "只有状态" 的差距，就是 BEV 场景信息的贡献。

在项目根目录（traj-prediction/）下运行：
    python src/train_state_only.py --modes 1 --seed 0
    python src/train_state_only.py --modes 5 --seed 0
checkpoint 存为 checkpoints/SO{M}_s{seed}.pt
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_road as tr   # 复用 train_road.py 里的数据读取、损失、评估函数

tr.ROAD_WEIGHT = 0.0      # 对照实验不加道路损失（无论 train_road.py 里当前写的是多少）
STEPS = tr.STEPS


class StateHead(nn.Module):
    """与 train_road.Head 结构相同，只是输入从 512+3 维变成 3 维。
    forward 仍然接收 feat 参数（但不使用），这样可以直接复用 tr.predict()。"""

    def __init__(self, num_modes, anchors=None):
        super().__init__()
        self.M = num_modes
        n_out = num_modes * STEPS * 2 + (num_modes if num_modes > 1 else 0)
        self.net = nn.Sequential(nn.Linear(3, 256), nn.ReLU(), nn.Linear(256, n_out))
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        if anchors is not None:
            with torch.no_grad():
                last.bias[: self.M * STEPS * 2] = anchors.flatten()

    def forward(self, feat, state):
        out = self.net(state)
        k = self.M * STEPS * 2
        traj = out[:, :k].view(-1, self.M, STEPS, 2) + tr.constant_velocity(state)[:, None]
        logits = out[:, k:] if self.M > 1 else torch.zeros(len(out), 1, device=out.device)
        return traj, logits


def group_report(pred, futures, title):
    """按真实终点是否超出前方 40 米（BEV 视野）分组。"""
    fde, ade, maxd, prob, off = pred
    leaves = (futures[:, -1, 1] > 40).cpu()
    rows = torch.arange(len(fde))
    top1 = fde[rows, prob.argmax(1)]
    print(f'  {title}')
    for name, mask in [('终点在视野内', ~leaves), ('终点超出 40 m', leaves), ('全部', torch.ones_like(leaves))]:
        print(f'    {name:10s} n={int(mask.sum()):5d} | Top-1 FDE {top1[mask].mean():6.2f} | '
              f'minFDE {fde.min(1).values[mask].mean():6.2f} | '
              f'MR {(maxd.min(1).values[mask] > 2).float().mean():.3f}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--modes', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=tr.EPOCHS)
    args = p.parse_args()

    run = f'SO{args.modes}_s{args.seed}'
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = tr.get_device()
    print(f'run: {run} | 只用状态 | M = {args.modes} | seed = {args.seed} | device: {device}', flush=True)

    trn = tr.load_split(tr.TRAIN_SPLIT, device)
    va = tr.load_split(tr.VAL_SPLIT, device)
    _, tr_s, tr_y, tr_d = trn

    anchors = None
    if args.modes > 1:
        anchors = tr.kmeans_anchors((tr_y - tr.constant_velocity(tr_s)).cpu().numpy(),
                                    args.modes, seed=args.seed)
    model = StateHead(args.modes, anchors).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tr.LR)

    os.makedirs('checkpoints', exist_ok=True)
    ckpt = f'checkpoints/{run}.pt'
    best, best_epoch = float('inf'), 0
    dummy = torch.zeros(1, device=device)   # 占位的 feat 参数，模型不会用到

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr_y))
        total = 0.0
        for i in range(0, len(perm), tr.BATCH_SIZE):
            idx = np.sort(perm[i:i + tr.BATCH_SIZE])
            traj, logits = model(dummy, tr_s[idx])
            loss, _ = tr.total_loss(traj, logits, tr_y[idx], None)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)

        m = tr.metrics(tr.predict(model, va, device))
        print(f'epoch {epoch:2d} | loss {total / len(perm):5.2f} | train_val minADE {m["minade"]:.2f} '
              f'minFDE {m["minfde"]:.2f} MR {m["miss"]:.3f} | Top-1 FDE {m["top1_fde"]:.2f}', flush=True)
        if m['minade'] < best:
            best, best_epoch = m['minade'], epoch
            torch.save(model.state_dict(), ckpt)

    model.load_state_dict(torch.load(ckpt, map_location=device))
    te = tr.load_split(tr.TEST_SPLIT, device)
    pred = tr.predict(model, te, device)
    m = tr.metrics(pred)
    print(f'\n最终成绩（val，第 {best_epoch} 轮，只用状态，M = {args.modes}，seed = {args.seed}）')
    print(f'  minADE {m["minade"]:.2f} | minFDE {m["minfde"]:.2f} | MR {m["miss"]:.3f} | '
          f'Top-1 FDE {m["top1_fde"]:.2f} | 越界率 {m["offroad_all"]:.3f}')
    group_report(pred, te[2], '分组：')


if __name__ == '__main__':
    main()
