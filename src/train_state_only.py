"""Matched motion-only control. Uses the same targets, seeds and training schedule."""
import argparse
from copy import deepcopy
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_road as tr   # Use the same data, losses and metrics as the visual model.

STEPS = tr.STEPS


class StateHead(tr.Head):
    """Keep the shared head and residual prior, dropping only the visual input."""

    def __init__(self, num_modes, anchors=None):
        super().__init__(num_modes, anchors, feature_dim=0)


def group_report(pred, futures, title):
    """Split by final forward position. Lateral boundaries are not used here."""
    fde, ade, maxd, prob, off = pred
    leaves = (futures[:, -1, 1] > 40).cpu()
    rows = torch.arange(len(fde))
    top1 = fde[rows, prob.argmax(1)]
    print(f'  {title}')
    for name, mask in [('y <= 40 m', ~leaves), ('y > 40 m', leaves), ('all', torch.ones_like(leaves))]:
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
    print(f'run: {run} | state only | M = {args.modes} | seed = {args.seed} | device: {device}', flush=True)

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
    best_state = None
    dummy = torch.zeros(1, device=device)   # Unused image argument.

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
            best_state = deepcopy(model.state_dict())

    tr.save_best(model, best_state, ckpt)
    te = tr.load_split(tr.TEST_SPLIT, device)
    pred = tr.predict(model, te, device)
    m = tr.metrics(pred)
    print(f'\nValidation (best epoch {best_epoch}, state only, M = {args.modes}, seed = {args.seed})')
    print(f'  minADE {m["minade"]:.2f} | minFDE {m["minfde"]:.2f} | MR {m["miss"]:.3f} | '
          f'Top-1 FDE {m["top1_fde"]:.2f} | ROR {m["offroad_all"]:.3f}')
    group_report(pred, te[2], 'Forward distance groups')


if __name__ == '__main__':
    main()
