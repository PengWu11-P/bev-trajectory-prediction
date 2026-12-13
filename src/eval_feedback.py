"""Evaluate matched baselines, ranking, miss types and view coverage.

Run from the repository root. Pass section numbers (e.g. 1 3) or omit for all.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_road as tr
from train_state_only import StateHead

# Evaluation checkpoints.
# Label, checkpoint stem, model type and mode count.
PAIRS = [
    ('State, M=1, s0', 'SO1_s0', 'state', 1),
    ('BEV+state, M=1, s0', 'R1_w0_s0', 'cnn', 1),
    ('State, M=5, s0', 'SO5_s0', 'state', 5),
    ('BEV+state, M=5, s0', 'R5_w0', 'cnn', 5),
    ('State, M=5, s1', 'SO5_s1', 'state', 5),
    ('BEV+state, M=5, s1', 'R5_w0_s1', 'cnn', 5),
    ('State, M=5, s2', 'SO5_s2', 'state', 5),
    ('BEV+state, M=5, s2', 'R5_w0_s2', 'cnn', 5),
]
MODEL_10 = 'R10_w5_s0'     # Ten-mode road-aware model.
MODEL_5 = 'R5_w5'          # Five-mode road-aware model.
N_RANDOM = 20              # Draws for the random subset baseline.
# -----------------------------------------------------------------------

DEVICE = tr.get_device()
X_MIN, X_MAX, Y_MIN, Y_MAX = -25.0, 25.0, -10.0, 40.0     # Agent-frame raster limits in meters.


def load_model(name, kind, M):
    path = f'checkpoints/{name}.pt'
    if not os.path.exists(path):
        return None
    model = (tr.Head(M) if kind == 'cnn' else StateHead(M)).to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model


@torch.no_grad()
def get_trajs(model, data, batch=1024):
    feats, states = data[0], data[1]
    trajs, probs = [], []
    for i in range(0, len(states), batch):
        t, lg = model(feats[i:i + batch], states[i:i + batch])
        trajs.append(t.cpu()); probs.append(torch.softmax(lg, 1).cpu())
    return torch.cat(trajs), torch.cat(probs)


def subset(pred, sel):
    """Gather the same candidates from all five prediction arrays."""
    return [torch.gather(x, 1, sel) for x in pred]


def ranked_subset(pred, lam, k=5):
    """Use the same adjusted scores for both selection and top-1 evaluation."""
    scores = pred[3] * torch.exp(-lam * pred[4])
    keep = scores.argsort(1, descending=True)[:, :k]
    selected = subset(pred, keep)
    selected[3] = scores.gather(1, keep)
    return selected


def oracle_subset(pred, k=5):
    """Minimax selection preserves miss rate, but may discard ADE/FDE winners."""
    return subset(pred, pred[2].argsort(1)[:, :k])


def summarize(pred, top=None):
    """Select top-1 by score unless an explicit oracle index is supplied."""
    fde, ade, maxd, prob, off = pred
    rows = torch.arange(len(fde))
    top = prob.argmax(1) if top is None else top
    return {'minade': ade.min(1).values.mean().item(), 'minfde': fde.min(1).values.mean().item(),
            'mr': (maxd.min(1).values > 2).float().mean().item(), 'top1': fde[rows, top].mean().item(),
            'off': (off > tr.ROAD_TOL).float().mean().item(), 'miss_mask': maxd.min(1).values > 2}


def fmt(name, s):
    return (f'  {name:28s} minADE {s["minade"]:5.2f} | minFDE {s["minfde"]:5.2f} | '
            f'MR {s["mr"]:.3f} | Top-1 FDE {s["top1"]:5.2f} | ROR {s["off"]:.3f}')


# ------------------------------------------------------------------ [1]
def part1(te):
    print('\n[1] State vs BEV + state (val, w=0)')
    leaves = (te[2][:, -1, 1] > 40).cpu()
    print(f'  Final forward position <= 40 m: {(~leaves).sum()}, above 40 m: {leaves.sum()}')
    for name, ckpt, kind, M in PAIRS:
        model = load_model(ckpt, kind, M)
        if model is None:
            raise FileNotFoundError(f'checkpoints/{ckpt}.pt')
        pred = tr.predict(model, te, DEVICE)
        s = summarize(pred)
        fde, prob = pred[0], pred[3]
        top1 = fde[torch.arange(len(fde)), prob.argmax(1)]
        print(f'  {name:22s} ADE/minADE {s["minade"]:5.2f} | FDE/minFDE {s["minfde"]:5.2f} | '
              f'MR {s["mr"]:.3f} | Top-1 FDE {s["top1"]:5.2f} | '
              f'Top-1 FDE y <= 40 m {top1[~leaves].mean():5.2f} / y > 40 m {top1[leaves].mean():5.2f}')
    print('  See eval_summary.py for sample standard deviations.')


# ------------------------------------------------------------------ [2]
def part2(va, te):
    print(f'\n[2] Coverage vs ranking ({MODEL_10}, val)')
    model = load_model(MODEL_10, 'cnn', 10)
    if model is None:
        raise FileNotFoundError(MODEL_10)
    pred = tr.predict(model, te, DEVICE)
    prob = pred[3]
    N = len(prob)
    order = prob.argsort(1, descending=True)

    # Tune on train_val using the miss rate of the retained five.
    va_pred = tr.predict(model, va, DEVICE)
    lam = min(tr.LAMBDAS, key=lambda l: summarize(ranked_subset(va_pred, l))['mr'])

    res = {}
    res['All 10'] = summarize(pred)
    for k in (1, 3, 5):
        res[f'Top {k} by p'] = summarize(subset(pred, order[:, :k]))
    res[f"B' top 5 by p' (λ={lam})"] = summarize(ranked_subset(pred, lam))
    g = torch.Generator().manual_seed(0)
    rnd = [summarize(subset(pred, torch.rand(N, 10, generator=g).argsort(1)[:, :5]))
           for _ in range(N_RANDOM)]
    res[f'Random 5 ({N_RANDOM} draws)'] = {k: np.mean([r[k] for r in rnd]) for k in ('minade', 'minfde', 'mr', 'top1', 'off')}
    oracle = oracle_subset(pred)
    res['Oracle 5'] = summarize(oracle, top=oracle[0].argmin(1))
    for name, s in res.items():
        print(fmt(name, s))

    # Count misses that persist even when all ten modes are available.
    miss_b = res['Top 5 by p']['miss_mask']
    miss_a = res['All 10']['miss_mask']
    both = (miss_b & miss_a).sum().item()
    count = int(miss_b.sum())
    print(f'  Top-5 misses: {count}. All ten missed: {both}. Lost in selection: {count-both}.')
    if count:
        print(f'  Coverage: {both/count:.1%}, selection: {1-both/count:.1%}')

    fde = pred[0]
    best10 = fde.min(1).values.mean().item()
    print(f'  Top-1 FDE minus best-of-ten FDE: {res["All 10"]["top1"] - best10:.2f} m')


    m5 = load_model(MODEL_5, 'cnn', 5)
    if m5 is not None:
        p5 = tr.predict(m5, te, DEVICE)
        s5 = summarize(p5)
        hit = (p5[3].argmax(1) == p5[0].argmin(1)).float().mean().item()
        print(f'  {MODEL_5}: Top-1 FDE {s5["top1"]:.2f} vs minFDE {s5["minfde"]:.2f}, '
              f'probability winner matches FDE winner: {hit:.1%} (random 20%)')


# ------------------------------------------------------------------ [3]
def decompose(err, ref):
    """Resolve displacement error along and across a reference unit vector."""
    lon = (err * ref).sum(-1)
    lat = err[..., 0] * ref[..., 1] - err[..., 1] * ref[..., 0]
    return lon, lat


def part3(te):
    print(f'\n[3] Miss analysis ({MODEL_5}, val)')
    model = load_model(MODEL_5, 'cnn', 5)
    if model is None:
        raise FileNotFoundError(MODEL_5)
    traj, _ = get_trajs(model, te)
    gt = te[2].cpu()
    N = len(gt)
    d = torch.linalg.norm(traj - gt[:, None], dim=-1)                 # (N, M, 12)
    maxd = d.max(-1).values
    best = maxd.argmin(1)                                             # Minimize peak error for MR.
    rows = torch.arange(N)
    miss = maxd[rows, best] > 2
    b = traj[rows, best]                                              # (N, 12, 2)
    db = d[rows, best]                                                # (N, 12)
    k_star = db.argmax(1)                                             # Time of peak error.
    print(f'  Mode minimizing peak error, MR = {miss.float().mean():.3f}')

    end_ok = db[:, -1] <= 2
    print(f'  Misses ending within 2 m: {end_ok[miss].float().mean():.1%}')
    first = (db > 2).float().argmax(1)
    print('  First crossing of 2 m (seconds): ' + '  '.join(
        f'{s}s:{((first[miss] // 2) == s - 1).float().mean():.1%}' for s in range(1, 7)))
    print('  Peak error (seconds): ' + '  '.join(
        f'{s}s:{((k_star[miss] // 2) == s - 1).float().mean():.1%}' for s in range(1, 7)))

    e = (b - gt)[rows, k_star]                                        # Error vector at that time.
    # Initial heading is the positive y axis.
    lon_a, lat_a = e[:, 1], e[:, 0]
    # Compare against the local tangent, especially for turns.
    prev = torch.cat([torch.zeros(N, 1, 2), gt[:, :-1]], 1)
    tan = (gt - prev)[rows, k_star]
    nrm = torch.linalg.norm(tan, dim=-1, keepdim=True)
    tan = torch.where(nrm > 0.1, tan / nrm.clamp(min=1e-6), torch.tensor([0.0, 1.0]))
    lon_t, lat_t = decompose(e, tan)
    for title, lon, lat in [('Agent frame', lon_a, lat_a), ('Path tangent', lon_t, lat_t)]:
        lo, la = lon[miss].abs() > 2, lat[miss].abs() > 2
        print(f'  {title} at peak error (n={int(miss.sum())}): '
              f'Along only > 2 m {(lo & ~la).float().mean():.1%} | Across only > 2 m {(~lo & la).float().mean():.1%} | '
              f'Both > 2 m {(lo & la).float().mean():.1%} | Combined only {(~lo & ~la).float().mean():.1%} | '
              f'Along dominates {(lon[miss].abs() > lat[miss].abs()).float().mean():.1%}')

    # Compare total path lengths including displacement from the origin.
    def arc(x):
        return torch.linalg.norm(torch.diff(torch.cat([torch.zeros_like(x[..., :1, :]), x], -2), dim=-2), dim=-1).sum(-1)
    s_gt, s_c = arc(gt), arc(traj)
    gaps = s_c.sort(dim=1).values.diff(dim=1)
    print(f'  Adjacent path-length gaps: median {gaps.quantile(0.5):.2f} m, '
          f'fraction above 4 m {(gaps > 4).float().mean():.1%}')
    inside = (s_c.min(1).values <= s_gt) & (s_gt <= s_c.max(1).values)
    print(f'  True path length in range: {inside.float().mean():.1%}, MR {miss[inside].float().mean():.3f}')
    lo, la = lon_t.abs() > 2, lat_t.abs() > 2
    sel = inside & miss
    print(f'  In-range misses (n={int(sel.sum())}, path tangent): Along only {(lo & ~la)[sel].float().mean():.1%} | '
          f'Across only {(~lo & la)[sel].float().mean():.1%} | Both {(lo & la)[sel].float().mean():.1%} | '
          f'Combined only {(~lo & ~la)[sel].float().mean():.1%} | Endpoint OK, intermediate miss {end_ok[sel].float().mean():.1%}')


# ------------------------------------------------------------------ [4]
def part4(te):
    print(f'\n[4] Raster coverage ({MODEL_5}, val, x in [-25,25], y in [-10,40] m)')
    model = load_model(MODEL_5, 'cnn', 5)
    if model is None:
        raise FileNotFoundError(MODEL_5)
    traj, _ = get_trajs(model, te)
    gt = te[2].cpu()

    def outside(x):
        return (x[..., 0] < X_MIN) | (x[..., 0] > X_MAX) | (x[..., 1] < Y_MIN) | (x[..., 1] > Y_MAX)
    o_p, o_g = outside(traj), outside(gt)
    print(f'  Outside raster: {o_p.float().mean():.1%} of predicted points, {o_p.any(-1).float().mean():.1%} of candidates')
    print(f'  Outside raster: {o_g.float().mean():.1%} of true points, {o_g[:, -1].float().mean():.1%} of true endpoints')
    print('  ROR ignores out-of-view points. See eval_map_offroad.py for a polygon check.')
    pred = tr.predict(model, te, DEVICE)
    full = ~o_p.any(-1)
    off = pred[4] > tr.ROAD_TOL
    print(f'  ROR: all candidates {off.float().mean():.3f}, fully visible candidates {off[full].float().mean():.3f}')


def main():
    parts = [int(a) for a in sys.argv[1:]] or [1, 2, 3, 4]
    print(f'device: {DEVICE}')
    te = tr.load_split(tr.TEST_SPLIT, DEVICE)
    va = tr.load_split(tr.VAL_SPLIT, DEVICE) if 2 in parts else None
    if 1 in parts: part1(te)
    if 2 in parts: part2(va, te)
    if 3 in parts: part3(te)
    if 4 in parts: part4(te)


if __name__ == '__main__':
    main()
