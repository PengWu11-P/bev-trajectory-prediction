"""Recompute report baselines, per-seed scores and sample standard deviations."""
import csv
import sys
from statistics import mean, stdev

import numpy as np
import torch

import train_road as tr
from eval_feedback import DEVICE, load_model


def baseline_scores(paths, truth):
    """Compute each best-of-K metric independently on [batch, modes, time, xy]."""
    errors = torch.linalg.vector_norm(paths - truth[:, None], dim=-1)
    return {
        'minade': errors.mean(-1).amin(1).mean().item(),
        'minfde': errors[:, :, -1].amin(1).mean().item(),
        'miss': (errors.amax(-1).amin(1) > 2).float().mean().item(),
    }


def baselines(test):
    states, truth = test[1].cpu(), test[2].cpu()
    cv = tr.constant_velocity(states)[:, None]
    yield 'stationary', baseline_scores(torch.zeros_like(cv), truth)
    yield 'constant_velocity', baseline_scores(cv, truth)
    # Fit anchors on training residuals only. The same set is used for every car.
    train = torch.from_numpy(np.load(f'{tr.DATA_DIR}/train_states.npy'))
    futures = torch.from_numpy(np.load(f'{tr.DATA_DIR}/train_futures.npy'))
    anchors = tr.kmeans_anchors((futures - tr.constant_velocity(train)).numpy(), 5)
    yield 'fixed_anchors', baseline_scores(cv + anchors[None], truth)


def configurations():
    yield 'state_1', 'state', 1, ['SO1_s0']
    yield 'bev_1', 'cnn', 1, ['R1_w0_s0']
    yield 'state_5', 'state', 5, [f'SO5_s{s}' for s in range(3)]
    for weight in (0, 5):
        base = f'R5_w{weight}'
        yield base, 'cnn', 5, [base, base + '_s1', base + '_s2']
    yield 'R5_w1', 'cnn', 5, ['R5_w1']
    yield 'R10_w5', 'cnn', 10, ['R10_w5_s0']


def evaluate(name, kind, modes, validation, test):
    model = load_model(name, kind, modes)
    if model is None:
        raise FileNotFoundError(f'checkpoints/{name}.pt')
    pred = tr.predict(model, test, DEVICE)
    scores = tr.metrics(pred)
    if kind == 'cnn' and modes > 1:
        # The top-1 objective differs from the top-five MR objective in eval_topk.
        tuning = tr.predict(model, validation, DEVICE)
        lam = min(tr.LAMBDAS, key=lambda l: tr.metrics(tuning, l)['top1_fde'])
        adjusted = tr.metrics(pred, lam)
        scores.update(lambda_top1=lam, adjusted_fde=adjusted['top1_fde'],
                      adjusted_ror=adjusted['offroad_top1'])
    return scores


def main():
    test = tr.load_split(tr.TEST_SPLIT, DEVICE)
    validation = tr.load_split(tr.VAL_SPLIT, DEVICE)
    fields = ['model', 'run', 'minade', 'minfde', 'miss', 'top1_fde',
              'offroad_all', 'offroad_top1', 'lambda_top1', 'adjusted_fde', 'adjusted_ror']
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator='\n')
    writer.writeheader()

    def write(name, run, scores):
        writer.writerow(dict(model=name, run=run, **{k: f'{v:.6f}' for k, v in scores.items()}))

    for name, scores in baselines(test):
        write(name, 'baseline', scores)
    for label, kind, modes, checkpoints in configurations():
        rows = []
        for checkpoint in checkpoints:
            row = evaluate(checkpoint, kind, modes, validation, test)
            write(label, checkpoint, row)
            rows.append(row)
        if len(rows) > 1:
            for stat in (mean, stdev):
                write(label, stat.__name__, {
                    key: stat(r[key] for r in rows) for key in rows[0] if key != 'lambda_top1'
                })


if __name__ == '__main__':
    main()
