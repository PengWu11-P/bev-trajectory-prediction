"""Render six selected validation examples from the seed-zero models."""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

from train_road import Head     # Heads trained with train_road.py.

# Single mode and five modes, no road loss.
MODEL_1, MODEL_5 = 'R1_w0_s0', 'R5_w0'
# Auto-select large gains with low endpoint errors, then failures.
CASES = None

def load(M, name):
    m = Head(M)
    m.load_state_dict(torch.load(f'checkpoints/{name}.pt', map_location='cpu'))
    return m.eval()

def pick(order, n=3, gap=10, exclude=()):
    out = []
    for i in order.tolist():
        if i not in exclude and all(abs(i - j) > gap for j in out):
            out.append(i)
        if len(out) == n:
            break
    return out

def px(tr):
    tr = np.asarray(tr)
    return 125 + tr[:, 0] / 0.2, 200 - tr[:, 1] / 0.2

# Panel layout.
# All panels share the same coordinate bounds.
# Label true endpoints outside the visible area.
X0, X1, Y0, Y1 = -20, 270, -60, 258        # Plot bounds in pixels.
ORANGE, MAGENTA = '#E8710A', '#D100D1'
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'figure.dpi': 150})
OUTLINE = [pe.Stroke(linewidth=3.4, foreground='black'), pe.Normal()]

def inside(x, y):
    return (X0 <= x) & (x <= X1) & (Y0 <= y) & (y <= Y1)

def exit_point(x, y):
    """Return the final visible point and whether the path left the panel."""
    ok = inside(x, y)
    if ok.all():
        return x[-1], y[-1], False
    j = np.argmin(ok)                         # First point outside the frame.
    if j == 0:
        return x[0], y[0], True
    xa, ya, xb, yb = x[j - 1], y[j - 1], x[j], y[j]
    ts = [1.0]
    for a, b, lo, hi in ((xa, xb, X0, X1), (ya, yb, Y0, Y1)):
        for bound in (lo, hi):
            if (b - a) != 0:
                t = (bound - a) / (b - a)
                if 0 <= t <= 1:
                    ts.append(t)
    t = min(ts)
    return xa + t * (xb - xa), ya + t * (yb - ya), True

def place_labels(ax, paths, probs, blocked=()):
    """Place labels on visible segments, prioritizing higher scores."""
    placed, dx, dy = list(blocked), 36, 17
    def free(x, y):
        return (X0 + 2 <= x <= X1 - dx and Y0 + dy <= y <= Y1 - dy and
                all(abs(x - a) >= dx or abs(y - b) >= dy for a, b in placed))
    for k in np.argsort(-probs):                     # Place higher scores first.
        x, y = paths[k]
        xs = np.concatenate([np.linspace(x[j], x[j + 1], 12) for j in range(len(x) - 1)])
        ys = np.concatenate([np.linspace(y[j], y[j + 1], 12) for j in range(len(y) - 1)])
        ok = inside(xs, ys)
        xs, ys = xs[ok][::-1], ys[ok][::-1]           # Scan backward from the visible endpoint.
        spot = next(((u + 4, v) for u, v in zip(xs, ys) if free(u + 4, v)), None)
        if spot is None:
            spot = next(((u - dx - 4, v) for u, v in zip(xs, ys) if free(u - dx - 4, v)), (xs[0] + 4, ys[0]))
        placed.append(spot)
        ax.text(*spot, f'{probs[k]:.2f}', fontsize=7.5, color='#7A3300', va='center', zorder=9,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec=ORANGE, lw=0.6, alpha=0.92))



def main(cases=None):
    FD, D = 'data/features_full', 'data/processed_full'
    feats = torch.from_numpy(np.load(f'{FD}/val_feats.npy'))
    states = torch.from_numpy(np.load(f'{D}/val_states.npy'))
    states[:, 1].clamp_(-8.0, 8.0)     # Use the same clipping as training.
    states[:, 2].clamp_(-1.0, 1.0)
    gt = torch.from_numpy(np.load(f'{D}/val_futures.npy'))
    imgs = np.load(f'{D}/val_images.npy', mmap_mode='r')

    with torch.no_grad():
        t1, _ = load(1, MODEL_1)(feats, states)
        t5, logits = load(5, MODEL_5)(feats, states)
    p5 = torch.softmax(logits, dim=1)

    fde1 = torch.linalg.norm(t1[:, 0, -1] - gt[:, -1], dim=-1)
    fde5 = torch.linalg.norm(t5[:, :, -1] - gt[:, None, -1], dim=-1).min(1).values
    print(f'Single FDE {fde1.mean():.2f} m | minFDE5 {fde5.mean():.2f} m')

    if cases is None:
        gain = torch.where(fde5 < 1.0, fde1 - fde5, torch.full_like(fde1, -1e9))
        best = pick(torch.argsort(gain, descending=True))
        cases = best + pick(torch.argsort(fde5, descending=True), exclude=best)

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4))
    for n, (ax, i) in enumerate(zip(axes.flat, cases)):
        ax.imshow(imgs[i], interpolation='nearest', zorder=0)
        ax.add_patch(plt.Rectangle((0, 0), 250, 250, fill=False, ec='0.5', lw=0.6, zorder=1))
        probs = p5[i].numpy()

        paths = [px(np.r_[[[0, 0]], t5[i, k].numpy()]) for k in range(5)]
        for k in np.argsort(probs):                # Draw higher scores last.
            x, y = paths[k]
            w = 1.0 + 3.5 * probs[k]
            ax.plot(x, y, '-', color=ORANGE, lw=w, solid_capstyle='round', zorder=3,
                    path_effects=[pe.Stroke(linewidth=w + 1.2, foreground='#4A2000'), pe.Normal()])

        ax.plot(*px(np.r_[[[0, 0]], t1[i, 0].numpy()]), '--', color=MAGENTA, lw=1.5, zorder=5)
        gx, gy = px(np.r_[[[0, 0]], gt[i].numpy()])
        ax.plot(gx, gy, color='white', lw=1.8, zorder=6, path_effects=OUTLINE)
        ex, ey, out = exit_point(gx, gy)
        blocked = []
        if out:                                    # Display displacement for clipped endpoints.
            d = float(np.linalg.norm(gt[i, -1]))
            bx, by = min(max(ex, X0 + 30), X1 - 30), min(max(ey, Y0 + 4), Y1 - 20)
            blocked = [(bx + o, by + 9) for o in (-40, -8, 24)]
            ax.text(bx, by, f'GT end: {d:.0f} m', fontsize=7,
                    ha='center', va='top', zorder=10,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='black', lw=0.5))
        else:
            ax.plot(gx[-1], gy[-1], marker='*', ms=12, mfc='white', mec='black', mew=0.9, zorder=8)

        place_labels(ax, paths, probs, blocked)
        ax.set_xlim(X0, X1); ax.set_ylim(Y1, Y0)
        ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.5); s.set_color('0.6')
        title = f'({"abcdef"[n]}) #{i}: single {fde1[i]:.1f} m, min$_5$ {fde5[i]:.1f} m'
        if n < 3:                                   # Top row.
            ax.set_title(title, fontsize=8, pad=2)
        else:                                       # Bottom row.
            ax.text(0.5, -0.02, title, transform=ax.transAxes, ha='center', va='top', fontsize=8)

    handles = [Line2D([], [], color=ORANGE, lw=2.5, label='5 modes (width ∝ prob.)'),
               Line2D([], [], color=MAGENTA, ls='--', lw=1.5, label='single-mode model'),
               Line2D([], [], color='white', lw=1.8, path_effects=OUTLINE, label='ground truth'),
               Line2D([], [], ls='none', marker='*', ms=10, mfc='white', mec='black', label='true position at 6 s')]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=0.6, w_pad=0.2)
    os.makedirs('figures', exist_ok=True)
    fig.savefig('figures/multimodal_cases.pdf', bbox_inches='tight')
    fig.savefig('figures/multimodal_cases.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('Selected samples:', cases)


if __name__ == "__main__":
    main(CASES)
