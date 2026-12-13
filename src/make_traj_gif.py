"""
Animate the 5 predicted trajectories on the BEV raster and save GIFs.

Put this file in src/ and run from the project root:
    python src/make_traj_gif.py                  # auto-picks 3 turning examples
    python src/make_traj_gif.py --idx 2971 7814  # specific val sample numbers
    python src/make_traj_gif.py --n 5            # auto-pick 5 examples

Output: figures/traj_<idx>.gif

Animation, about 12 seconds per GIF:
    1. the BEV scene alone            "Vehicle at the start"
    2. 5 candidate paths grow 0-6 s   (line width = probability)
    3. the real path grows, with a moving car marker
    4. hold: the closest candidate is highlighted, with its 6 s error
"""
import argparse
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from train_road import Head  # noqa: E402

# ---- settings: change these if your names differ ---------------------------
DATA = os.environ.get('BEV_DATA_DIR', os.path.join(ROOT, 'data'))
FD = os.path.join(DATA, 'features_full')
D = os.path.join(DATA, 'processed_full')
CK = os.path.join(ROOT, 'checkpoints')
OUT = os.path.join(ROOT, 'figures')
M1_NAME = 'R1_w0_s0'   # final single-trajectory model (clipped states)
M5_NAME = 'R5_w0'   # final 5-trajectory model (clipped states)
ACC_LIMIT, YAW_LIMIT = 8.0, 1.0

RES, CX, CY = 0.2, 125, 200          # 250x250 raster: 0.2 m/px, agent at (125, 200)
PAD_TOP = 70                          # black strip above the image for the title
COLORS = ['#3CC6B5', '#F2A93B', '#8FB8FF', '#FF7EB6', '#B6E36B']
SUB = 3                               # animation frames per 0.5 s step
FPS = 10
HOLD_START, HOLD_MID, HOLD_END = 12, 9, 29
# ---------------------------------------------------------------------------


def load_model(m, name):
    model = Head(m)
    model.load_state_dict(torch.load(os.path.join(CK, f'{name}.pt'), map_location='cpu'))
    return model.eval()


def pick(order, n=3, gap=10):
    """Take the first n indices from `order`, skipping near-duplicates (same car, next frames)."""
    out = []
    for i in order.tolist():
        if all(abs(i - j) > gap for j in out):
            out.append(i)
        if len(out) == n:
            break
    return out


def to_px(pts):
    pts = np.asarray(pts)
    return CX + pts[:, 0] / RES, CY - pts[:, 1] / RES


def upto(path, s):
    """Points of `path` (T+1 points incl. origin) up to continuous step s, interpolating the tip."""
    n = int(np.floor(s))
    pts = path[: n + 1]
    if n < len(path) - 1 and s > n:
        tip = path[n] + (s - n) * (path[n + 1] - path[n])
        pts = np.vstack([pts, tip])
    return pts


def make_gif(idx, img, t5, p5, gt, fde1, path_out):
    T = gt.shape[0]
    origin = np.zeros((1, 2))
    cands = [np.vstack([origin, t5[k]]) for k in range(t5.shape[0])]
    real = np.vstack([origin, gt])
    end_err = np.linalg.norm(t5[:, -1] - gt[-1], axis=1)
    best = int(end_err.argmin())
    n_grow = T * SUB

    p_start = HOLD_START
    p_real = p_start + n_grow + HOLD_MID
    p_end = p_real + n_grow
    n_frames = p_end + HOLD_END

    fig, ax = plt.subplots(figsize=(5, 5 * (250 + PAD_TOP) / 250), dpi=96)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.patch.set_facecolor('#101D32')
    ax.set_facecolor('#101D32')
    ax.imshow(img, extent=(0, 250, 250, 0), interpolation='nearest')
    ax.set_xlim(0, 250)
    ax.set_ylim(250, -PAD_TOP)
    ax.axis('off')

    title = ax.text(8, -PAD_TOP + 12, '', color='white', fontsize=13, fontweight='bold', va='top')
    sub = ax.text(8, -PAD_TOP + 40, '', color='#B8C2D0', fontsize=9, va='top')
    clock = ax.text(242, 242, '', color='white', fontsize=10, ha='right', va='bottom',
                    bbox=dict(facecolor='black', alpha=0.6, edgecolor='none', pad=3))

    lines, heads, labels = {}, {}, {}
    for k in np.argsort(p5):  # low probability first, so likely paths draw on top
        p = float(p5[k])
        lines[k], = ax.plot([], [], '-', color=COLORS[k % len(COLORS)], lw=1.5 + 7 * p,
                            alpha=0.45 + 0.55 * p, solid_capstyle='round', zorder=3)
        heads[k], = ax.plot([], [], 'o', color=COLORS[k % len(COLORS)], ms=5, zorder=4)
        labels[k] = ax.text(0, 0, '', color=COLORS[k % len(COLORS)], fontsize=9,
                            fontweight='bold', zorder=6, va='center',
                            bbox=dict(facecolor='#101D32', edgecolor='none', pad=1.4))

    import matplotlib.patheffects as pe
    for line in lines.values():
        line.set_path_effects([pe.Stroke(linewidth=line.get_linewidth() + 1.6,
                                        foreground='#14213D'), pe.Normal()])

    real_bg, = ax.plot([], [], '-', color='black', lw=5, zorder=5)
    real_ln, = ax.plot([], [], '-', color='white', lw=2.5, zorder=5)
    car, = ax.plot([], [], 's', color='#E5484D', ms=9, mec='white', mew=1.2, zorder=7)
    star, = ax.plot([], [], '*', color='white', ms=16, mec='black', zorder=7)

    def draw_cands(s):
        for k, path in enumerate(cands):
            x, y = to_px(upto(path, s))
            lines[k].set_data(x, y)
            heads[k].set_data(x[-1:], y[-1:])

    def show_labels(on):
        for k, path in enumerate(cands):
            x, y = to_px(path[-1:])
            labels[k].set_position((x[0] + 5, y[0]))
            labels[k].set_text(f'{p5[k]:.2f}' if on else '')

    def update(f):
        if f < p_start:
            title.set_text('Vehicle at the start')
            sub.set_text('The red vehicle is the prediction target.')
            clock.set_text('t = 0.0 s')
        elif f < p_real:
            s = min((f - p_start + 1) / SUB, T)
            draw_cands(s)
            show_labels(s >= T)
            title.set_text('Five possible paths')
            sub.set_text('Thicker lines indicate higher probability.')
            clock.set_text(f't = +{s * 0.5:.1f} s')
        else:
            draw_cands(T)
            show_labels(True)
            s = min((f - p_real + 1) / SUB, T)
            x, y = to_px(upto(real, s))
            real_bg.set_data(x, y)
            real_ln.set_data(x, y)
            car.set_data(x[-1:], y[-1:])
            title.set_text("Observed motion")
            sub.set_text('The white line tracks the actual vehicle.')
            clock.set_text(f't = +{s * 0.5:.1f} s')
            if f >= p_end:
                peak = np.linalg.norm(t5 - gt[None], axis=-1).max(axis=1).min()
                title.set_text('A path stays within 2 m' if peak <= 2 else 'All five paths miss')
                star.set_data(*to_px(real[-1:]))
                for k in lines:
                    lines[k].set_alpha(1.0 if k == best else 0.25)
                sub.set_text(f'Best endpoint: {end_err[best]:.2f} m   '
                             f'Single path: {fde1:.2f} m')
        return []

    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    anim.save(path_out, writer=PillowWriter(fps=FPS))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--idx', type=int, nargs='*', help='val sample numbers to animate')
    ap.add_argument('--n', type=int, default=3, help='how many examples to auto-pick')
    args = ap.parse_args()

    feats = torch.from_numpy(np.load(os.path.join(FD, 'val_feats.npy')))
    states = torch.from_numpy(np.load(os.path.join(D, 'val_states.npy')))
    gt = torch.from_numpy(np.load(os.path.join(D, 'val_futures.npy')))
    imgs = np.load(os.path.join(D, 'val_images.npy'), mmap_mode='r')

    states_c = states.clone()
    states_c[:, 1].clamp_(-ACC_LIMIT, ACC_LIMIT)
    states_c[:, 2].clamp_(-YAW_LIMIT, YAW_LIMIT)

    with torch.no_grad():
        t1, _ = load_model(1, M1_NAME)(feats, states_c)
        t5, logits = load_model(5, M5_NAME)(feats, states_c)
    p5 = torch.softmax(logits, dim=1)

    fde1 = torch.linalg.norm(t1[:, 0, -1] - gt[:, -1], dim=-1)
    fde5 = torch.linalg.norm(t5[:, :, -1] - gt[:, None, -1], dim=-1).min(1).values
    print(f'Check: single FDE {fde1.mean():.2f} m | 5-path minFDE {fde5.mean():.2f} m '
          f'(expect about 9.07 and 3.77)')

    if args.idx:
        chosen = args.idx
    else:
        # turning cars where the 5-path model helped most, excluding broken outliers
        turn = gt[:, -1, 0].abs() > 3
        normal = fde1 < 20
        cand = torch.where(turn & normal)[0]
        chosen = pick(cand[torch.argsort((fde1 - fde5)[cand], descending=True)], n=args.n)

    os.makedirs(OUT, exist_ok=True)
    for i in chosen:
        path_out = os.path.join(OUT, f'traj_{i}.gif')
        img = np.asarray(imgs[i])
        if img.dtype != np.uint8 and img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        make_gif(i, img, t5[i].numpy(), p5[i].numpy(), gt[i].numpy(), fde1[i].item(), path_out)
        print(f'#{i}: saved {path_out} | single FDE {fde1[i]:.1f} m, minFDE(5) {fde5[i]:.1f} m')


if __name__ == '__main__':
    main()
