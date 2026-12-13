"""Check all predicted points against buffered nuScenes drivable-area polygons."""
import os
import sys
import time

import numpy as np
import torch
from shapely.ops import unary_union

from nuscenes import NuScenes
from nuscenes.prediction import PredictHelper
from nuscenes.prediction.helper import convert_local_coords_to_global
from nuscenes.map_expansion.map_api import NuScenesMap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_road as tr

# Official map settings.
DATAROOT = 'data/nuscenes'
VERSION = 'v1.0-trainval'
MODELS = [('R5_w0', 5), ('R5_w5', 5)]      # Checkpoint stem and modes.
TOL = 0.5                                  # Same tolerance as ROR.
# -------------------------------------

X_MIN, X_MAX, Y_MIN, Y_MAX = -25.0, 25.0, -10.0, 40.0


def make_contains(geom):
    """Build a vectorized containment check for buffered road polygons."""
    try:
        import shapely
        shapely.prepare(geom)
        return lambda x, y: shapely.contains_xy(geom, x, y)
    except (ImportError, AttributeError):
        from shapely.vectorized import contains
        return lambda x, y: contains(geom, x, y)


def build_maps(locations):
    maps = {}
    for loc in sorted(locations):
        t = time.time()
        nmap = NuScenesMap(dataroot=DATAROOT, map_name=loc)
        polys = [nmap.extract_polygon(tok) for rec in nmap.drivable_area for tok in rec['polygon_tokens']]
        area = unary_union(polys).buffer(0).buffer(TOL)        # Expand the road geometry by the tolerance.
        maps[loc] = make_contains(area)
        print(f'  Map {loc}: {len(polys)} polygons, elapsed {time.time() - t:.0f} s', flush=True)
    return maps


def main():
    device = tr.get_device()
    tokens = np.load(f'{tr.DATA_DIR}/val_tokens.npy')
    te = tr.load_split(tr.TEST_SPLIT, device)
    gt = te[2].cpu().numpy()
    assert len(tokens) == len(gt)

    nusc = NuScenes(VERSION, dataroot=DATAROOT, verbose=False)
    helper = PredictHelper(nusc)
    poses, locs = [], []
    for tok in tokens:
        inst, sample = tok.split('_')
        ann = helper.get_sample_annotation(inst, sample)
        poses.append((ann['translation'], ann['rotation']))
        scene = nusc.get('scene', nusc.get('sample', sample)['scene_token'])
        locs.append(nusc.get('log', scene['log_token'])['location'])
    locs = np.array(locs)

    # Compare transformed labels to devkit global coordinates.
    for i in range(5):
        inst, sample = tokens[i].split('_')
        g1 = convert_local_coords_to_global(gt[i], *poses[i])
        g2 = helper.get_future_for_agent(inst, sample, seconds=6, in_agent_frame=False)
        assert np.abs(g1 - g2).max() < 1e-2, 'Coordinate mismatch'
    print('Coordinate round trip passed', flush=True)

    maps = build_maps(set(locs))

    def check(local):
        """Convert local trajectories to global positions and check every point."""
        N, K = local.shape[:2]
        on = np.zeros((N, K, 12), dtype=bool)
        for i in range(N):
            g = convert_local_coords_to_global(local[i].reshape(-1, 2), *poses[i])
            on[i] = maps[locs[i]](g[:, 0], g[:, 1]).reshape(K, 12)
        return on

    def report(name, local, on, prob=None):
        inview = ((local[..., 0] >= X_MIN) & (local[..., 0] <= X_MAX) &
                  (local[..., 1] >= Y_MIN) & (local[..., 1] <= Y_MAX))
        off = ~on
        line = (f'  {name:16s} MOR {off.any(-1).mean():.3f} | '
                f'in-view {(off & inview).any(-1).mean():.3f} | '
                f'out-of-view {(off & ~inview).any(-1).mean():.3f}')
        if prob is not None:
            top = prob.argmax(1)
            line += f' | Top-1 {off[np.arange(len(top)), top].any(-1).mean():.3f}'
        print(line, flush=True)
        return off

    print('\nMap violation rate (val, any point beyond 0.5 m)')
    report('Ground truth', gt[:, None], check(gt[:, None]))
    for name, M in MODELS:
        path = f'checkpoints/{name}.pt'
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        model = tr.Head(M).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        with torch.no_grad():
            traj, prob = [], []
            for i in range(0, len(gt), 1024):
                t, lg = model(te[0][i:i + 1024], te[1][i:i + 1024])
                traj.append(t.cpu()); prob.append(torch.softmax(lg, 1).cpu())
        traj, prob = torch.cat(traj).numpy(), torch.cat(prob).numpy()
        t0 = time.time()
        off = report(name, traj, check(traj), prob)

        # Only compare map and raster flags on visible points.
        raster_off = (tr.predict(model, te, device)[4] > tr.ROAD_TOL).numpy()
        inview = ((traj[..., 0] >= X_MIN) & (traj[..., 0] <= X_MAX) &
                  (traj[..., 1] >= Y_MIN) & (traj[..., 1] <= Y_MAX))
        map_off_in = (off & inview).any(-1)
        agree = (raster_off == map_off_in).mean()
        print(f'    Raster vs map in-view agreement {agree:.1%} | ROR {raster_off.mean():.3f} | '
              f'MOR {map_off_in.mean():.3f}  (elapsed {time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
