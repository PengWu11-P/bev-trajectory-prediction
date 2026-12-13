"""
独立的越界检查（反馈 4）：不用 BEV 图，而是用 nuScenes 官方矢量地图（map expansion）里的
drivable_area 多边形来判断预测点是否在路上。好处：
  1. 与训练时用的距离场完全独立（不是"自己考自己"）；
  2. BEV 视野外（前方 40 米以外等）的点也能判断。
做法：把车身坐标系下的预测点转换回全局坐标，再判断是否落在（外扩 0.5 米的）可行驶区域内。

在项目根目录（traj-prediction/）下运行（需要 nuscenes-devkit 和地图，和预处理时相同）：
    python src/eval_map_offroad.py
"""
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

# ---------------- 设置 ----------------
DATAROOT = 'data/nuscenes'
VERSION = 'v1.0-trainval'
MODELS = [('R5_w0', 5), ('R5_w5', 5)]      # (checkpoint 名称, M)
TOL = 0.5                                  # 与栅格越界率相同的 0.5 米容差
# -------------------------------------

X_MIN, X_MAX, Y_MIN, Y_MAX = -25.0, 25.0, -10.0, 40.0


def make_contains(geom):
    """返回一个函数 f(x, y) -> bool 数组，兼容 shapely 1.8 和 2.x。"""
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
        area = unary_union(polys).buffer(0).buffer(TOL)        # 可行驶区域外扩 0.5 米
        maps[loc] = make_contains(area)
        print(f'  地图 {loc}：{len(polys)} 个多边形，用时 {time.time() - t:.0f} 秒', flush=True)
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

    # 自检：把真实未来轨迹转回全局坐标，应与 devkit 直接给的全局坐标一致
    for i in range(5):
        inst, sample = tokens[i].split('_')
        g1 = convert_local_coords_to_global(gt[i], *poses[i])
        g2 = helper.get_future_for_agent(inst, sample, seconds=6, in_agent_frame=False)
        assert np.abs(g1 - g2).max() < 1e-2, '坐标转换不一致，请检查'
    print('坐标转换自检通过', flush=True)

    maps = build_maps(set(locs))

    def check(local):
        """local: (N, K, 12, 2) 车身坐标 → (N, K, 12) 是否在路上（含 0.5 米容差）。"""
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
        line = (f'  {name:16s} 越界率（地图，全部点）{off.any(-1).mean():.3f} | '
                f'只看视野内的点 {(off & inview).any(-1).mean():.3f} | '
                f'只看视野外的点 {(off & ~inview).any(-1).mean():.3f}')
        if prob is not None:
            top = prob.argmax(1)
            line += f' | Top-1 {off[np.arange(len(top)), top].any(-1).mean():.3f}'
        print(line, flush=True)
        return off

    print('\n官方地图越界率（val；候选轨迹级别：任一点距可行驶区域 > 0.5 m 即越界）')
    report('真实轨迹', gt[:, None], check(gt[:, None]))
    for name, M in MODELS:
        path = f'checkpoints/{name}.pt'
        if not os.path.exists(path):
            print(f'  {name}: 找不到 checkpoint，跳过'); continue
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

        # 与栅格越界率的一致性（只比较视野内）：两种方法判断同一条候选是否越界
        raster_off = (tr.predict(model, te, device)[4] > tr.ROAD_TOL).numpy()
        inview = ((traj[..., 0] >= X_MIN) & (traj[..., 0] <= X_MAX) &
                  (traj[..., 1] >= Y_MIN) & (traj[..., 1] <= Y_MAX))
        map_off_in = (off & inview).any(-1)
        agree = (raster_off == map_off_in).mean()
        print(f'    栅格 vs 地图（视野内）：一致 {agree:.1%} | 栅格越界率 {raster_off.mean():.3f} | '
              f'地图越界率 {map_off_in.mean():.3f}  （检查用时 {time.time() - t0:.0f} 秒）', flush=True)


if __name__ == '__main__':
    main()
