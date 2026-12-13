"""
针对审稿反馈的补充分析（不需要重新训练，只读已有 checkpoint）。
在项目根目录（traj-prediction/）下运行：
    python src/eval_feedback.py            # 运行全部四部分
    python src/eval_feedback.py 1 3        # 只运行第 1、3 部分

[1] BEV 的贡献（反馈 2）：只用状态 vs BEV + 状态，整体和分组（终点是否超出 40 m）
[2] 生成 vs 筛选（反馈 3、6）：M=10 模型的各种取 5 条方式，以及失败样本的拆分
[3] 失败样本拆解（反馈 5）：中间点 / 终点、纵向 / 横向 / 合成误差
[4] BEV 视野覆盖（反馈 4）：预测点和真实点落在 BEV 图外的比例
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_road as tr
from train_state_only import StateHead

# ---------------- 设置：checkpoint 名称按你的实际文件改 ----------------
# [1] 成对比较：(名称, checkpoint, 类型, M)。类型 'cnn' = BEV+状态，'state' = 只用状态。不存在的会跳过。
PAIRS = [
    ('只用状态, M=1, s0', 'SO1_s0', 'state', 1),
    ('BEV+状态, M=1, s0', 'R1_w0_s0', 'cnn', 1),
    ('只用状态, M=5, s0', 'SO5_s0', 'state', 5),
    ('BEV+状态, M=5, s0', 'R5_w0', 'cnn', 5),
    ('只用状态, M=5, s1', 'SO5_s1', 'state', 5),
    ('BEV+状态, M=5, s1', 'R5_w0_s1', 'cnn', 5),
    ('只用状态, M=5, s2', 'SO5_s2', 'state', 5),
    ('BEV+状态, M=5, s2', 'R5_w0_s2', 'cnn', 5),
]
MODEL_10 = 'R10_w5_s0'     # [2] 用的 M=10 模型
MODEL_5 = 'R5_w5'          # [2][3][4] 用的 M=5 模型（道路权重 5，seed 0）
N_RANDOM = 20              # 随机取 5 条重复的次数
# -----------------------------------------------------------------------

DEVICE = tr.get_device()
X_MIN, X_MAX, Y_MIN, Y_MAX = -25.0, 25.0, -10.0, 40.0     # BEV 视野（车身坐标系，米）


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
    """pred = (fde, ade, maxd, prob, off)，每个 (N, M)；sel = (N, K) 选中的候选编号。"""
    return [torch.gather(x, 1, sel) for x in pred]


def summarize(pred, top=None):
    """top: (N,) 作为 Top-1 的候选在 pred 中的位置；默认取概率最大的。"""
    fde, ade, maxd, prob, off = pred
    rows = torch.arange(len(fde))
    top = prob.argmax(1) if top is None else top
    return {'minade': ade.min(1).values.mean().item(), 'minfde': fde.min(1).values.mean().item(),
            'mr': (maxd.min(1).values > 2).float().mean().item(), 'top1': fde[rows, top].mean().item(),
            'off': (off > tr.ROAD_TOL).float().mean().item(), 'miss_mask': maxd.min(1).values > 2}


def fmt(name, s):
    return (f'  {name:28s} minADE {s["minade"]:5.2f} | minFDE {s["minfde"]:5.2f} | '
            f'MR {s["mr"]:.3f} | Top-1 FDE {s["top1"]:5.2f} | 越界率 {s["off"]:.3f}')


# ------------------------------------------------------------------ [1]
def part1(te):
    print('\n[1] BEV 的贡献：只用状态 vs BEV+状态（val；道路权重 0；其余设置相同）')
    leaves = (te[2][:, -1, 1] > 40).cpu()
    print(f'    分组：终点在视野内 n={int((~leaves).sum())}，终点超出 40 m n={int(leaves.sum())}')
    for name, ckpt, kind, M in PAIRS:
        model = load_model(ckpt, kind, M)
        if model is None:
            print(f'  {name:22s} （找不到 checkpoints/{ckpt}.pt，跳过）')
            continue
        pred = tr.predict(model, te, DEVICE)
        s = summarize(pred)
        fde, prob = pred[0], pred[3]
        top1 = fde[torch.arange(len(fde)), prob.argmax(1)]
        print(f'  {name:22s} ADE/minADE {s["minade"]:5.2f} | FDE/minFDE {s["minfde"]:5.2f} | '
              f'MR {s["mr"]:.3f} | Top-1 FDE {s["top1"]:5.2f} | '
              f'Top-1 FDE 视野内 {top1[~leaves].mean():5.2f} / 超出 {top1[leaves].mean():5.2f}')
    print('  （M=1 时 minADE/minFDE 就是 ADE/FDE；同时有 3 个 seed 时请报告 均值 ± 标准差）')


# ------------------------------------------------------------------ [2]
def part2(va, te):
    print(f'\n[2] 生成 vs 筛选（{MODEL_10}，val）')
    model = load_model(MODEL_10, 'cnn', 10)
    if model is None:
        print('  找不到 M=10 模型，跳过'); return
    pred = tr.predict(model, te, DEVICE)
    prob, off = pred[3], pred[4]
    N = len(prob)
    order = prob.argsort(1, descending=True)

    # λ 在 train_val 上选：使 "按 p' 取前 5 条" 的 MR 最小（与 eval_topk.py 一致）
    va_pred = tr.predict(model, va, DEVICE)
    def top5_rerank(p, lam):
        return (p[3] * torch.exp(-lam * p[4])).argsort(1, descending=True)[:, :5]
    lam = min(tr.LAMBDAS, key=lambda l: summarize(subset(va_pred, top5_rerank(va_pred, l)))['mr'])

    res = {}
    res['A 全部 10 条'] = summarize(pred)
    for k in (1, 3, 5):
        res[f'按 p 取前 {k} 条'] = summarize(subset(pred, order[:, :k]))
    res[f"B' 按 p' 取前 5 条 (λ={lam})"] = summarize(subset(pred, top5_rerank(pred, lam)))
    g = torch.Generator().manual_seed(0)
    rnd = [summarize(subset(pred, torch.rand(N, 10, generator=g).argsort(1)[:, :5]))
           for _ in range(N_RANDOM)]
    res[f'随机 5 条（{N_RANDOM} 次平均）'] = {k: np.mean([r[k] for r in rnd]) for k in ('minade', 'minfde', 'mr', 'top1', 'off')}
    # Oracle：用真值挑 "最大点误差最小" 的 5 条。由于包含了 10 条中最好的那条，
    # minADE/minFDE/MR 与 A 相同（min 指标只看最好的一条）；Top-1 取 FDE 最小的那条（真值挑选）
    oracle_sel = pred[2].argsort(1)[:, :5]
    res['Oracle 5（真值挑选）'] = summarize(subset(pred, oracle_sel),
                                      top=subset(pred, oracle_sel)[0].argmin(1))
    for name, s in res.items():
        print(fmt(name, s))

    # 失败样本拆分：B（按 p 取前 5）没命中的样本里，全部 10 条也没命中的比例
    miss_b = res['按 p 取前 5 条']['miss_mask']
    miss_a = res['A 全部 10 条']['miss_mask']
    both = (miss_b & miss_a).sum().item()
    print(f'\n  B 失败 {int(miss_b.sum())} 个样本：其中 {both} 个（{both / miss_b.sum().item():.1%}）'
          f'即使保留全部 10 条也失败 → 生成/覆盖不足；'
          f'{int(miss_b.sum()) - both} 个（{1 - both / miss_b.sum().item():.1%}）由筛选造成')
    print(f'  MR：B {miss_b.float().mean():.3f} → A {miss_a.float().mean():.3f}，'
          f'其中 A 的 {miss_a.float().mean():.3f} 是 10 条都覆盖不到的部分')
    fde = pred[0]
    best10 = fde.min(1).values.mean().item()
    print(f'  Top-1 FDE {res["A 全部 10 条"]["top1"]:.2f} vs 10 条中最好的 FDE {best10:.2f}'
          f' → 排序差距 {res["A 全部 10 条"]["top1"] - best10:.2f} m')

    m5 = load_model(MODEL_5, 'cnn', 5)
    if m5 is not None:
        p5 = tr.predict(m5, te, DEVICE)
        s5 = summarize(p5)
        hit = (p5[3].argmax(1) == p5[0].argmin(1)).float().mean().item()
        print(f'  {MODEL_5}：Top-1 FDE {s5["top1"]:.2f} vs minFDE {s5["minfde"]:.2f}；'
              f'最高概率那条恰好是 FDE 最小那条的比例 {hit:.1%}（随机 20%）')


# ------------------------------------------------------------------ [3]
def decompose(err, ref):
    """把误差向量按参考方向 ref（单位向量）拆成纵向（沿 ref）和横向（垂直 ref）。"""
    lon = (err * ref).sum(-1)
    lat = err[..., 0] * ref[..., 1] - err[..., 1] * ref[..., 0]
    return lon, lat


def part3(te):
    print(f'\n[3] 失败样本拆解（{MODEL_5}，val）')
    model = load_model(MODEL_5, 'cnn', 5)
    if model is None:
        print('  找不到模型，跳过'); return
    traj, _ = get_trajs(model, te)
    gt = te[2].cpu()
    N = len(gt)
    d = torch.linalg.norm(traj - gt[:, None], dim=-1)                 # (N, M, 12)
    maxd = d.max(-1).values
    best = maxd.argmin(1)                                             # 最佳候选：最大点误差最小（MR 的定义）
    rows = torch.arange(N)
    miss = maxd[rows, best] > 2
    b = traj[rows, best]                                              # (N, 12, 2)
    db = d[rows, best]                                                # (N, 12)
    k_star = db.argmax(1)                                             # 最大误差发生的时刻
    print(f'  最佳候选的选取标准：最大点误差最小的那条（即决定 MR 的那条）。MR = {miss.float().mean():.3f}')

    end_ok = db[:, -1] <= 2
    print(f'  失败样本中：终点误差 ≤ 2 m、但中间某时刻 > 2 m 的占 {(miss & end_ok).sum() / miss.sum():.1%}')
    first = (db > 2).float().argmax(1)
    print('  首次超过 2 m 的时刻分布（秒）：' + '  '.join(
        f'{s}s:{((first[miss] // 2) == s - 1).float().mean():.1%}' for s in range(1, 7)))
    print('  最大误差所在时刻（秒）：' + '  '.join(
        f'{s}s:{((k_star[miss] // 2) == s - 1).float().mean():.1%}' for s in range(1, 7)))

    e = (b - gt)[rows, k_star]                                        # 最大误差时刻的误差向量
    # 参考方向 1：车身坐标系（y = 起始车头方向），与原报告一致
    lon_a, lat_a = e[:, 1], e[:, 0]
    # 参考方向 2：真实轨迹在该时刻的切线方向（转弯时更合理）
    prev = torch.cat([torch.zeros(N, 1, 2), gt[:, :-1]], 1)
    tan = (gt - prev)[rows, k_star]
    nrm = torch.linalg.norm(tan, dim=-1, keepdim=True)
    tan = torch.where(nrm > 0.1, tan / nrm.clamp(min=1e-6), torch.tensor([0.0, 1.0]))
    lon_t, lat_t = decompose(e, tan)
    for title, lon, lat in [('车身坐标系', lon_a, lat_a), ('真实轨迹切线方向', lon_t, lat_t)]:
        lo, la = lon[miss].abs() > 2, lat[miss].abs() > 2
        print(f'  按{title}拆分（最大误差时刻，失败样本 n={int(miss.sum())}）：'
              f'仅纵向 > 2 m {(lo & ~la).float().mean():.1%} | 仅横向 > 2 m {(~lo & la).float().mean():.1%} | '
              f'两者都 > 2 m {(lo & la).float().mean():.1%} | 两者都 ≤ 2 m 但合成 > 2 m {(~lo & ~la).float().mean():.1%} | '
              f'纵向绝对值更大 {(lon[miss].abs() > lat[miss].abs()).float().mean():.1%}')

    # 与 "候选范围" 的交叉：真实行驶距离是否落在 5 条候选行驶距离的范围内
    def arc(x):
        return torch.linalg.norm(torch.diff(torch.cat([torch.zeros_like(x[..., :1, :]), x], -2), dim=-2), dim=-1).sum(-1)
    s_gt, s_c = arc(gt), arc(traj)
    inside = (s_c.min(1).values <= s_gt) & (s_gt <= s_c.max(1).values)
    print(f'  真实行驶距离落在候选范围内：{inside.float().mean():.1%}，其中 MR {miss[inside].float().mean():.3f}')
    lo, la = lon_t.abs() > 2, lat_t.abs() > 2
    sel = inside & miss
    print(f'  范围内的失败样本（n={int(sel.sum())}，切线方向拆分）：仅纵向 {(lo & ~la)[sel].float().mean():.1%} | '
          f'仅横向 {(~lo & la)[sel].float().mean():.1%} | 两者 {(lo & la)[sel].float().mean():.1%} | '
          f'仅合成 {(~lo & ~la)[sel].float().mean():.1%} | 终点达标但中间失败 {end_ok[sel].float().mean():.1%}')


# ------------------------------------------------------------------ [4]
def part4(te):
    print(f'\n[4] BEV 视野覆盖（{MODEL_5}，val；视野 x∈[-25,25], y∈[-10,40] 米）')
    model = load_model(MODEL_5, 'cnn', 5)
    if model is None:
        print('  找不到模型，跳过'); return
    traj, _ = get_trajs(model, te)
    gt = te[2].cpu()

    def outside(x):
        return (x[..., 0] < X_MIN) | (x[..., 0] > X_MAX) | (x[..., 1] < Y_MIN) | (x[..., 1] > Y_MAX)
    o_p, o_g = outside(traj), outside(gt)
    print(f'  预测点在视野外的比例：{o_p.float().mean():.1%}；至少有一个点在视野外的候选：{o_p.any(-1).float().mean():.1%}')
    print(f'  真实点在视野外的比例：{o_g.float().mean():.1%}；终点在视野外的样本：{o_g[:, -1].float().mean():.1%}')
    print('  → 栅格越界率只统计视野内的点；视野外的点无法判断，越界率是下界。')
    pred = tr.predict(model, te, DEVICE)
    full = ~o_p.any(-1)
    off = pred[4] > tr.ROAD_TOL
    print(f'  栅格越界率：全部候选 {off.float().mean():.3f}；只看完全在视野内的候选 {off[full].float().mean():.3f}')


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
