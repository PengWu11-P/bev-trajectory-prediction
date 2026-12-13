"""
比较 5 条候选与 10 条候选，区分"候选生成能力"和"候选选择能力"。

先用 train_road.py 训练两个模型（相同的道路权重和种子）：
    R5_w5   NUM_MODES = 5   （已有）
    R10_w5  NUM_MODES = 10  （新训练）
然后在项目根目录下运行：
    python src/eval_topk.py
"""
import numpy as np
import torch
from train_road import Head, load_split, predict, get_device

MODEL_5, MODEL_10 = 'R5_w5', 'R10_w5_s0'
LAMBDAS = [0.0, 0.5, 1.0, 2.0, 5.0]
ROAD_TOL = 0.5
N_RANDOM = 20           # 随机选 5 条重复多少次取平均


def load(M, name, device):
    m = Head(M).to(device)
    m.load_state_dict(torch.load(f'checkpoints/{name}.pt', map_location=device))
    return m.eval()


def summary(fde, ade, maxd, prob, off, keep=None):
    """keep: (N, k) 选出的候选下标；None 表示用全部候选。"""
    if keep is not None:
        take = lambda x: np.take_along_axis(x, keep, axis=1)
        fde, ade, maxd, prob, off = map(take, (fde, ade, maxd, prob, off))
    rows = np.arange(len(fde))
    top = prob.argmax(1)
    return {'minADE': ade.min(1).mean(), 'minFDE': fde.min(1).mean(),
            'MissRate': (maxd.min(1) > 2).mean(), 'Top1_FDE': fde[rows, top].mean(),
            'OffRoad': (off > ROAD_TOL).mean()}


def show(name, r):
    print(f'{name:34s} | minADE {r["minADE"]:.2f} | minFDE {r["minFDE"]:.2f} | '
          f'Miss Rate {r["MissRate"]:.3f} | Top-1 FDE {r["Top1_FDE"]:.2f} | 越界率 {r["OffRoad"]:.3f}')


def main():
    device = get_device()
    va, te = load_split('train_val', device), load_split('val', device)

    p5 = [x.numpy() for x in predict(load(5, MODEL_5, device), te, device)]
    m10 = load(10, MODEL_10, device)
    p10 = [x.numpy() for x in predict(m10, te, device)]
    fde, ade, maxd, prob, off = p10
    N = len(fde)

    print('== val 上的结果 ==')
    show('M=5（原模型，5 条）', summary(*p5))
    show('A: M=10，全部 10 条', summary(*p10))

    # B：按概率选前 5 条
    top5 = np.argsort(-prob, axis=1)[:, :5]
    show('B: M=10，按概率选前 5 条', summary(*p10, keep=top5))

    # B'：先按道路合理性调整概率，再选前 5 条（λ 在 train_val 上选）
    v_fde, v_ade, v_maxd, v_prob, v_off = [x.numpy() for x in predict(m10, va, device)]
    def miss_after_rerank(prob_, off_, maxd_, lam):
        k = np.argsort(-(prob_ * np.exp(-lam * off_)), axis=1)[:, :5]
        return (np.take_along_axis(maxd_, k, 1).min(1) > 2).mean()
    lam = min(LAMBDAS, key=lambda l: miss_after_rerank(v_prob, v_off, v_maxd, l))
    top5_r = np.argsort(-(prob * np.exp(-lam * off)), axis=1)[:, :5]
    show(f"B': 道路调整后选前 5 条（λ = {lam}）", summary(*p10, keep=top5_r))

    # 随机选 5 条：衡量 B 的排序能力比"瞎选"好多少
    rng = np.random.default_rng(0)
    rand = [summary(*p10, keep=np.stack([rng.permutation(10)[:5] for _ in range(N)]))
            for _ in range(N_RANDOM)]
    show('随机选 5 条（20 次平均）', {k: np.mean([r[k] for r in rand]) for k in rand[0]})

    # C：Oracle 选最好的 5 条。注意：对 min 类指标，它和"全部 10 条"完全相同，
    # 因为最好的那一条一定在最好的 5 条里。这里单独列出以说明这一点。
    oracle = np.argsort(maxd, axis=1)[:, :5]
    show('C: Oracle 选最好的 5 条（上界）', summary(*p10, keep=oracle))


if __name__ == '__main__':
    main()
