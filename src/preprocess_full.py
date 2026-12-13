"""
预处理（完整数据集 v1.0-trainval）：
为 train / train_val / val 中的每个样本生成 BEV 栅格图（缩小到 250x250）、未来轨迹和车辆状态。
图片边生成边写入硬盘，不会占满内存。

在项目根目录（traj-prediction/）下运行：
    python src/preprocess_full.py            # 依次处理三个划分
    python src/preprocess_full.py val        # 只处理指定的划分
"""
import os
import sys
import time
import numpy as np
import cv2
from nuscenes import NuScenes
from nuscenes.prediction import PredictHelper
from nuscenes.eval.prediction.splits import get_prediction_challenge_split
from nuscenes.prediction.input_representation.static_layers import StaticLayerRasterizer
from nuscenes.prediction.input_representation.agents import AgentBoxesWithFadedHistory
from nuscenes.prediction.input_representation.interface import InputRepresentation
from nuscenes.prediction.input_representation.combinators import Rasterizer

DATAROOT = 'data/nuscenes'
VERSION = 'v1.0-trainval'
SPLITS = ['val', 'train_val', 'train']
OUT_DIR = 'data/processed_full'
FUTURE_SECONDS = 6      # 预测未来 6 秒，2Hz 下共 12 个点
HISTORY_SECONDS = 1     # BEV 图中渐隐历史的长度
IMG_SIZE = 250          # 500x500 缩小到 250x250，每个像素代表 0.2 米


def agent_state(helper, inst, sample):
    """目标车当前的速度、加速度、转向角速度。缺失值（如第一帧没有历史）记为 0。"""
    v = helper.get_velocity_for_agent(inst, sample)
    a = helper.get_acceleration_for_agent(inst, sample)
    h = helper.get_heading_change_rate_for_agent(inst, sample)
    return np.nan_to_num(np.array([v, a, h], dtype=np.float32))


def collect_targets(split, helper):
    """第一遍：只取未来轨迹和车辆状态（很快），筛掉未来不足 6 秒的样本。"""
    tokens = get_prediction_challenge_split(split, dataroot=DATAROOT)
    kept, futures, states = [], [], []
    for token in tokens:
        inst, sample = token.split('_')
        future = helper.get_future_for_agent(inst, sample, seconds=FUTURE_SECONDS,
                                             in_agent_frame=True)
        if future.shape != (2 * FUTURE_SECONDS, 2):
            continue
        kept.append(token)
        futures.append(future.astype(np.float32))
        states.append(agent_state(helper, inst, sample))
    print(f'{split}: 共 {len(tokens)} 个样本，保留 {len(kept)} 个', flush=True)
    return kept, np.stack(futures), np.stack(states)


def process_split(split, helper, raster):
    kept, futures, states = collect_targets(split, helper)
    np.save(os.path.join(OUT_DIR, f'{split}_futures.npy'), futures)
    np.save(os.path.join(OUT_DIR, f'{split}_states.npy'), states)
    np.save(os.path.join(OUT_DIR, f'{split}_tokens.npy'), np.array(kept))

    # 第二遍：生成 BEV 图，直接写进硬盘上预先开好的数组（memmap），不在内存里堆积
    images = np.lib.format.open_memmap(
        os.path.join(OUT_DIR, f'{split}_images.npy'), mode='w+',
        dtype=np.uint8, shape=(len(kept), IMG_SIZE, IMG_SIZE, 3))

    start = time.time()
    for i, token in enumerate(kept):
        inst, sample = token.split('_')
        img = raster.make_input_representation(inst, sample).astype(np.uint8)
        images[i] = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

        if (i + 1) % 500 == 0:
            elapsed = time.time() - start
            remaining = elapsed / (i + 1) * (len(kept) - i - 1)
            print(f'{split}: {i + 1}/{len(kept)}  已用 {elapsed / 60:.1f} 分钟  '
                  f'预计还需 {remaining / 60:.1f} 分钟', flush=True)

    images.flush()
    del images
    print(f'{split}: 完成，用时 {(time.time() - start) / 60:.1f} 分钟', flush=True)


def main():
    splits = sys.argv[1:] or SPLITS
    os.makedirs(OUT_DIR, exist_ok=True)
    nusc = NuScenes(VERSION, dataroot=DATAROOT, verbose=False)
    helper = PredictHelper(nusc)
    raster = InputRepresentation(
        StaticLayerRasterizer(helper),
        AgentBoxesWithFadedHistory(helper, seconds_of_history=HISTORY_SECONDS),
        Rasterizer(),
    )
    for split in splits:
        process_split(split, helper, raster)


if __name__ == '__main__':
    main()
