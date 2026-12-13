"""
预处理：为 mini_train / mini_val 中的每个样本生成 BEV 栅格图、未来轨迹和车辆状态，
存成 .npy 文件，供训练时直接读取。

"""
import os
import numpy as np
from nuscenes import NuScenes
from nuscenes.prediction import PredictHelper
from nuscenes.eval.prediction.splits import get_prediction_challenge_split
from nuscenes.prediction.input_representation.static_layers import StaticLayerRasterizer
from nuscenes.prediction.input_representation.agents import AgentBoxesWithFadedHistory
from nuscenes.prediction.input_representation.interface import InputRepresentation
from nuscenes.prediction.input_representation.combinators import Rasterizer

DATAROOT = 'data/nuscenes'
OUT_DIR = 'data/processed'
FUTURE_SECONDS = 6      # 预测未来 6 秒，2Hz 下共 12 个点
HISTORY_SECONDS = 1     # BEV 图中渐隐历史的长度


def agent_state(helper, inst, sample):
    """目标车当前的速度、加速度、转向角速度。缺失值（如第一帧没有历史）记为 0。"""
    v = helper.get_velocity_for_agent(inst, sample)
    a = helper.get_acceleration_for_agent(inst, sample)
    h = helper.get_heading_change_rate_for_agent(inst, sample)
    return np.nan_to_num(np.array([v, a, h], dtype=np.float32))


def process_split(split, helper, raster):
    tokens = get_prediction_challenge_split(split, dataroot=DATAROOT)
    images, futures, states, kept = [], [], [], []

    for i, token in enumerate(tokens):
        inst, sample = token.split('_')
        future = helper.get_future_for_agent(inst, sample, seconds=FUTURE_SECONDS,
                                             in_agent_frame=True)
        if future.shape != (2 * FUTURE_SECONDS, 2):   # 未来不足 6 秒的样本跳过
            continue

        img = raster.make_input_representation(inst, sample)
        images.append(img.astype(np.uint8))
        futures.append(future.astype(np.float32))
        states.append(agent_state(helper, inst, sample))
        kept.append(token)

        if (i + 1) % 50 == 0:
            print(f'{split}: {i + 1}/{len(tokens)}')

    np.save(os.path.join(OUT_DIR, f'{split}_images.npy'), np.stack(images))
    np.save(os.path.join(OUT_DIR, f'{split}_futures.npy'), np.stack(futures))
    np.save(os.path.join(OUT_DIR, f'{split}_states.npy'), np.stack(states))
    np.save(os.path.join(OUT_DIR, f'{split}_tokens.npy'), np.array(kept))
    print(f'{split}: 保存了 {len(kept)} 个样本（共 {len(tokens)} 个）')


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    nusc = NuScenes('v1.0-mini', dataroot=DATAROOT, verbose=False)
    helper = PredictHelper(nusc)
    raster = InputRepresentation(
        StaticLayerRasterizer(helper),
        AgentBoxesWithFadedHistory(helper, seconds_of_history=HISTORY_SECONDS),
        Rasterizer(),
    )
    for split in ['mini_train', 'mini_val']:
        process_split(split, helper, raster)


if __name__ == '__main__':
    main()
