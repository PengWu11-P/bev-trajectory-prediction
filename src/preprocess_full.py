"""Render the official prediction splits. Optional arguments select specific splits."""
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
FUTURE_SECONDS = 6      # Twelve future samples at 2 Hz.
HISTORY_SECONDS = 1     # Seconds of faded history.
IMG_SIZE = 250          # Downsample to 0.2 m per pixel.


def agent_state(helper, inst, sample):
    """Speed, acceleration and yaw rate with zero fallback for missing history."""
    v = helper.get_velocity_for_agent(inst, sample)
    a = helper.get_acceleration_for_agent(inst, sample)
    h = helper.get_heading_change_rate_for_agent(inst, sample)
    return np.nan_to_num(np.array([v, a, h], dtype=np.float32))


def collect_targets(split, helper):
    """Keep instances with all 12 future positions."""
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
    print(f'{split}: total {len(tokens)} samples, kept {len(kept)}', flush=True)
    return kept, np.stack(futures), np.stack(states)


def process_split(split, helper, raster):
    kept, futures, states = collect_targets(split, helper)
    np.save(os.path.join(OUT_DIR, f'{split}_futures.npy'), futures)
    np.save(os.path.join(OUT_DIR, f'{split}_states.npy'), states)
    np.save(os.path.join(OUT_DIR, f'{split}_tokens.npy'), np.array(kept))

    # Stream images to disk instead of stacking all rasters in memory.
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
            print(f'{split}: {i + 1}/{len(kept)}  elapsed {elapsed / 60:.1f} min  '
                  f'remaining {remaining / 60:.1f} min', flush=True)

    images.flush()
    del images
    print(f'{split}: done, elapsed {(time.time() - start) / 60:.1f} min', flush=True)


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
