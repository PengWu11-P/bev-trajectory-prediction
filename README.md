# Road-aware vehicle trajectory prediction on nuScenes

How much does a bird’s-eye view (BEV) add when we already know a vehicle’s speed, acceleration and yaw rate? This project predicts **six seconds of motion** for one target vehicle and compares a motion-only network with a network that also sees the map and nearby traffic.

| Successful Prediction | Failure Case |
|:---:|:---:|
| ![One candidate follows the vehicle around a right bend](results/success.gif) | ![The vehicle turns left while all five candidates continue roughly straight](results/failure.gif) |
| **Val #1925** · One path stays within 2 m at every sampled time. Its endpoint error is **0.52 m**, compared with **7.12 m** for the single-path model. | **Val #1989** · All five paths miss the left turn. Even the closest endpoint is **17.86 m** away. The single-path model misses by **20.32 m**. |

The white line traces the observed motion. Thicker predictions have higher model probabilities. These two selected examples use seed 0 without a road penalty. The best endpoint is identified after observing the future, so it can differ from the highest-ranked prediction.

## Findings

On 9,041 nuScenes validation examples, single-trajectory endpoint error fell from **11.21 m** at constant velocity to **9.37 m** with learned kinematics and **9.07 m** with the raster (seed 0).

| Five candidates, mean over seeds 0–2 | minADE (m) | minFDE (m) | Miss rate | Raster off-road rate |
|---|---:|---:|---:|---:|
| Kinematics only | 1.85 | 4.06 | 75.8% | 11.9% |
| Kinematics + BEV | 1.77 | 3.73 | 75.5% | 7.2% |
| Kinematics + BEV + road loss (w = 5) | 1.74 | 3.67 | 75.2% | 5.3% |

- **Road compliance improved more than endpoint accuracy.** Adding BEV cut minFDE by 8.1% and the raster off-road rate by 39.5% relative to the state-only model.
- **Coverage limits the miss rate.** Of 6,260 misses after selecting the five most likely of ten predictions, 5,573 remained misses even with all ten. Road-aware selection reduced the retained candidates’ off-road rate from 6.2% to 1.3%.
- **The raster has a boundary.** An independent check using nuScenes drivable-area polygons, including points outside the raster, found a decrease from 10.2% to 7.6% with the road loss (seed 0).

[Per-run scores and sample standard deviations](results/summary.csv) · [Ranking and miss analysis](results/feedback.txt) · [Map check](results/map_check.txt)

<details>
<summary>Six more validation examples</summary>

![Six validation examples comparing five orange candidates, a magenta single prediction and the white observed trajectory](results/multimodal_cases.png)

The top row shows cases where a low-probability alternative can be close to the observed endpoint. The bottom row shows failures in distance and turn direction. These are selected examples from the unconstrained five-mode model, not a random sample.

</details>

### Run provenance

For the five-mode road-loss model, the available seed-2 log stopped at epoch 2. We reran that seed on CPU for 20 epochs and selected epoch 15 by train_val minADE. Seeds 0 and 1 use the original Apple MPS runs. This mixed-device estimate is a replication, not an exact reconstruction of the original three runs. See the [seed-2 learning curve](results/seed2.csv). All rows in the summary were evaluated on CPU using the same validation set.

## How the predictor works

```mermaid
flowchart TD
    A[BEV raster] --> B[Frozen ResNet18]
    B --> C[Residual head]
    D[Vehicle state] --> C
    D --> E[Constant velocity]
    C --> F[Add predicted offsets]
    E --> F
    A --> G[Road distance field]
    G --> H[Road penalty during training]
    F --> H
    F --> I[Rank candidate trajectories]
    G --> I
    C -->|Mode scores| I
```

### Model and evaluation

A frozen ImageNet ResNet18 encodes a 250 × 250 agent-centered raster covering 40 m ahead, 10 m behind and 25 m on each side. A 256-unit hidden layer combines the 512 visual features with three motion variables. Each mode predicts 12 offsets from a constant-velocity trajectory at 0.5 s intervals. Multimodal heads start from k-means residual anchors. The closest mode by ADE receives regression supervision and its index supervises the classification head.

The optional training loss penalizes distance beyond a 0.5 m road tolerance. At inference, a mode’s probability is multiplied by an exponential penalty based on its worst road violation. Reranking changes which trajectories survive a top-k cut.

- **minADE / minFDE** independently select the lowest mean / final Euclidean error among the retained candidates.
- **Miss rate** counts examples where every candidate exceeds 2 m error at least once.
- **Raster off-road rate** counts candidates with any in-view point more than 0.5 m outside the raster road mask. It ignores out-of-view points. The map-based check uses vector polygons instead.

The inputs are ground-truth annotations and HD maps. This experiment does not assess perception errors, collisions or traffic signals. Results use the public validation split, not the hidden leaderboard test set.

## Setup

Use Python 3.11 from the repository root. The requirements record the local experiment versions. PyTorch selects CUDA, Apple MPS or CPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The CPU tests need no dataset. For training, obtain [nuScenes](https://www.nuscenes.org/nuscenes) v1.0-trainval metadata and maps, including map expansion v1.3, under the dataset terms. Place the version directory at `data/nuscenes/v1.0-trainval/` and map expansion files at `data/nuscenes/maps/expansion/`. Keep the prediction split metadata under the version directory. Raw camera and lidar samples are not used.

## Reproduce the experiments

1. Build the three splits and cache frozen features and road distance fields. Allow about 16 GB for these generated arrays in addition to the source data. The first feature extraction downloads ImageNet weights.

```bash
python src/preprocess_full.py
python src/cache_features.py
python src/cache_distance.py
```

2. Train the main models and evaluate them. Each finished training run replaces its matching local checkpoint. Use a separate working directory for a new experiment if you want to retain an earlier run. Training uses 32,186 examples, checkpoint and reranking selection use 8,560 train_val examples, and final evaluation uses 9,041 val examples. Results may vary by device.

```bash
bash reproduce.sh
```

For a smaller run after caching, train only the two five-mode BEV heads and compare their map violations.

```bash
python src/train_road.py --modes 5 --weight 0 --seed 0
python src/train_road.py --modes 5 --weight 5 --seed 0
python src/eval_map_offroad.py
```

3. Evaluate without retraining. With all caches and checkpoints present, this command writes new outputs to `runs/evaluation/` and leaves the reference results intact.

```bash
bash evaluate.sh
```

For the CSV alone, run `python src/eval_summary.py`. Blank fields mean that the metric was not calculated for that row. The fixed baseline adds the same five training-set residual anchors to each vehicle’s constant-velocity path. The mean and sample standard deviation rows summarize three seeds. Adjusted columns use the top-1 tuning objective.

4. Rerun individual analyses or generate figures.

```bash
python src/eval_feedback.py 1 2 3 4
python src/plot_cases.py
python src/make_traj_gif.py --idx 1925 1989
```

The animation command uses zero-based validation indices and writes `figures/traj_1925.gif` and `figures/traj_1989.gif`, shown above as `success.gif` and `failure.gif`.

The four analysis sections cover state-only comparisons, top-k selection, miss decomposition and field-of-view coverage. The top-five reranking experiment selects the penalty on train_val by miss rate. The training script selects it by top-1 FDE. For the adjusted top five, the same road-adjusted scores select the subset and its top prediction. On seed 0, top-1 FDE is 9.75 m after reranking versus 9.74 m before. The main improvement is road compliance.

The diagnostic oracle keeps the five modes with the lowest peak errors using the ground truth. This preserves the best-of-ten miss rate. It can drop the trajectory with the lowest ADE or FDE. Oracle top-1 reports the best FDE in the retained set.

## Code guide

| Files under src/ | Purpose |
|---|---|
| preprocess_full.py, dataset.py, models.py | Raster generation, loading and image encoder |
| cache_features.py, cache_distance.py | Frozen visual features and drivable-area distances |
| train_state_only.py, train_road.py | Matched baselines, road-aware training and metrics |
| eval_summary.py, eval_feedback.py, eval_topk.py, eval_map_offroad.py | Baselines, aggregate scores, ranking, failures and polygon checks |
| plot_cases.py, make_traj_gif.py | Qualitative examples and animations |
| preprocess.py, train.py, train_cached.py, cache_spatial.py, train_spatial.py | Earlier experiments and ablations with separate settings |

Data, cached features and checkpoints stay local. The training commands regenerate the required weights.
