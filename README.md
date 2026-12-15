# Shift and Drift

A closed-loop planning benchmark built on nuPlan that tests planners under **shift** (zero-shot generalization to new cities, using the DeepScenario data)
and **drift** (perturbed ego dynamics), plus a toolkit for converting the DeepScenario data to the nuPlan format.

## Overview

1. **Data conversion (`data_converter`)**: creates the benchmark data (nuPlan `.db` files and maps) from the DeepScenario dataset.
   It is independent of the benchmark code and only needed if you want to regenerate the data.
2. **Evaluation (`shift_and_drift`)**: a Hydra plugin for the nuPlan devkit. Like [interPlan](https://github.com/mh0797/interPlan), it is generic:
   it ships the scenarios, metric thresholds and the perturbed ego dynamics, and you plug in your own nuPlan planner.
   It covers three settings:

| Setting | Data | Ego dynamics | Section |
|---|---|---|---|
| **Shift** | Shift & Drift (DeepScenario) | nominal | [Shift](#shift-zero-shot-generalization) |
| **Drift** | nuPlan | perturbed | [Drift](#drift-perturbed-dynamics) |
| **Shift & Drift** | Shift & Drift (DeepScenario) | perturbed | [Shift & Drift](#shift--drift-combined) |

---

## Setup

```bash
conda create -n shift_drift python=3.10 -y
conda activate shift_drift

# This package
pip install -e .
```

**For data conversion**, install bevad-sim (data interface library) and the converter extras:

```bash
git clone https://github.com/dmholtz/bevad.git /path/to/bevad
pip install --no-deps -e /path/to/bevad/bevad-sim
pip install -e ".[convert]"
```

**For evaluation**, install the nuPlan devkit and your planner (it is not a dependency of this repo):

```bash
git clone https://github.com/motional/nuplan-devkit.git /path/to/nuplan-devkit
pip install -e /path/to/nuplan-devkit
```

---

## 1. Data Conversion

### What It Does

The converter transforms DeepScenario driving data (stored as parquet files) into the NuPlan database format (.db files) with associated HD maps (.gpkg files). This enables using DeepScenario data with NuPlan's training and evaluation pipelines.

### Data Flow

```
DeepScenario Data (12.5 Hz)
    │
    ├── annotations.parquet  (agent states, types, positions)
    ├── frames.parquet       (timestamps, frame IDs)
    └── map.xodr             (OpenDRIVE map)
    │
    ▼
┌─────────────────────────────────────────────┐
│          Conversion Pipeline                 │
│                                             │
│  1. Load & Parse DeepScenario Data          │
│  2. Select Ego Vehicles (min velocity: 1m/s)│
│  3. Interpolate 12.5Hz → 20Hz               │
│  4. Compute Routes from Lane Positions      │
│  5. Generate NuPlan Database & Map          │
│  6. Post-process (filter, routes, maps)     │
└─────────────────────────────────────────────┘
    │
    ▼
NuPlan Format (20 Hz)
    │
    ├── {city}/{city_abbrev}_{episode_id}.db
    │   ├── ego_pose, lidar_pc, lidar_box
    │   ├── track, scene, scenario_tag
    │   └── category, log
    │
    └── maps/{city}/1.0.0/map.gpkg
        ├── lane, lane_connector
        ├── intersection, road_block
        └── crosswalk, connectivity
```

### Quick Start

```bash
# Full conversion (all episodes, auto-detects CPU cores)
python data_converter/main.py \
    --input /path/to/deepscenario_data \
    --output ./my_output/data \
    --maps ./my_output/maps
```

#### CLI Reference

| Argument | Default | Description |
|---|---|---|
| `--input` | *(required)* | DeepScenario data root directory |
| `--output` | `./output/data` | Output directory for DB files |
| `--maps` | `./output/maps` | Output directory for map files |
| `--num-processes` | auto | Number of parallel workers |
| `--max-databases` | unlimited | Stop after creating N databases |
| `--debug-sample` | — | Run a single sample in debug mode |
| `--log-level` | `ERROR` | Logging level: DEBUG, INFO, WARNING, ERROR |
| `--no-postprocess` | — | Skip post-processing corrections |

### Input Requirements

DeepScenario data should be organized as:

```
deepscenario_data/
├── {location}/
│   ├── map.xodr
│   └── release/
│       └── data/
│           ├── annotations/
│           │   └── *.parquet
│           └── data_meta.json
```

### Output Format

Each converted scenario produces:

- **Database file** (`{city_abbrev}_{hash}_{frame}_{idx}.db`): SQLite database with NuPlan schema containing ego states, agent tracks, and scenario metadata
- **Map file** (`maps/{city}/1.0.0/map.gpkg`): GeoPackage HD map with lanes, intersections, and connectivity

---

## 2. Evaluation

All settings use `shift_and_drift/run_simulation.py` in place of nuPlan's `run_simulation.py`. It is nuPlan's script with the Shift & Drift configs added to the Hydra search path,
so every nuPlan override works as usual (e.g. `worker.threads_per_node=16`, `scenario_filter.limit_total_scenarios=10`, `number_of_gpus_allocated_per_simulation=0.25`).
Run it from the repository root, or as `python -m shift_and_drift.run_simulation` from anywhere after `pip install -e .`.

### Plugging in your planner

Any planner that works in nuPlan works here. In *your* project you need:

**a) A planner config** that Hydra can find, e.g. `my_project/config/planner/my_planner.yaml`:

```yaml
my_planner:
  _target_: my_project.planner.MyPlanner     # an AbstractPlanner subclass
  _convert_: 'all'
  checkpoint_path: ???
```

Add the config location with `hydra.searchpath` (a `pkg://` package or a directory; the Shift & Drift and nuPlan configs are appended automatically) and select it with `planner=my_planner`:

```bash
python shift_and_drift/run_simulation.py ... \
    planner=my_planner planner.my_planner.checkpoint_path=/path/to/ckpt \
    "hydra.searchpath=[pkg://my_project.config]"
```

**b) (Action-based planners only)** Planners that output actions instead of trajectories need an ego controller that matches their trajectory class.
Select it with `ego_controller=<name>` from your own config directory. Planners that return trajectories use nuPlan's default controller and need nothing else.

The commands below use `planner=<your_planner>` and omit the `hydra.searchpath` override for brevity.

### Shift: zero-shot generalization

Evaluate your planner on the Shift & Drift data, the output of the [converter](#1-data-conversion): a folder with the `.db` files (one subfolder per city is fine, they are found recursively) and a folder with the maps.

```bash
export SHIFT_DRIFT_DATA_ROOT=/path/to/output/data
export SHIFT_DRIFT_MAPS_ROOT=/path/to/output/maps
export NUPLAN_EXP_ROOT=./eval_output          # where results are written

python shift_and_drift/run_simulation.py \
    +simulation=shift_and_drift_nonreactive \
    planner=<your_planner> \
    experiment_name=shift_my_planner
```

| `+simulation=` | Agents | Based on |
|---|---|---|
| `shift_and_drift_nonreactive` | replayed from the log | nuPlan `closed_loop_nonreactive_agents` |
| `shift_and_drift_reactive` | IDM-controlled | nuPlan `closed_loop_reactive_agents` |

Both use the Shift & Drift scenarios (`scenario_filter=shift_and_drift`), adapted metric thresholds, and nuPlan's default two-stage controller (LQR tracker + kinematic bicycle model).

#### Results: zero-shot generalization performance

*Comparison of planners on the standard nuPlan validation set (Val14) versus our proposed semantic shift benchmark.*

| Method | nuPlan Val14 | Cities: All | SIFI | MUC | STR | BER | SFO | DAC | DDC | EIC | EMP | PER | NCR | SLC | TTC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Non-Reactive** | | | | | | | | | | | | | | | |
| Log | 96.39 | 90.71 | 88.35 | 90.00 | 96.95 | 85.03 | 93.97 | 100.00 | 94.83 | 90.77 | 99.83 | 99.13 | 100.00 | 99.97 | 90.77 |
| PDM-Closed | 92.84 | 48.07 | 27.22 | 57.02 | 59.59 | 54.58 | 77.77 | 98.81 | 99.11 | 72.17 | 66.67 | 50.21 | 89.25 | 99.99 | 77.75 |
| PlanTF | 84.27 | 34.00 | 28.84 | 29.24 | 40.58 | 44.14 | 40.28 | 98.81 | 98.77 | 78.93 | 52.36 | 36.22 | 86.04 | 99.98 | 78.34 |
| PLUTO | 92.88 | 36.74 | 11.94 | 45.57 | 55.44 | 61.98 | 59.53 | 99.82 | 99.51 | 69.89 | 52.69 | 39.14 | 88.98 | 99.99 | 80.91 |
| Diffusion planner | 89.87 | 37.49 | 49.16 | 21.50 | 31.57 | 26.57 | 36.80 | 97.63 | 97.29 | 61.92 | 63.28 | 48.65 | 78.93 | 99.97 | 74.11 |
| CaRL | 93.87 | 72.57 | 73.51 | 57.59 | 72.73 | 73.33 | 86.47 | 99.74 | 97.03 | 77.66 | 91.37 | 83.29 | 89.25 | 99.98 | 78.08 |
| **Reactive** | | | | | | | | | | | | | | | |
| Log | 82.02 | 71.63 | 66.61 | 78.36 | 68.50 | 58.22 | 88.75 | 100.00 | 94.83 | 90.77 | 99.83 | 99.13 | 78.25 | 99.97 | 73.35 |
| PDM-Closed | 92.12 | 49.95 | 25.27 | 60.72 | 65.45 | 55.40 | 84.05 | 97.80 | 98.94 | 72.08 | 67.85 | 53.03 | 90.10 | 99.99 | 80.29 |
| PlanTF | 76.95 | 49.44 | 42.57 | 38.22 | 55.98 | 57.47 | 68.90 | 96.70 | 95.35 | 83.08 | 75.21 | 58.71 | 83.76 | 99.99 | 76.31 |
| PLUTO | 92.06 | 63.03 | 50.27 | 62.69 | 66.42 | 76.83 | 88.28 | 99.91 | 99.09 | 83.22 | 82.58 | 60.57 | 89.33 | 99.99 | 80.67 |
| Diffusion planner | 82.80 | 49.39 | 48.28 | 34.30 | 62.59 | 41.36 | 59.00 | 89.84 | 94.54 | 69.03 | 90.10 | 74.33 | 71.99 | 99.99 | 66.92 |
| CaRL | 93.12 | 70.27 | 61.19 | 68.90 | 76.04 | 74.29 | 87.67 | 99.83 | 96.61 | 74.78 | 93.23 | 84.12 | 84.43 | 99.99 | 77.74 |

SIFI, MUC, STR, BER, SFO: Sindelfingen, Munich, Stuttgart, Berlin, San Francisco. DAC, DDC, EIC, EMP, PER, NCR, SLC, TTC: drivable area compliance, driving direction compliance, ego is comfortable, ego is making progress, ego progress along expert route, no at-fault collisions, speed limit compliance, time to collision within bound.

### Drift: perturbed dynamics

Drift tests robustness to noise in the ego dynamics on the standard nuPlan benchmark.
The benchmark provides a perturbed motion model that adds noise to the acceleration and steering-rate commands of the ego vehicle.
It is a drop-in replacement for the `motion_model` of any ego controller, so it works with your planner's controller, whether it is a trajectory tracker or an action-based one.
Swap it in with a Hydra group override, here on nuPlan Val14 with nuPlan's own challenge config:

```bash
export NUPLAN_DATA_ROOT=/path/to/nuplan          # contains nuplan-v1.1/trainval
export NUPLAN_MAPS_ROOT=/path/to/nuplan-v1.1/maps
export NUPLAN_EXP_ROOT=./eval_output

python shift_and_drift/run_simulation.py \
    +simulation=closed_loop_nonreactive_agents \
    planner=<your_planner> \
    scenario_builder=nuplan \
    scenario_filter=val14 \
    ego_controller/motion_model=perturbed_kinematic_bicycle \
    ego_controller.motion_model.noise_mode=ou \
    ego_controller.motion_model.noise_level=high \
    ego_controller.motion_model.noise_seed=42 \
    experiment_name=drift_my_planner
```

Use `+simulation=closed_loop_reactive_agents` for the reactive setting. The `val14` scenario filter is included in this repo (copied from [Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner), see the [LICENSE](LICENSE)), since the nuPlan devkit does not ship it.

If you prefer to fix the perturbed model in your own controller config instead, add it to the defaults list:

```yaml
# my_project/config/ego_controller/my_controller_perturbed.yaml
_target_: my_project.controller.MyController
_convert_: 'all'

defaults:
  - motion_model: perturbed_kinematic_bicycle
```

| Option (`ego_controller.motion_model.`) | Values | Description |
|---|---|---|
| `noise_mode` | `gaussian`, `ou` | `gaussian`: i.i.d. noise each step. `ou`: temporally correlated Ornstein-Uhlenbeck noise |
| `noise_level` | `low`, `medium`, `high` | Preset intensity, see table below |
| `noise_seed` | int | Random seed, `-1` for a random one |
| `accel_std`, `steer_std` | float | Optional, override the std of the preset |

| Level | Accel std (m/s²) | Steer-rate std (rad/s) |
|---|---|---|
| `low` | 0.5 | 0.1 |
| `medium` | 1.0 | 0.2 |
| `high` | 1.5 | 0.3 |

The experiment name is not tagged automatically, so use `experiment_name` to keep perturbed and unperturbed runs apart.

#### Results: nuPlan noise robustness

Subscripts are the standard deviation over 3 seeds.

| Method | Val14 | AWGN (Low) | AWGN (Mid) | AWGN (High) | OU (Low) | OU (Mid) | OU (High) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Non-Reactive** | | | | | | | |
| PDM-Closed | 92.84 | 90.92<sub>0.60</sub> | 87.21<sub>2.73</sub> | 76.46<sub>3.29</sub> | 88.49<sub>2.87</sub> | 80.05<sub>3.36</sub> | 70.45<sub>3.54</sub> |
| PlanTF | 84.27 | 83.02<sub>1.23</sub> | 68.83<sub>0.96</sub> | 51.97<sub>2.93</sub> | 79.29<sub>1.27</sub> | 54.46<sub>2.33</sub> | 42.69<sub>0.99</sub> |
| PLUTO | 92.88 | 90.39<sub>2.08</sub> | 79.77<sub>3.59</sub> | 67.87<sub>2.19</sub> | 87.76<sub>0.66</sub> | 72.08<sub>2.74</sub> | 63.39<sub>2.65</sub> |
| Diffusion planner | 89.87 | 87.22<sub>0.61</sub> | 77.52<sub>5.28</sub> | 63.40<sub>7.53</sub> | 84.31<sub>2.48</sub> | 68.03<sub>7.14</sub> | 52.90<sub>7.52</sub> |
| CaRL | 93.87 | 93.31<sub>0.30</sub> | 92.23<sub>0.86</sub> | 88.40<sub>3.04</sub> | 93.19<sub>0.30</sub> | 92.39<sub>0.77</sub> | 87.08<sub>4.89</sub> |
| **Reactive** | | | | | | | |
| PDM-Closed | 92.12 | 90.67<sub>0.97</sub> | 88.01<sub>1.03</sub> | 76.46<sub>2.39</sub> | 89.96<sub>1.57</sub> | 81.93<sub>1.97</sub> | 70.24<sub>4.89</sub> |
| PlanTF | 76.95 | 73.97<sub>1.77</sub> | 64.96<sub>1.77</sub> | 55.12<sub>1.56</sub> | 70.06<sub>0.45</sub> | 55.90<sub>2.76</sub> | 38.70<sub>7.06</sub> |
| PLUTO | 92.06 | 85.96<sub>2.95</sub> | 82.73<sub>1.01</sub> | 72.60<sub>2.84</sub> | 84.03<sub>1.33</sub> | 74.61<sub>4.86</sub> | 63.97<sub>3.58</sub> |
| Diffusion planner | 82.80 | 81.22<sub>0.50</sub> | 75.44<sub>2.03</sub> | 65.59<sub>3.94</sub> | 79.69<sub>1.04</sub> | 68.78<sub>3.09</sub> | 56.52<sub>4.89</sub> |
| CaRL | 93.12 | 92.97<sub>0.33</sub> | 92.07<sub>1.03</sub> | 88.30<sub>2.54</sub> | 92.54<sub>0.38</sub> | 91.14<sub>1.56</sub> | 85.76<sub>5.64</sub> |

### Shift & Drift: combined

The combined setting runs the Shift & Drift data with the perturbed dynamics, i.e. the Shift command with the perturbed motion model from the Drift section:

```bash
python shift_and_drift/run_simulation.py \
    +simulation=shift_and_drift_nonreactive \
    planner=<your_planner> \
    ego_controller/motion_model=perturbed_kinematic_bicycle \
    ego_controller.motion_model.noise_mode=ou \
    ego_controller.motion_model.noise_level=high \
    ego_controller.motion_model.noise_seed=42 \
    experiment_name=shift_drift_my_planner
```

#### Results: Shift & Drift noise robustness

Subscripts are the standard deviation over 3 seeds.

| Method | Base | AWGN (Low) | AWGN (Mid) | AWGN (High) | OU (Low) | OU (Mid) | OU (High) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Non-Reactive** | | | | | | | |
| PDM-Closed | 48.07 | 46.91<sub>0.40</sub> | 44.90<sub>2.75</sub> | 41.37<sub>1.95</sub> | 45.74<sub>0.31</sub> | 43.46<sub>0.37</sub> | 40.93<sub>1.67</sub> |
| PlanTF | 34.00 | 31.92<sub>1.19</sub> | 29.76<sub>4.53</sub> | 29.23<sub>0.97</sub> | 31.93<sub>0.35</sub> | 27.61<sub>1.88</sub> | 23.07<sub>1.70</sub> |
| PLUTO | 36.74 | 35.47<sub>1.17</sub> | 32.04<sub>2.06</sub> | 30.66<sub>3.01</sub> | 32.01<sub>3.80</sub> | 31.53<sub>1.80</sub> | 29.77<sub>2.03</sub> |
| Diffusion planner | 37.49 | 36.82<sub>0.35</sub> | 35.67<sub>1.98</sub> | 32.97<sub>1.75</sub> | 35.91<sub>0.84</sub> | 33.26<sub>1.79</sub> | 30.03<sub>2.82</sub> |
| CaRL | 72.57 | 70.69<sub>0.27</sub> | 70.09<sub>1.18</sub> | 69.57<sub>0.93</sub> | 70.44<sub>0.33</sub> | 69.89<sub>0.50</sub> | 68.63<sub>1.00</sub> |
| **Reactive** | | | | | | | |
| PDM-Closed | 49.95 | 48.92<sub>0.98</sub> | 48.72<sub>0.83</sub> | 46.79<sub>1.60</sub> | 49.05<sub>1.14</sub> | 48.20<sub>3.35</sub> | 44.96<sub>1.38</sub> |
| PlanTF | 49.44 | 48.39<sub>0.64</sub> | 46.91<sub>2.09</sub> | 45.61<sub>2.14</sub> | 46.38<sub>1.60</sub> | 44.05<sub>3.13</sub> | 37.51<sub>3.28</sub> |
| PLUTO | 63.03 | 62.38<sub>1.91</sub> | 62.03<sub>2.11</sub> | 60.93<sub>0.60</sub> | 60.26<sub>2.66</sub> | 59.91<sub>3.01</sub> | 55.10<sub>1.98</sub> |
| Diffusion planner | 49.39 | 49.34<sub>0.29</sub> | 48.04<sub>1.13</sub> | 46.61<sub>1.66</sub> | 48.66<sub>0.61</sub> | 47.38<sub>2.24</sub> | 43.15<sub>3.23</sub> |
| CaRL | 70.27 | 69.91<sub>0.55</sub> | 69.02<sub>0.60</sub> | 67.88<sub>0.49</sub> | 69.59<sub>0.43</sub> | 68.18<sub>0.56</sub> | 67.08<sub>0.80</sub> |

### Reading results

Results are written to `$NUPLAN_EXP_ROOT/exp/<experiment_name>/<job_name>/<timestamp>` and can be opened in nuBoard. For a table of the per-metric scores:

```bash
python scripts/read_results.py $NUPLAN_EXP_ROOT/exp/<experiment_name>/<job_name>/<timestamp>
```

---

## Citation

If you use this toolkit in your research, please cite:

```bibtex
@INPROCEEDINGS{11776049,
  author={Canevaro, Alessandro and Yu, Hang and Schmidt, Julian and Li, Peizheng and Lindner, Silvan and Stork, Wilhelm and Martius, Georg and Jordan, Julian},
  booktitle={2026 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)}, 
  title={Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust Autonomous Driving Motion Planning}, 
  year={2026},
  volume={},
  number={},
  pages={11385-11392},
  keywords={Modeling;Printing;Tracking;Training;Vehicles;Safety;Noise;Arrays;Simulation;Measurement},
  doi={10.1109/IROS61738.2026.11776049}}
```

## License

This project is licensed under the MIT License. 
Note that it includes third-party components that are subject to their own license terms. 
See the LICENSE file for details.
