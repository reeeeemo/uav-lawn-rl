# Forestry Management

> This repo is still a WIP, and as such code may not be final. For a visual overview of the simulator, its design decisions, results and planned work see the [functional specification](https://reeeeemo.github.io/uav-lawn-rl/FUNCTIONAL_SPEC.html)

The pipeline for surveying a plot of land can involve substantial training, hiring time, and expenses for manual or FPV flights with a drone. This can also introduce the risk of estimates that miss key data points or damaged equipment under unknown environmental conditions. Repeating this work across new boundaries requires further planning and pilot time, while a cell-by-cell record of what was checked would make the survey easier to assess and repeat.

Construction and land development need to know which trees sit inside of a pad or right-of-way before cutting, and where potential wet areas exist for further environmental assessment. Owners who want to reshape a substantial amount of terrain also need the same inventory. Forestry in this case provides the location, type and counts of the trees. In applications such as flood response, where water is visible and which cells of the plot were never seen are also useful information.

The point of this work is to automate that survey pass so that manual effort and repeat-survey time can fall. Given a user-drawn boundary, the aircraft would autonomously produce an on-device report in three layers: trees, water and potential wet areas and wildlife, without requiring a human to review a continuous video stream.

Autonomy here means that the vehicle spends flight time on high-value cells: unseen areas, cells that have not been adequately checked, and detections that need another view. Confirmed geotagged objects can be treated as recorded, while the surrounding cell is assessed separately for coverage. The report accounts for each cell regardless of density.

## Current Status

This repository currently focuses on the **simulator and reinforcement-learning policy** for flight, obstacle avoidance, and area coverage. The complete forestry report described above is the longer-term goal; The repositorys for the simulated visualization in ROS2 / Gazebo will be posted here once I have completed the preliminary assessment.  

The current implementation includes:

- A vectorized quadrotor simulator with a rate controller, motor lag, and motor desaturation.
- A grid-based survey environment with simulated coverage sensing and a 48-sector LiDAR observation.
- PPO training with an obstacle-count curriculum.
- Per-episode mass and drag randomization of ±10% around the configured nominal values.
- Rollout trajectory, confidence-map, and LiDAR visualizations, plus optional gradient snapshots.

The current `train_drone.py` defaults to 100 parallel environments, 40 million timesteps, an initial obstacle cap of 15, and a maximum cap of 125.

## Training loop

```mermaid
flowchart LR
    A[Field, terrain, obstacles] --> B[Simulated sensors]
    B --> C[Policy observation]
    C --> D[PPO policy]
    D --> E[Thrust and body-rate commands]
    E --> F[Quadrotor dynamics]
    F --> G[Coverage, reward, termination]
    G --> D
```

The policy receives the simulated state, coverage-related information, and LiDAR ranges. It outputs normalized collective thrust and body-rate commands. The simulator advances the drone, while the decoupled custom environment updates coverage and rewards, and resets completed or failed episodes.

## Setup

Create and activate a Python environment, then install the dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

Use `python -m` with the intended environment so the packages are installed for the same Python interpreter that runs the simulator.

### Train a policy

From the repository root:

```powershell
python -m train_drone --seed 0 --envs 100 --examine_grad
```

`--examine_grad` is optional. A training run saves a policy archive and its `VecNormalize` statistics under `saved/`.

The archive and statistics are separate files: for a run named `RUN_ID`, they are `saved/RUN_ID.zip` and `saved/RUN_ID/vec_normalize.pkl`.

### Test a policy

To continue from a saved policy, provide both files:

```powershell
python -m train_drone --seed 0 --envs 100 --w saved\RUN_ID.zip --wn saved\RUN_ID\vec_normalize.pkl
```

The current script trains for 40 million additional timesteps when a checkpoint is loaded. Change `TOTAL_TIMESTEPS` in `train_drone.py` if you want a different continuation length.

### Evaluate a policy

```powershell
python -m test_drone --w saved\RUN_ID.zip --wn saved\RUN_ID\vec_normalize.pkl --seed 0 --rollouts 5
```

The test script runs five environment seeds. With `--rollouts 5`, this produces 25 episodes total. Actions are deterministic during evaluation; the field and obstacle arrangement vary with the evaluation seeds. Each seed's rollout archives and visualizations are saved in a new folder beside the policy archive.

## Repository guide

- `drone/drone.py` — batched quadrotor dynamics, controller, motor model, and parameter randomization.
- `environment/env.py` — observations, rewards, termination conditions, and training curriculum.
- `environment/grid.py` — field grid, terrain, obstacles, and coverage confidence.
- `train_drone.py` — PPO training entry point.
- `test_drone.py` — deterministic rollout evaluation and visualizations.
- `utils/` — LiDAR, camera/coverage helpers, normalization, filters, and logging tools.
- `RL_CHANGES.md` — experiment history, configuration choices, and recorded results.
