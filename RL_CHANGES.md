# RL experiments and engineering notes

## Project objective

Train a continuous-control policy to survey a bounded field while avoiding trees and completing the coverage map. The near-term goal is to finish the simulator and build a reproducible evaluation baseline. The broader goal is to show that a reusable quadrotor simulator and an RL policy can handle a substantial survey task, then connect that system to ROS 2, perception, and the custom aircraft.

The task considers a field complete when every in-boundary grid cell has coverage confidence above 0.95. The stated simulation target is fewer than 10% crashes, with below 1% as an aspirational target. The current results do not meet that target.

The Holybro-style model is the current example. Matching the simulator to the custom aircraft is deferred until its measured specifications are available. Simulation results alone do not establish real-flight reliability.

## Current implementation snapshot

These values describe the source as checked on 2026-12-07; individual checkpoints may have been trained from earlier configurations.

### Environment and observations

- The training field is a single fixed quadrilateral. The policy receives target offsets and state/sensor values, not the field polygon itself.
- The field is represented by a 3 m grid. Batched environments share a rectangular grid shape; cells outside each polygon are masked by `inside_cells`.
- The grid randomizes terrain amplitude from 0 to 5 and spatial frequency from 1/40 to 1/10 on reset.
- Each episode samples between zero and the current obstacle cap. The training script currently starts at 15 and targets a maximum of 120. Recent completion above 50% advances the cap by 15, up to 120.
- Observation size is 71: target offset (2), elevation/ceiling (2), rotation matrix (9), body-frame linear velocity (3), angular velocity (3), previous action (4), and 48 LiDAR proximity sectors.
- LiDAR encodes clear space as 0 and proximity to the crash radius as 1. LiDAR observations are excluded from `VecNormalize` statistics.
- Actions are four continuous values in [-1, 1]: collective thrust and roll, pitch, and yaw body-rate commands. The body-rate commands are scaled by 6 rad/s.
- The simulator runs at 50 Hz. Episodes end on full coverage, collision, leaving the geofence, or the 6,000-step limit.
- The camera model updates coverage confidence. Object detection and area coverage are separate: observing a cell can increase coverage confidence without detecting a tree.

### PPO training configuration

The current training entry point uses Stable-Baselines3 PPO with separate 256-by-256 policy and value MLPs, ReLU activations, 100 environments by default, and CPU inference/training. The recorded settings are: 60M timesteps per `learn()` call, gamma 0.999, GAE lambda 0.95, 2,048 rollout steps per environment, batch size 512, 10 epochs, learning rate 1e-4, clip range 0.2, value coefficient 0.5, entropy coefficient 0.006, and max gradient norm 0.5. Loading a checkpoint uses `reset_num_timesteps=False`, so a 60M call continues training for 60M additional timesteps.

### Dynamics and randomization

Nominal parameters include mass 2.0 kg, body drag coefficients `[0.1, 0.1, 0.2]`, 10 N maximum thrust per motor, 0.25 m arm length, 0.03 s motor time constant, and 6 rad/s rate scale. The model uses a rate PID controller, first-order motor lag, and a desaturating mixer. Hover thrust is reset using the sampled mass.

After the obstacle curriculum reaches its maximum cap, the current code enables domain randomization. At each subsequent randomized environment reset, it samples:

- Mass independently per environment from 1.4 to 2.6 kg (±30% around 2.0 kg).
- Each drag coefficient independently by ±30% around its nominal component: x/y 0.07–0.13 and z 0.14–0.26.
- Initial XY offset and yaw, as part of the existing reset randomization.

The sampled mass and drag are held for that episode. Inertia, motor time constant, mixer coefficient kappa, arm length, and motor maximum are not randomized. Kappa randomization was deferred because it would require changing the shared mixer; yaw behavior looked acceptable in the current simulator. Motor lag and inertia were also left fixed because their effects were uncertain and the priority was to test modest mass/drag variation first.

The reason for starting with mass and drag was to test robustness to plausible model error without randomizing every parameter. The working hypothesis was that a policy trained across slightly different inertial responses might choose more conservative motion, even if it became slower. This is a hypothesis, not a guaranteed effect. Generic observation noise was not added; state estimates are treated as simulator truth for now, with sensor-specific uncertainty left for later work.

The domain-randomization motivation came from the developer's reading on randomized robot dynamics, including reports that robustness may increase while speed or aggressiveness decreases. No exact paper parameter set was copied. The current implementation uses ±30% after curriculum completion; earlier experiments also tested smaller ranges.

## Design decisions and experiments

### LiDAR encoding

The earlier range encoding mapped sectors across approximately -1 to 1. The concern was that distant/clear sectors could still produce nonzero inputs while values near the encoding midpoint produced little direct input signal. The current encoding is obstacle proximity in [0, 1]: 0 means clear, and larger values mean closer obstacles.

The functional-spec notes report a matched evaluation of 256 fixed fields: proximity encoding achieved 71% deterministic completion versus 44.5% for the earlier encoding; reported tree-crash fractions were 27% versus 48%. Gradient observations also showed weaker LiDAR weight growth with the earlier encoding. This is consistent with the intended sparse, obstacle-conditioned signal, but the weight trend alone does not prove causation.

### Observation and coverage design

- A redundant 24-value `CELLS` observation block was tested and removed. The reported value-network diagnostics showed declining `CELLS` weights, weaker XY value weights, and worse value fit when it was present.
- Coverage confidence represents whether an area has been observed. Object detections are not currently given a separate reward. The decision was to avoid encouraging the policy to spend time in object-rich areas at the cost of completing coverage.
- The simulator includes camera occlusion from tree trunks. Occlusion made the task harder and slower, but is retained because it better reflects the survey problem.
- The target is the nearest unfinished cell considered viewable by the camera model. The policy receives the current target offset rather than the full map or polygon.

### Reward and episode outcomes

The reward centers on new coverage and information gain, with target-distance shaping. Smaller penalties discourage linear/angular speed, imminent tree impacts, and excessive action changes. Completion receives a positive terminal reward; collisions and leaving the operating area receive a large negative terminal reward. An incomplete timeout receives zero terminal reward.

The time-to-collision term is intended to warn the policy before impact. The developer's observation is that LiDAR provides the warning; momentum during turns may still contribute to tree crashes because angular velocity is only lightly penalized. Mass and drag variation were chosen partly to test whether learning across different momentum/drag responses changes those failures. This is a hypothesis, not a confirmed explanation.

### Mixer and rate scale

- Per-motor clipping was replaced with a desaturating mixer that prioritizes roll/pitch, shifts collective thrust to fit motor bounds, then uses remaining authority for yaw.
- The PX4-style mixer was retained for the hardware direction, although reported completion was modestly below the old-mixer best.
- A 3.5 rad/s rate scale reduced saturation but reportedly harmed recovery and exploration, with elevated ground crashes. The scale returned to 6 rad/s.
- Entropy coefficient 0.006 was retained. The developer observed more conservative behavior with added policy entropy/noise in prior experiments. That observation motivates monitoring policy std, but std is not itself a safety or success metric.

### Polygon variation and grid batching

Random convex-hull polygons were explored: random points were sampled, and only the outer hull points formed the field boundary. The idea was to vary field geometry while keeping the policy's observation focused on numeric state and target values.

The randomized polygon version did not show an obvious performance benefit and made the environment slower to run. Training returned to a fixed quadrilateral. Polygon variety remains an evaluation question rather than a required training feature; the policy is not directly given polygon vertices.

The grid was changed to support batched per-environment polygons using shared maximum row/column dimensions and an inside-cell mask. Reset and indexing work is intended to operate over selected environment indices. The current training script repeats the same quadrilateral across environments, so this does not currently provide field-shape variety.

## Training history and evidence

### Earlier reported comparisons

The functional specification preserves these older results. Exact checkpoint IDs and complete evaluation metadata were not recovered with the previous notes file, so treat them as historical reports rather than newly verified measurements.

| Experiment | Reported result | Decision / caveat |
|---|---|---|
| Proximity LiDAR vs. earlier -1 to 1 encoding | 71% vs. 44.5% deterministic completion on 256 fixed fields; 27% vs. 48% tree-crash fraction | Keep proximity encoding; the result supports, but does not prove, the sparse-signal explanation. |
| PX4-style desaturation, 6 rad/s, entropy 0.006 | 65% deterministic completion, 53% stochastic completion, 27% tree crashes, 5.5% ground crashes | Retained for the PX4-aligned direction; reported below the old-mixer best. |
| Old mixer with occlusion and entropy 0.006 | 71% deterministic completion, 61% stochastic completion | Earlier best, but not the selected PX4-style mixer. |
| 3.5 rad/s rate scale | Training reportedly stalled at the 60-tree cap and had elevated ground crashes | Reverted to 6 rad/s. |
| Reintroducing `CELLS` observations | `CELLS` value weights declined; XY value weight and value fit reportedly worsened | Removed the extra 24 values. |
| Older best-policy rollout evaluation | 11 tree crashes were noted in a 25-rollout evaluation | Polygon contribution was uncertain; fixed polygon was retained after randomized polygons showed no clear benefit. |

### Mass/drag randomized run: 0 to 80.28M steps

The saved training logs show a poor early snapshot followed by substantial recovery. At about 14M steps the curriculum was still at 15 obstacles, completion was around 1%, and ground crashes dominated that short window. Later windows improved, so that early snapshot was not representative of the full run.

The following are averages of logged training rollout windows, not held-out evaluation results:

| Training window | Mean completion fraction | Tree-crash fraction | Ground-crash fraction | Mean policy std | Curriculum cap |
|---|---:|---:|---:|---:|---:|
| 40–50M | 43.1% | 36.6% | 13.2% | 0.956 | about 108 |
| 50–60M | 48.9% | 31.5% | 11.0% | 0.886 | about 123 |
| 60–70M | 48.3% | 38.4% | 7.9% | 0.838 | 125 |
| 70–80M | 49.2% | 37.7% | 7.8% | 0.816 | 125 |

Interpretation: the run reached the maximum obstacle cap, completion improved from the 40–50M window, ground crashes declined, and std fell. Tree crashes did not show a sustained decline after the 50–60M window, and completion was roughly flat around 49% over the final 20M. This supports “some training outcomes improved, while tree avoidance plateaued”; it does not establish that further training cannot help.

Gradient archives are available only through about 35M steps. Across those snapshots, actor update ratios declined but remained nonzero; the first policy-layer LiDAR weight and gradient magnitudes increased. These diagnostics show ongoing updates through 35M, not whether updates after 35M would improve evaluation performance.

The TensorBoard `train/std` value is a training-policy statistic. `test_drone.py` calls `model.predict(..., deterministic=True)`, so that evaluation uses the policy mean and does not inject sampled action noise. The evaluation rollouts vary because the environment resets with different seeds and obstacle layouts.

### Evaluation records

A historical 25-rollout result was reported as 12 complete, 9 tree crashes, 1 ground crash, and 3 timeouts. Those rollout archives were found under an older checkpoint output folder; they should not be attributed to the newer clearance-threshold run.

The current `test_drone.py` configuration uses a fixed quadrilateral, five environment seeds, and deterministic policy actions. Its default is one rollout per seed (five episodes total); `--rollouts 5` requests 25. It constructs the evaluation environment with `init_objs=45` and `max_objs_target=120`. The rollout script does not call the training curriculum callback, so these evaluations stay at the initial 45-object cap. Each `.npz` stores state trajectories, attitudes, confidence, obstacles, and LiDAR values; termination reasons are printed to the console rather than saved in the archive.

The latest five saved deterministic trajectories are under `saved/modified_ground_wawa/`. Their centroid Z traces rise from the low spawn to roughly 3–6 m above the NED origin and do not show the repeated near-ground flight seen in earlier tests. This visual observation is not a 120-object evaluation and does not by itself measure the clearance of every airframe part.

### Staged ground-clearance threshold run: `modified_ground_wawa`

The newest training change replaces a fixed 0.1 m crash threshold with a takeoff grace period followed by a higher minimum body-clearance threshold. `environment/env.py` uses 0.1 m for the first 100 episode steps, then 0.5 m from step 101 onward. At the simulator's 0.02 s timestep, the grace period is 2 seconds. The compared observation is the calculated lowest clearance after accounting for terrain-relative AGL and the attitude-dependent arm/landing-gear drop; this is a termination boundary, not a commanded constant flight altitude.

The reason for the change was to let the drone lift off from its low spawn without immediately failing, then require more clearance for the rest of an under-canopy survey. The priority here is a safer flight margin over maximum speed. The 0.5 m value is a simulator test constraint, not a claim about a real aircraft's exact safe clearance.

This run was trained from scratch to 60M steps with an obstacle cap of 120. The saved TensorBoard log first records cap 120 at 27.24M steps; domain randomization is enabled at the maximum cap, so the latter part of the run uses the current ±30% mass and drag ranges. These are logged training rollout-window means, not held-out evaluation statistics:

| Training window | Completion | Tree crashes | Ground crashes | Timeouts | Mean policy std | Obstacle cap |
|---|---:|---:|---:|---:|---:|---:|
| 40–50M | 55.8% | 32.5% | 7.9% | 3.8% | 0.688 | 120 |
| 50–60M | 52.8% | 35.1% | 10.6% | 1.4% | 0.656 | 120 |

The final logged point is at 60.0064M steps. Across the latest training window, ground crashes remain much lower than in the early clearance experiments, while tree crashes remain the largest failure category. In the five saved deterministic rollout traces, the drone appears to climb and stay above its earlier near-ground band. The run therefore supports the intended clearance improvement, but does not establish low overall failure rates or solve tree collisions.

### Saved-policy notes

The developer identified `desaturated_wawa` as the prior fixed-polygon best-policy run. Other saved policies, including `best_wawa`, `best_wawa_conserve`, `cells_wawa`, `wawa_lidar_weirdnorm`, and `wawa_hover`, were retained mainly for comparisons, gradient/weight-flow visualizations, or earlier experiments. Do not infer their complete training configurations from their folder names alone.

## Current decisions and remaining work

1. Continue integration testing of the trained policy in the ROS 2/Gazebo pipeline and verify observations, commands, and failure behavior there.
2. Keep the staged body-clearance boundary and assess it in the intended setup; the objective for the forest-canopy task is a safe flight margin before optimizing speed.
3. After the integration checks, use crash trajectories to investigate the remaining tree-collision rate, including the developer's momentum/turning hypothesis. Do not infer from aggregate crash counts alone that the LiDAR failed to warn the policy.
4. Add action latency and sensor update timing when the ROS 2 and sensor rates are settled.
5. Increase terrain variation toward moderately hilly ground and consider a Perlin-based canopy map for tree leaves.
6. Test whether field-polygon variety changes evaluation outcomes before adding it back to training.
7. Add and evaluate the vision model, geotag detections, and produce the survey output.
8. Calibrate the dynamics for the custom drone after its hardware specifications are measured.

Normalization cleanup is deferred: LiDAR is currently excluded from `VecNormalize`, while other observation groups use running normalization. The training normalization file must stay paired with its policy checkpoint during evaluation and continuation.

## Source and artifact map

- `drone/drone.py`: dynamics, motor mixing, reset and mass/drag randomization.
- `environment/env.py`: observations, reward, termination and curriculum.
- `environment/grid.py`: polygon grid, terrain, objects and coverage confidence.
- `train_drone.py`: PPO configuration and training entry point.
- `test_drone.py`: deterministic multi-seed evaluation and rollout archives.
- `FUNCTIONAL_SPEC.html`: visual system description and design rationale.
- `saved/`: model archives, normalization statistics, TensorBoard data, gradient snapshots and rollout outputs. Match every reported result to the exact model archive and normalization file.

## Setup notes from earlier runs

- The `cv2` import issue came from invoking a different Python interpreter than the active Conda environment. Using `python -m pip` and `python -m ...` with the intended environment resolved the mismatch.
- PPO was configured to write TensorBoard logs; training raised an import error until TensorBoard was installed in that same environment. `requirements.txt` now lists both OpenCV and TensorBoard.
