# BipedGo2w: Human Motion Retargeting and Whole-body Pedipulation

This repository retargets human–object interaction (HOI) motion to the Unitree Go2W wheeled quadruped, trains policies that track the retargeted motion, and plans new motion towards a given goal. The robot balances and drives on its two rear wheels and clamps a box between its front wheels, so it can pick up, carry and put down objects without an extra arm.

```text
human + object motion ──PedHOI──> Go2W reference ──RL──> motion tracker (base + residual policy)
                                                              ▲
robot state + box state + box goal ──diffusion planner────────┘  (new reference every 0.6 s)
```

**Status:** everything below has been tested in simulation only. The tracker can be run in MuJoCo through `rl_sar`; the motion planner currently runs in Isaac Lab only.

## What this project includes

### Motion tracking and HOI policy

- Isaac Lab tasks for the Go2W (12 leg joints and 4 wheels), for one reference motion or a whole directory of them:

  | Task | Reference | Purpose |
  | --- | --- | --- |
  | `Tracking-Flat-Go2w-v0` | one clip | base tracking policy, no box |
  | `Tracking-Flat-Go2w-General-v0` | directory | base tracking policy, no box |
  | `Tracking-HOI-Go2w-v0` | one clip | residual policy that carries the box |
  | `Tracking-HOI-Go2w-General-v0` | directory | residual policy that carries the box |

- The HOI policy is a residual on top of a frozen base policy. It observes the box pose and the reference 0.1, 0.2, 0.4 and 0.6 s ahead (302D in total: 95D base + 207D HOI) and outputs 16 actions.
- Rewards and terminations use the box position and orientation. Torque saturation and sustained torque near the limit are penalized.
- Randomized friction, masses, centre of mass, actuator gains, pushes and box placement. An optional curriculum lowers the box friction from 2.0 to 0.6 (static) and 0.4 (dynamic).
- Wheel joint angles are zeroed in the observations, because they grow without bound while the robot drives.
- Evaluation over many motions, an actuator-limit check, playback, video, and export of base + residual as one TorchScript policy.

### Motion planner

- A diffusion transformer that generates the next 64 reference frames (1.28 s) from the last three measured robot and box states and the goal pose of the box. It never sees a recorded reference.
- The first 30 frames (0.6 s) are executed by the frozen tracker, then the planner runs again from the new measured state.
- Tools to record training data with the tracker, mirror motions, generate approaches from random starts, train, evaluate in closed loop and record videos: `whole_body_tracking/scripts/planner/`.

### PedHOI human-to-robot retargeting

`PedHOI/` converts human and object trajectories from OMOMO into Go2W references for picking up, carrying and putting down a box. It combines SMPL-X human reconstruction, rear-wheel rolling constraints, front-wheel contact geometry, object-pose refinement based on an interaction graph, and independent geometry and rolling checks. The references are checked kinematically; making them work with real contact forces is the job of the residual policy. See [PedHOI/README.md](PedHOI/README.md) for scope, dependencies, data requirements and limitations.

### General Motion Retargeting

`GMR/` contains the General Motion Retargeting implementation and Go2W robot assets used by the retargeting experiments. Refer to [GMR/README.md](GMR/README.md) and [GMR/DOC.md](GMR/DOC.md) for its own installation and usage instructions.

## Installation

Install Isaac Lab v2.3.2, following the [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html#). Then install `whole_body_tracking` in the same environment:

```bash
conda activate your_environment
cd /path/to/BipedGo2w
python -m pip install -e whole_body_tracking/source/whole_body_tracking
```

Tested with Python 3.11, Isaac Sim 5.1.0, RSL-RL 5.0.1 and PyTorch 2.7.0 (CUDA 12.8).

GMR and PedHOI need their own environments and data; see their READMEs.

### Files that are not in this repository

The Isaac Lab tasks cannot be imported without the first one.

| What | Where it belongs |
| --- | --- |
| `assets` package: `__init__.py`, which defines `ASSET_DIR` as its own folder, and the Go2W model for Isaac Lab, `unitree_description/mjcf/go2w.xml` with its meshes | `whole_body_tracking/source/whole_body_tracking/whole_body_tracking/assets/` |
| Reference motions (`.npz`) | `whole_body_tracking/motions/` |
| Trained tracker and planner checkpoints | `whole_body_tracking/logs/` |
| Recorded planner training data | `whole_body_tracking/planner_data/` |

All commands in the next three sections are run from `whole_body_tracking/` with the Isaac Lab environment activated. Use `--help` to see every option of a script.

## Prepare reference motions

Convert PedHOI episodes to the 50 Hz format used for training. `--input_fps` is the frame rate of the episode:

```bash
# One episode
python scripts/pedhoi_to_npz.py --headless --input_fps 120 \
  --input_file <episode.npz> --output_file motions/<name>/<clip>.npz

# All episodes listed in a summary.json
python scripts/pedhoi_to_npz.py --headless --input_fps 120 \
  --batch_summary <episodes>/summary.json --output_dir motions/<name>
```

Two scripts build longer references from PedHOI carry episodes. Convert their output with the commands above. They import PedHOI, so it has to be on the Python path:

```bash
# Drive and turn towards the box, then carry it (writes 12 episodes and a summary.json)
PYTHONPATH=../PedHOI python scripts/make_approach_refs.py \
  --episodes_dir <carry-episodes> --output_dir motions/approach/episodes

# Carry the same box several times in a row (writes one episode)
PYTHONPATH=../PedHOI python scripts/stitch_multi_carry.py \
  --episodes_dir <carry-episodes> --carries 3 --output motions/multi_carry/carry3.episode.npz
```

## Train and evaluate the tracker

### 1. Base policy

```bash
python scripts/rsl_rl/train.py --headless \
  --task Tracking-Flat-Go2w-General-v0 \
  --motion_dir motions/<name>
```

Play it once to export `exported/policy.pt` next to the checkpoint. The residual policy needs this file as its frozen base:

```bash
python scripts/rsl_rl/play.py --num_envs 1 \
  --task Tracking-Flat-Go2w-General-v0 \
  --motion_dir motions/<name> \
  --load_run <base-run> --checkpoint <model_N.pt>
```

### 2. HOI residual policy

```bash
python scripts/rsl_rl/train.py --headless \
  --task Tracking-HOI-Go2w-General-v0 \
  --motion_dir motions/<name> \
  --base_policy_path logs/rsl_rl/go2w_flat/<base-run>/exported/policy.pt \
  --box_friction_curriculum
```

By default the curriculum trains 12,000 iterations at high box friction, 5,000 while lowering it and 30,000 at low friction. A virtual force that helps to hold the box fades out during the first part of training.

For a single motion, use the tasks without `General` and `--motion_file <clip.npz>` instead of `--motion_dir`. A motion from the W&B Registry can be used with `--registry_name <entity>/wandb-registry-motions/<motion>:<version> --motion_name <file-name-without-.npz>`.

### 3. Evaluate

`eval_hoi.py` starts every attempt at the first frame of a clip, uses the mean action as in deployment, and writes one CSV row per attempt:

```bash
python scripts/rsl_rl/eval_hoi.py \
  --task Tracking-HOI-Go2w-General-v0 \
  --checkpoint logs/rsl_rl/go2w_hoi_residual/<run>/<model_N.pt> \
  --base_policy_path logs/rsl_rl/go2w_flat/<base-run>/exported/policy.pt \
  --motion_dir motions/<name> \
  --output eval.csv
```

`scripts/rsl_rl/check_actuator_limits.py` compares joint torque, speed and range with the limits of the real robot.

### 4. Play and export

```bash
python scripts/rsl_rl/play.py --num_envs 1 --sim2sim_eval \
  --task Tracking-HOI-Go2w-General-v0 \
  --motion_dir motions/<name> \
  --base_policy_path logs/rsl_rl/go2w_flat/<base-run>/exported/policy.pt \
  --load_run <hoi-run> --checkpoint <model_N.pt>
```

- `--sim2sim_eval` turns off observation noise, pushes, startup randomization and the virtual object force.
- `--video --video_length 500` records a video. The length is in policy steps of 0.02 s, so 500 steps are 10 s.
- With a base policy, `play.py` exports a combined `exported/policy.pt` that contains the base and the residual. Use this file for deployment, not a residual-only policy or a `model_*.pt` checkpoint.

## Train and evaluate the motion planner

The commands below use these variables:

```bash
TRACKER=logs/rsl_rl/go2w_hoi_residual/<run>/<model_N.pt>
BASE=logs/rsl_rl/go2w_flat/<base-run>/exported/policy.pt
```

### 1. Record training data

The planner learns to produce the reference that follows a *measured* state, so the tracker first runs every motion in simulation:

```bash
# Write left-right mirrored copies, which doubles the number of motions
python scripts/planner/mirror_motions.py motions/<name> motions/<name>_mirror

# Let the tracker run all motions and record the measured robot and box states
for set in <name> <name>_mirror; do
  python scripts/rsl_rl/eval_hoi.py --task Tracking-HOI-Go2w-General-v0 \
    --checkpoint $TRACKER --base_policy_path $BASE \
    --motion_dir motions/$set --num_envs 2016 \
    --record_dir planner_data/rollouts_$set --output planner_data/rollouts_$set.csv
done

# Drop failed attempts, split the motions into training and validation, and merge everything into one dataset
python scripts/planner/prepare_data.py \
  planner_data/rollouts_<name> planner_data/rollouts_<name>_mirror \
  --output planner_data/dataset_recorded.pt
```

The `dataset_*.pt` files hold training data (measured states and references), not a policy.

### 2. Add approaches from random starts

Without them the planner only knows the few starting positions of the recorded motions. Each new motion drives to the box from a random start and then continues with a recorded carry.

```bash
# Generate 800 motions. dataset_recorded.pt tells which carries belong to the training split;
# only those are used, so that the validation motions stay unseen.
python scripts/planner/make_random_approaches.py motions/approach_random \
  --clip_dirs motions/<name> motions/<name>_mirror \
  --dataset planner_data/dataset_recorded.pt --count 800

# Let the tracker run them and record the measured states (3 attempts per motion)
python scripts/rsl_rl/eval_hoi.py --task Tracking-HOI-Go2w-General-v0 \
  --checkpoint $TRACKER --base_policy_path $BASE \
  --motion_dir motions/approach_random --num_envs 2400 --box_obs_max_distance 1.15 \
  --record_dir planner_data/rollouts_random --output planner_data/rollouts_random.csv

# Merge the recorded and the new motions into the dataset the planner is trained on
python scripts/planner/prepare_data.py \
  planner_data/rollouts_<name> planner_data/rollouts_<name>_mirror planner_data/rollouts_random \
  --output planner_data/dataset_with_random.pt
```

### 3. Train

```bash
python scripts/planner/train_planner.py planner_data/dataset_with_random.pt --name my_planner
```

60,000 steps take about 35 minutes on an RTX 5070 Ti Laptop GPU. Checkpoints and TensorBoard logs are written to `logs/planner/`. The validation error only measures how closely the output matches one recorded solution, so choose a checkpoint by its closed-loop success rate.

### 4. Evaluate in closed loop

```bash
python scripts/planner/eval_planner.py \
  --planner logs/planner/<run>/planner_60000.pt \
  --checkpoint $TRACKER --base_policy_path $BASE \
  --motion_dir motions/<name> --dataset planner_data/dataset_with_random.pt \
  --random_starts 0.6 2.5 --random_goals 0.5 2.7 --time_s 60 --num_envs 1080 \
  --output eval_planner.csv
```

- `--random_starts` and `--random_goals` give the distance range in metres. Without them, each attempt uses the start and the final box pose of a recorded clip.
- To watch the robot, replace `--time_s`, `--num_envs` and `--output` with `--play`. The green box marks the goal.
- To save a video, use `--video <file.mp4> --attempts 5` instead of `--play`.

### Conventions that a deployment has to repeat

- Positions and headings are relative to the robot. Its heading is taken from the wheel axis, because the body x axis points almost straight up while the robot stands on two wheels.
- The box looks the same after a half turn. The side facing the robot at the start of a carry is its front, and the goal is turned accordingly.
- The tracker used here was trained with the box beside or behind it only up to 1.2 m away and can fall if it is farther. It is therefore shown the box at no more than 1.15 m, with the direction kept. The planner sees the true distance.

## Run an HOI policy in rl_sar with MuJoCo (Sim2Sim)

The `rl_sar/` integration can run the exported Go2W HOI policy in MuJoCo without ROS or ROS 2. It uses the MuJoCo robot and `CarryCube` states directly to construct the same 302-dimensional observation used during Isaac Lab training. The checked-in `rl_sar/policy/go2w/whole_body_tracking/` directory contains an example policy, reference motion, and configuration. It is an earlier policy, not the tracker evaluated under [Results](#results). The motion planner is not part of `rl_sar` yet.

### 1. Prepare the policy and reference motion

An HOI deployment requires these matching files:

```text
rl_sar/policy/go2w/whole_body_tracking/
├── policy.pt    # combined base + residual TorchScript policy
├── motion.csv   # the reference motion used by this policy
└── config.yaml  # observation, action, controller, and joint settings
```

After running the Isaac Lab `play.py` command above, copy the combined policy—not `residual_policy.pt` and not an RSL-RL `model_*.pt` checkpoint:

```bash
cd /path/to/BipedGo2w
cp whole_body_tracking/logs/rsl_rl/<run>/exported/policy.pt \
  rl_sar/policy/go2w/whole_body_tracking/policy.pt
```

Convert the exact NPZ reference motion used for training/playback to the rl_sar CSV format:

```bash
python3 rl_sar/src/rl_sar/scripts/convert_hoi_motion.py \
  /path/to/motion.npz \
  rl_sar/policy/go2w/whole_body_tracking/motion.csv
```

The converter prints the motion FPS. Set the same value in `rl_sar/policy/go2w/whole_body_tracking/config.yaml` under `motion_fps`; the current example uses 50 Hz. The policy and motion must also use the same 16-joint ordering as the training environment. The supplied configuration expects a 302D observation and a 16D action.

Set `mask_wheel_position_obs: true` in `config.yaml` for policies trained with the current code, which zeroes the wheel angles in the observations. The example policy was trained on raw wheel angles and needs `false`.

### 2. Build rl_sar with MuJoCo

On Ubuntu, install the GLFW development package if CMake cannot find `glfw3Config.cmake`:

```bash
sudo apt update
sudo apt install libglfw3-dev
```

In a fresh clone `rl_sar/src/rl_sar_zoo` is an empty folder, and the build script stops when it finds it. Remove it first, so that the script can download the robot descriptions:

```bash
cd /path/to/BipedGo2w
rmdir rl_sar/src/rl_sar_zoo   # only works while the folder is empty
```

Build the MuJoCo target:

```bash
cd /path/to/BipedGo2w/rl_sar
./build.sh -mj
```

The build script downloads MuJoCo, the inference runtimes, and the robot descriptions ([rl_sar_zoo](https://github.com/fan-ziqi/rl_sar_zoo)) if they are missing. A ROS environment is not required for this MuJoCo executable.

> **Note:** the HOI scene `src/rl_sar_zoo/go2w_description/mjcf/scene_hoi.xml` and our changes to `go2w.xml` in the same folder are not part of the upstream `rl_sar_zoo` and are not included in this repository yet. A fresh clone needs both files before the next step works.

### 3. Start the HOI simulation

Run the Go2W HOI scene from the `rl_sar/` directory:

```bash
./cmake_build/bin/rl_sim_mujoco go2w scene_hoi
```

`scene_hoi.xml` contains both the Go2W model and the free `CarryCube` object. After the viewer opens, click the MuJoCo window once to give it keyboard focus, then:

| Key | Action |
| --- | --- |
| `0` | Start the Go2W get-up sequence |
| `2` | Enter the HOI policy and reset the robot and cube to reference frame 0 |
| `R` | Restart from reference frame 0 while the HOI policy is active |
| `9` | Enter the controlled get-down sequence |
| `P` | Switch to passive mode |
| `Enter` | Pause or resume the MuJoCo simulation |

Wait for the get-up sequence to finish before pressing `2`. When the reference motion reaches its final frame, rl_sar stops policy inference, captures the measured terminal joint positions, commands zero wheel velocity, and switches to the terminal-pose hold state. Press `2` again to replay the HOI episode from the beginning.

### 4. Record a MuJoCo policy trace (optional)

Pass a third command-line argument to record every policy observation and action:

```bash
mkdir -p tmp
./cmake_build/bin/rl_sim_mujoco go2w scene_hoi tmp/mujoco_trace.csv
```

The CSV is created when HOI policy inference begins after pressing `2`. It can be compared with an Isaac Lab trace using:

```bash
python3 src/rl_sar/scripts/compare_policy_traces.py \
  /path/to/isaac_trace.csv \
  tmp/mujoco_trace.csv
```

MuJoCo Sim2Sim obtains the cube pose directly from simulator state. A real-robot deployment must replace this privileged value with an object-pose estimate from a camera, motion-capture system, or another perception pipeline.

## Replay a retargeted Go2W reference

The PedHOI-generated `episode.npz` can be replayed kinematically in Isaac Sim from the repository root:

```bash
python whole_body_tracking/scripts/replay_npz_go2w.py \
	--motion_file PedHOI/data/retargeted/omomo_largebox/episode.npz \
	--headless --video --video_length 0 \
	--render_fps 15 --playback_speed 4 \
	--video_dir PedHOI/runs/isaac_replay
```

## Repository layout

```text
BipedGo2w/
├── GMR/                      # General Motion Retargeting and Go2W assets
├── PedHOI/                   # Human/object-to-Go2W retargeting and validation
├── whole_body_tracking/
│   ├── scripts/rsl_rl/       # Tracker training, playback, evaluation
│   ├── scripts/planner/      # Motion planner: data, training, closed loop
│   ├── scripts/analysis/     # Plots
│   ├── scripts/              # Motion conversion, stitching, replay
│   └── source/               # Isaac Lab tasks
├── rl_sar/                   # Sim2Sim in MuJoCo and deployment framework
├── results/                  # Demo video
└── README.md
```

## Results

All numbers are from Isaac Lab, with a 0.24 × 0.32 × 0.26 m box of 2 kg and a box friction of 0.6 (static) and 0.4 (dynamic).

### Tracker

An attempt succeeds if the episode reaches the end of the reference without a failure and the mean distance $\bar{d}$ between the simulated and the reference box stays below a threshold $\tau$:

$$
S(\tau) = 1 \text{ if the episode ends without failure and } \bar{d} < \tau, \quad 0 \text{ otherwise.}
$$

| References | Attempts | $\tau$ = 5 cm | $\tau$ = 10 cm |
| --- | --- | --- | --- |
| 72 training motions | 4096 | 99.2% | 99.3% |
| 12 unseen approach-and-carry motions | 4096 | 95.6% | 95.6% |
| Three carries in a row, one reference | 1024 | 88.3% | 88.3% |

Every training motion succeeds in at least 93% of its attempts. The weakest unseen motion reaches 74%. The unseen motions were also evaluated while checkpoints were being compared, so they are not a fully independent test. The policy was trained in several stages with changes to the box placement, the rewards and the resets in between; a single run from scratch with the current settings has not been evaluated.

![Tracker success per training motion](whole_body_tracking/figures/det49000_train72_success_histogram.png)

![Tracker success per unseen motion](whole_body_tracking/figures/det49000_unseen12_success_histogram.png)

### Motion planner with the tracker

An attempt succeeds if the robot never falls and the box ends within 10 cm and 30° of the goal within 60 s.

| Task | Attempts | Success | Falls |
| --- | --- | --- | --- |
| Random start and goal | 2160 | 90.5% | 2.2% |
| Start and goal of the 72 recorded motions | 720 | 96.7% | 0.1% |

For random tasks the box starts 0.6–2.5 m from the robot in any direction and orientation, and the goal is 0.5–2.7 m from the box. Successful attempts take about 24 s on average.

Known weaknesses:

- Box put down in the wrong place: the most common failure on random tasks.
- Goals less than 30 cm from the start: 90% success, against 99% for farther goals of the recorded motions.
- The robot sometimes stands still in front of the box before it picks it up.

Not tested: real hardware, errors in the measured robot or box pose, other boxes, obstacles, and starts from other postures than standing.


## Acknowledgment

This project builds on and adapts ideas and open-source components from [General Motion Retargeting (GMR)](https://github.com/YanjieZe/GMR), [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking), and [ResMimic](https://resmimic.github.io/). GMR informs the motion-retargeting workflow, BeyondMimic provides the foundation for Isaac Lab motion tracking, and ResMimic informs the residual-learning approach used for HOI policy experiments. Please also consult each upstream project for its license and asset-specific terms.
