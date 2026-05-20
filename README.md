# UniTree G1 — PPO Standing/Walking

Train a Unitree G1 humanoid robot to stand and walk using MuJoCo + Stable-Baselines3 PPO.

## Setup

```bash
# 1. Set the project root (used by all scripts and configs for path resolution)
export PROJECT_ROOT=$(pwd)

# 2. Install dependencies
uv sync

# 3. Download the G1 MJCF model
git clone --depth 1 https://github.com/unitreerobotics/unitree_mujoco.git /tmp/unitree_mujoco
mkdir -p models/g1
cp -r /tmp/unitree_mujoco/unitree_robots/g1/* models/g1/
```

## Usage

### Smoke test (verify the env works)
```bash
uv run scripts/smoke_test.py
```

### Local debug run (~200k steps, CPU)
```bash
uv run scripts/train.py --config configs/local_debug.yaml --exp_name g1_debug
```

### Full training on GPU
```bash
uv run scripts/train.py --config configs/kaggle_train.yaml --device cuda --exp_name g1_full
```

### Resume from checkpoint
```bash
uv run scripts/train.py --config configs/kaggle_train.yaml \
    --resume checkpoints/g1_full/g1_full_500000_steps \
    --device cuda --exp_name g1_full
```

### Evaluate + record video
```bash
uv run scripts/evaluate.py \
    --model checkpoints/g1_full/g1_full_final \
    --config configs/local_debug.yaml \
    --n_episodes 10 \
    --output_dir eval_output
```

## Project structure

```
envs/humanoid_env.py      # G1StandingEnv (Gymnasium)
configs/
  base.yaml               # shared hyperparameters
  local_debug.yaml        # 4 envs, 200k steps
  kaggle_train.yaml       # 12 envs, 50M steps
  loader.py               # YAML loader with inheritance + ${ENV_VAR} expansion
scripts/
  train.py                # PPO training with checkpointing and timer callback
  evaluate.py             # rollout evaluation + video recording
  smoke_test.py           # 100-step sanity check
notebooks/
  train_on_kaggle.ipynb   # end-to-end Kaggle notebook
models/g1/                # MJCF model files (not committed — download separately)
checkpoints/              # saved models (git-ignored)
logs/                     # TensorBoard logs (git-ignored)
```

## Reward shaping

| Term | Description |
|---|---|
| `w_alive` | constant +1 per step |
| `w_height · exp(-(h_target-h)²/σ)` | reward for matching target pelvis height |
| `w_upright · (z_body · z_world)` | reward for staying upright |
| `w_vel · exp(-(v_target-v_x)²/σ)` | reward for matching forward velocity |
| `-w_action_rate · ‖Δa‖²` | smooth action penalty |
| `-w_torque · ‖τ‖²` | energy efficiency penalty |

Set `v_target > 0` in `base.yaml` to transition from standing to walking.
