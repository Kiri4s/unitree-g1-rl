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

### Ryzen 9 HX + RTX 5070 Ti laptop (Ubuntu WSL)

The laptop profiles target 16 physical CPU cores / 32 threads and 23 GiB of
WSL RAM. Complete Setup above first, including downloading `models/g1/scene.xml`.
Keep the repository in the Linux filesystem (for example `~/projects`), plug in
the laptop, and select its performance power/fan mode for the hardware check.

Verify that PyTorch can actually execute a CUDA operation before training:

```bash
uv run python -c 'import torch; print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda); assert torch.cuda.is_available(), "CUDA unavailable in WSL"; print(torch.cuda.get_device_name(0)); x = torch.randn(256, 256, device="cuda"); print("CUDA matmul:", (x @ x).mean().item()); torch.cuda.synchronize()'
uv run scripts/smoke_test.py
```

If CUDA is unavailable, check GPU access in your WSL terminal with `nvidia-smi`
(or `/usr/lib/wsl/lib/nvidia-smi` if it is outside PATH). WSL uses the NVIDIA
**Windows** display driver; see the [NVIDIA WSL setup guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).
For a PyTorch architecture/driver mismatch, use a compatible CUDA build from the
[PyTorch installation selector](https://pytorch.org/get-started/locally/).

| Profile | CPU workers | Actor/critic hidden layers | GPU minibatch | Steps |
|---|---:|---|---:|---:|
| `configs/laptop_train.yaml` | 16 | 512, 512 | 1,024 | 50 million |
| `configs/laptop_standing.yaml` | 16 | 512, 512 | 1,024 | 50 million |
| `configs/laptop_stress.yaml` | 24 | 1,024, 1,024 | 4,096 | 2,457,600 |

Run the heavier hardware check:

```bash
uv run scripts/train.py --config configs/laptop_stress.yaml --exp_name g1_laptop_stress
```

Run the training profile (or add `--total_timesteps 1048576` for a shorter comparison):

```bash
uv run scripts/train.py --config configs/laptop_train.yaml --exp_name g1_laptop
```

The laptop profiles select CUDA, limit native CPU threads per worker to one, log every
rollout, and disable the Kaggle wall-clock cutoff. `--device cpu` overrides the
profile for a CPU comparison. Checkpoints include normalization statistics.
The stress profile changes the policy size and batch size; use a new experiment
name and start a fresh policy when switching profiles, since resuming restores
the saved policy and PPO settings.

For learning to stand, use the standing profile with a fresh experiment:

```bash
uv run scripts/train.py --config configs/laptop_standing.yaml --exp_name g1_standing_v2
```

This profile lowers the torque cost, adds a fall penalty, and uses smaller PPO
updates (`learning_rate=0.0001`, five epochs, `target_kl=0.02`). Initial policy
standard deviation is about 0.37, and `gamma=0.999` gives an approximately
eight-second discount horizon at the model's 125 Hz control rate. These are
starting settings to evaluate, not a guarantee that standing will converge.
Do not resume the old stress policy: the previous-action observation timing and
torque penalty calculation have been corrected, changing the training problem.

Training logs `rollout/ep_rew_mean` and `rollout/ep_len_mean`. Every 245,760 total
transitions, it evaluates ten episodes using fixed held-out reset seeds and
logs `eval/mean_reward`, `eval/mean_ep_length`, and `eval/success_rate`.
Success requires completing all 1,000 steps without falling (eight simulated
seconds). The best policy is ranked by success rate, then episode length, then
reward. It is saved as `best_model.zip` with `best_model_vecnorm.pkl` and
`best_metrics.json` in the experiment's checkpoint directory. Evaluation
history is stored in `eval/evaluations.npz`. Set `evaluation.freq: 0` to disable
periodic evaluation.

In separate terminals, inspect load and learning metrics:

```bash
nvidia-smi -l 1
uv run tensorboard --logdir logs --host 127.0.0.1
```

Compare `time/fps` after several policy updates, GPU power/utilization, and RAM
(`free -h`). Try `--n_envs 8`, `16`, and `24` with the **same** profile and step
budget, using different experiment names, to find the fastest worker count.
Reduce workers if memory approaches the WSL limit or swapping starts.

MuJoCo simulation runs on the CPU, while CUDA handles the policy. GPU utilization
will vary between rollout collection and policy optimization. These are starting
profiles, not measured optima or a promise of sustained 145 W GPU draw. SB3 notes
that MLP-based PPO can be faster on CPU; see its [PPO performance note](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html).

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

Evaluate the best standing checkpoint without requiring graphics:

```bash
uv run scripts/evaluate.py --model checkpoints/g1_standing_v2/best_model --config checkpoints/g1_standing_v2/config.yaml --n_episodes 20 --seed 20000 --no-video --output_dir eval_output/g1_standing_v2
```

Omit `--no-video` to record the first episode. On WSLg, prefix the command with
`MUJOCO_GL=glfw` if EGL cannot access the rendering device. Video FPS follows
the simulation control rate. Metrics include raw reward, episode length,
simulated duration, and full-episode success rate. Matching normalization
statistics are required; use `--vecnorm` to specify them for intermediate
checkpoints (named `g1_standing_v2_vecnormalize_<steps>_steps.pkl`).

## Project structure

```
envs/humanoid_env.py      # G1StandingEnv (Gymnasium)
configs/
  base.yaml               # shared hyperparameters
  local_debug.yaml        # 4 envs, 200k steps
  kaggle_train.yaml       # 32 envs, 50M steps
  laptop_train.yaml       # 16 envs, CUDA, 50M steps
  laptop_standing.yaml    # standing rewards, smaller PPO updates, KL limit
  laptop_stress.yaml      # 24 envs, larger policy/batches, hardware check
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
| `w_alive` | constant survival reward per step |
| `w_height · exp(-(h_target-h)²/σ)` | reward for matching target pelvis height |
| `w_upright · (z_body · z_world)` | reward for staying upright |
| `w_vel · exp(-(v_target-v_x)²/σ)` | reward for matching forward velocity |
| `-w_action_rate · ‖Δa‖²` | smooth action penalty |
| `-w_torque · ‖τ‖²` | energy efficiency penalty |
| `-w_termination` | penalty on falling; no penalty for reaching the time limit |

Set `v_target > 0` in `base.yaml` to transition from standing to walking.

Run regression checks and the G1 integration smoke test:

```bash
uv run python -m unittest discover -s tests -v
uv run scripts/smoke_test.py
```
