"""Finite rollout using only upstream mjlab constructors, before the project adapter."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('MPLCONFIGDIR', str(Path('outputs/matplotlib').resolve()))
os.environ.setdefault('WARP_CACHE_PATH', str(Path('outputs/warp_cache').resolve()))
import torch
import mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', default='models/g1_velocity_toolbot/checkpoints/model_2999.pt')
parser.add_argument('--device', default='cuda:0')
parser.add_argument('--steps', type=int, default=1000)
parser.add_argument('--output', default='reports/g1_native_rollout.json')
args = parser.parse_args()
if not args.device.startswith('cuda') or not torch.cuda.is_available():
    raise RuntimeError('This check requires GPU physics; no CPU fallback')
torch.set_num_threads(1)
cfg = load_env_cfg('Mjlab-Velocity-Flat-Unitree-G1', play=True)
cfg.seed = 42
cfg.scene.num_envs = 1
# Pin a valid native velocity command; retain native play physics/DR/termination settings.
cmd = cfg.commands['twist']
cmd.heading_command = False
cmd.ranges.heading = None
cmd.rel_standing_envs = cmd.rel_heading_envs = cmd.rel_world_envs = cmd.rel_forward_envs = 0.
cmd.ranges.lin_vel_x = (0.4, 0.4)
cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0., 0.)
raw = ManagerBasedRlEnv(cfg, device=args.device)
env = None
try:
    env = RslRlVecEnvWrapper(raw)
    runner = MjlabOnPolicyRunner(env, asdict(load_rl_cfg('Mjlab-Velocity-Flat-Unitree-G1')), device=args.device)
    state = torch.load(args.checkpoint, weights_only=True, map_location=args.device)
    runner.alg.load(state, {'actor': True}, strict=True)
    policy = runner.get_inference_policy(device=args.device)
    obs = env.get_observations()
    start_qpos = raw.sim.data.qpos.clone()
    resets = 0
    speeds = []
    with torch.inference_mode():
        for _ in range(args.steps):
            action = policy(obs)
            if action.shape != (1, 29) or not torch.isfinite(action).all():
                raise ValueError('Invalid native policy actions')
            obs, rewards, done, extras = env.step(action)
            resets += int(done.sum())
            speeds.append(float(raw.scene['robot'].data.root_link_lin_vel_b[0, 0]))
    torch.cuda.synchronize()
    changed = not torch.equal(start_qpos, raw.sim.data.qpos)
    if not changed or not torch.isfinite(raw.sim.data.qpos).all():
        raise ValueError('GPU physics did not advance to a finite new state')
    result = {'task': 'Mjlab-Velocity-Flat-Unitree-G1', 'device': args.device,
              'gpu': torch.cuda.get_device_name(), 'steps': args.steps,
              'simulated_s': args.steps * raw.step_dt, 'auto_resets': resets,
              'mean_vx_m_s': sum(speeds) / len(speeds), 'physics_state_changed': changed,
              'actor_shape': list(obs['actor'].shape), 'actions': env.num_actions,
              'torch': torch.__version__, 'cuda_runtime': torch.version.cuda}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(result)
finally:
    (env if env is not None else raw).close()
