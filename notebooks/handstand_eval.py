"""Score a handstand-walk checkpoint and record a video of it.

Runs fixed commands (stand, forward, backward, sidestep, turn) on many envs at
once and reports, per command: how many robots stayed up the whole time, the
average tilt off vertical, and the velocity tracking errors. Then records one
robot doing a stand -> forward -> turn -> backward sequence to an mp4.

Usage (from the repo root):
  python notebooks/handstand_eval.py logs/rsl_rl/pupper_handstand/<run>/model_N.pt
      [--num-envs 256] [--seconds 5] [--video /content/handstand.mp4]
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import mediapy
import torch

import mjlab.tasks  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.pupper_handstand import handstand_mdp as hs
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Handstand-Flat-Pupper-v3"
# (name, vx, vy, yaw) in the handstand frame: forward = where the belly faces.
SCENARIOS = (
  ("stand still", 0.0, 0.0, 0.0),
  ("forward 0.2", 0.2, 0.0, 0.0),
  ("backward 0.15", -0.15, 0.0, 0.0),
  ("sidestep 0.1", 0.0, 0.1, 0.0),
  ("turn 0.5", 0.0, 0.0, 0.5),
)
VIDEO_SCRIPT = (("stand", 0.0, 0.0, 0.0, 3.0), ("forward", 0.2, 0.0, 0.0, 4.0),
                ("turn", 0.0, 0.0, 0.5, 3.0), ("backward", -0.15, 0.0, 0.0, 3.0))  # fmt: skip


def make_env(num_envs: int, device: str, render: bool):
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = num_envs
  cmd = cfg.commands["twist"]
  cmd.resampling_time_range = (1.0e9, 1.0e9)  # we set the command ourselves
  if render:
    cfg.viewer.height, cfg.viewer.width = 480, 640
  agent = load_rl_cfg(TASK)
  env = ManagerBasedRlEnv(
    cfg=cfg, device=device, render_mode="rgb_array" if render else None
  )
  return RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions), agent


def load_policy(env, agent, checkpoint: str, device: str):
  runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(
    env, asdict(agent), device=device
  )
  runner.load(checkpoint, load_cfg={"actor": True}, strict=True, map_location=device)
  return runner.get_inference_policy(device=device)


def set_command(env, vx: float, vy: float, wz: float) -> None:
  term = env.unwrapped.command_manager.get_term("twist")
  term.vel_command_b[:] = torch.tensor([vx, vy, wz], device=env.unwrapped.device)


@torch.no_grad()
def score(checkpoint: str, num_envs: int, seconds: float, device: str) -> None:
  env, agent = make_env(num_envs, device, render=False)
  policy = load_policy(env, agent, checkpoint, device)
  base = env.unwrapped
  robot = base.scene["robot"]
  steps = int(seconds / base.step_dt)
  print(f"\n{'command':15} {'stayed up':>9} {'tilt':>7} {'vel err':>8} {'yaw err':>8}")
  for name, vx, vy, wz in SCENARIOS:
    obs, _ = env.reset()
    fell = torch.zeros(num_envs, dtype=torch.bool, device=device)
    tilt = vel_err = yaw_err = 0.0
    for _ in range(steps):
      set_command(env, vx, vy, wz)
      obs = env.get_observations()
      obs, _, dones, extras = env.step(policy(obs))
      timeouts = extras.get("time_outs", torch.zeros_like(dones)).bool()
      fell |= dones.bool() & ~timeouts
      ok = ~fell
      fwd, left = hs._handstand_heading(robot)
      v = robot.data.root_link_lin_vel_w[:, :2]
      ev = torch.hypot((v * fwd).sum(1) - vx, (v * left).sum(1) - vy)
      ew = (robot.data.root_link_ang_vel_w[:, 2] - wz).abs()
      if ok.any():
        tilt += torch.rad2deg(hs.handstand_tilt(base))[ok].mean().item() / steps
        vel_err += ev[ok].mean().item() / steps
        yaw_err += ew[ok].mean().item() / steps
    up = 100.0 * (~fell).float().mean().item()
    print(f"{name:15} {up:8.1f}% {tilt:6.1f}d {vel_err:7.3f}  {yaw_err:7.3f}")
  print(
    "\nGood run: stand still >95% up, tilt <10 deg; walking >80% up, vel err <0.1 m/s."
  )


@torch.no_grad()
def record(checkpoint: str, video: Path, device: str) -> None:
  env, agent = make_env(1, device, render=True)
  policy = load_policy(env, agent, checkpoint, device)
  env.reset()
  frames = []
  for label, vx, vy, wz, secs in VIDEO_SCRIPT:
    for _ in range(int(secs / env.unwrapped.step_dt)):
      set_command(env, vx, vy, wz)
      env.step(policy(env.get_observations()))
      frames.append(env.unwrapped.render())
    print(f"  recorded {label}")
  mediapy.write_video(str(video), frames, fps=round(1 / env.unwrapped.step_dt))
  print("video:", video)


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("checkpoint")
  p.add_argument("--num-envs", type=int, default=256)
  p.add_argument("--seconds", type=float, default=5.0)
  p.add_argument("--video", type=Path, default=None)
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  a = p.parse_args()
  score(a.checkpoint, a.num_envs, a.seconds, a.device)
  if a.video is not None:
    record(a.checkpoint, a.video, a.device)


if __name__ == "__main__":
  main()
