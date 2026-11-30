"""Rehearse the robot's handstand sequence in simulation, with the deploy JSON.

This is the get-up the robot runs (gemini_pupper's lab/part6_handstand.py and
robot/handstand.py), played
in MuJoCo against the exact ``policy.json`` the robot loads, through a Python copy
of the robot's ``neural_controller`` (pupper_gait_deploy/src/neural_controller.cpp):

  1. stand        the locomotion controller holds the standing pose
  2. stretch      controller ``handstand_hold`` activates: it eases the joints from
                  standing into the stretch over its 3 s init, then holds that pose
                  (its policy never fades in). The stretch IS the handstand pose,
                  lying flat: front legs straight forward, hind legs folded back.
                  Pupper says "Ready!"
  3. lift         a simulated person lifts the rear, pivoting Pupper on its front
                  feet, until the body is vertical, and keeps holding it there
  4. gate         vertical (within GATE_TILT_DEG of nose-down) and steady for
                  GATE_HOLD_S seconds in a row
  5. balance      controller ``handstand`` activates: 0.2 s init, then the policy
                  fades in over 1 s. The person keeps holding through the fade and
                  the policy's 20-frame history fill; then Pupper says "Let go!"
  6. release      the person lets go: balance, walk forward, turn
  7. shove        a hard push; the fall check (tilt past FALL_TILT_DEG from the
                  handstand) relaxes the motors, the way the robot does

The replica copies the controller's quirks that matter for this policy: the
history starts as 20 "level robot" frames (gravity 0,0,-1), no frame is pushed
during the init, the fade scales both the action and the last_action observation,
and the policy runs every 5th 250 Hz tick (50 Hz).

Usage (repo root):
  python notebooks/handstand_handoff_sim.py path/to/policy.json [--video out.mp4]
A run's policy.json is in its log dir (logs/rsl_rl/pupper_handstand/<run>/).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

import mjlab.tasks  # noqa: F401  (registers the tasks)
from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import DEFAULT_POSE, JOINT_NAMES
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.pupper.export import json_forward
from mjlab.tasks.registry import load_env_cfg

TASK = "Mjlab-Handstand-Flat-Pupper-v3"

# --- The robot sequence's numbers. Keep in step with gemini_pupper's
# robot/handstand.py, which runs the same sequence on the robot. ---
STRETCH_S = 3.0  # handstand_hold's init_duration: standing -> stretch
INIT_KP, INIT_KD = 7.5, 0.25  # the course controller's init_kps / init_kds
BALANCE_INIT_S = 0.2  # handstand's init_duration
BALANCE_FADE_S = 1.0  # handstand's fade_in_duration
LET_GO_AFTER_S = 0.5  # after the fade: the 20-frame history is real by then
GATE_TILT_DEG = 10.0  # "vertical": body nose axis within this of straight down
GATE_GYRO = 1.0  # rad/s: and not swinging
GATE_HOLD_S = 2.0  # ... for this long in a row
FALL_TILT_DEG = 45.0  # off the handstand: fallen (training's termination)

PHYS_DT = 0.004
POLICY_EVERY = 5  # 250 Hz ticks per policy step: 50 Hz
DELAY_STEPS = 4  # 16 ms actuator latency, as in training
# Torso box for this rehearsal: the training model has no torso collision geom
# (feet and knees only), but here Pupper lies on its belly. Half-sizes from the
# spider stance (base 4.2 cm up = torso bottom 3.2 cm below the base origin).
TORSO_HALF = (0.105, 0.055, 0.032)


@dataclass
class Controller:
  """A Python copy of neural_controller's update loop for one activation."""

  policy: dict
  init_duration: float
  fade_in_duration: float
  init_q: np.ndarray
  t0: float

  def __post_init__(self):
    self.default = np.asarray(self.policy["default_joint_pos"])
    self.lo = np.asarray(self.policy["joint_lower_limits"])
    self.hi = np.asarray(self.policy["joint_upper_limits"])
    self.scale = float(self.policy["action_scale"])
    self.kp, self.kd = float(self.policy["kp"]), float(self.policy["kd"])
    n, h = (
      int(self.policy["single_observation_size"]),
      int(self.policy["observation_history"]),
    )
    self.n, self.h = n, h
    self.obs = np.zeros(n * h)
    for i in range(h):  # the activation's "level robot" history
      self.obs[i * n + 3 + 2] = -1.0
    self.tick = -1
    self.last = np.zeros(12)  # last_action: the previous step's fade * action
    self.target = self.default.copy()
    self.gains = (INIT_KP, INIT_KD)
    clip = self.policy.get("command_clip", {})
    self.clip = {k: clip.get(k, [-9, 9]) for k in ("vx", "vy", "wz")}

  def update(self, t, q, gyro_b, grav_b, cmd):
    ts = t - self.t0
    if ts < self.init_duration:
      a = ts / self.init_duration
      self.target = self.init_q * (1 - a) + self.default * a
      self.gains = (INIT_KP, INIT_KD)
      return
    fade = min((ts - self.init_duration) / self.fade_in_duration, 1.0)
    self.gains = (self.kp, self.kd)
    self.tick = (self.tick + 1) % POLICY_EVERY
    if self.tick != 0:
      return
    c = [
      float(np.clip(v, *self.clip[k]))
      for v, k in zip(cmd, ("vx", "vy", "wz"), strict=True)
    ]
    frame = np.concatenate([gyro_b, grav_b, c, [0, 0, 1], q - self.default, self.last])
    self.obs = np.concatenate([frame, self.obs[: -self.n]])  # newest first
    action = json_forward(self.policy, np.clip(self.obs, -100, 100)[None])[0]
    self.last = fade * action  # the robot writes it after shifting the history
    self.target = np.clip(self.default + fade * action * self.scale, self.lo, self.hi)


def build_model(env: ManagerBasedRlEnv) -> mujoco.MjModel:
  spec = env.scene.spec.copy()
  base = spec.body("robot/base_link")
  base.add_geom(
    name="torso_box",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=TORSO_HALF,
    contype=1,
    conaffinity=1,
    friction=(0.6, 0.02, 0.01),
    rgba=(0, 0, 0, 0),
  )
  m = spec.compile()
  src = env.sim.mj_model.opt
  for f in (
    "timestep",
    "integrator",
    "cone",
    "impratio",
    "iterations",
    "ls_iterations",
    "disableflags",
  ):
    setattr(m.opt, f, getattr(src, f))
  return m


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("policy", type=Path)
  p.add_argument("--video", type=Path, default=None)
  p.add_argument("--no-shove", action="store_true")
  a = p.parse_args()
  policy = json.loads(a.policy.read_text())

  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  m = build_model(env)
  d = mujoco.MjData(m)
  jq = np.array([m.jnt_qposadr[m.joint(f"robot/{n}").id] for n in JOINT_NAMES])
  act = np.array([m.actuator(f"robot/{n}").id for n in JOINT_NAMES])
  base = m.body("robot/base_link").id
  root_q = m.jnt_qposadr[m.body_jntadr[base]]
  root_v = m.jnt_dofadr[m.body_jntadr[base]]
  floor_feet = [m.site(f"robot/leg_front_{s}_3_foot_site").id for s in ("r", "l")]

  # Standing start.
  d.qpos[root_q : root_q + 7] = [0, 0, 0.16, 1, 0, 0, 0]
  d.qpos[jq] = DEFAULT_POSE
  mujoco.mj_forward(m, d)

  renderer = mujoco.Renderer(m, 360, 480) if a.video else None
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
  cam.trackbodyid = base
  cam.distance, cam.elevation, cam.azimuth = 0.9, -15, 120
  frames: list[np.ndarray] = []

  def set_gains(kp, kd):
    m.actuator_gainprm[act, 0] = kp
    m.actuator_biasprm[act, 1] = -kp
    m.actuator_biasprm[act, 2] = -kd

  def handstand_tilt():
    R = d.xmat[base].reshape(3, 3)
    return math.degrees(math.acos(np.clip(-R[2, 0], -1, 1)))

  pending = [np.asarray(DEFAULT_POSE)] * DELAY_STEPS
  log: list[str] = []
  t = 0.0
  phase = "stand"
  ctrl: Controller | None = None
  stand_target = np.asarray(DEFAULT_POSE)
  relaxed = False
  gate_since = None
  lift_start = None
  t_switch = t_release = t_shove = None
  peak_tilt_after_release = 0.0
  fell_at = None
  cmd = (0.0, 0.0, 0.0)
  t_end = 30.0

  def say(text):
    log.append(f"{t:6.2f}s  Pupper: {text}")

  while t < t_end:
    q = d.qpos[jq].copy()
    R = d.xmat[base].reshape(3, 3)
    gyro_b = d.qvel[root_v + 3 : root_v + 6].copy()
    grav_b = R.T @ np.array([0, 0, -1.0])
    tilt = handstand_tilt()

    # ---- the sequence (what part6_handstand.py does on the robot) ----
    if phase == "stand" and t >= 1.0:
      phase = "stretch"
      ctrl = Controller(policy, STRETCH_S, 1e9, q, t)
      log.append(f"{t:6.2f}s  activate handstand_hold (stretch over {STRETCH_S:g} s)")
    elif phase == "stretch" and t >= 1.0 + STRETCH_S + 0.5:
      say("Ready!")
      phase, lift_start = "lift", t
    elif phase == "lift":
      steady = tilt < GATE_TILT_DEG and np.linalg.norm(gyro_b) < GATE_GYRO
      gate_since = (gate_since or t) if steady else None
      if gate_since is not None and t - gate_since >= GATE_HOLD_S:
        log.append(
          f"{t:6.2f}s  vertical for {GATE_HOLD_S:g} s (tilt {tilt:.1f} deg): activate handstand"
        )
        ctrl = Controller(policy, BALANCE_INIT_S, BALANCE_FADE_S, q, t)
        phase, t_switch = "balance", t
    elif (
      phase == "balance"
      and t - t_switch >= BALANCE_INIT_S + BALANCE_FADE_S + LET_GO_AFTER_S
    ):
      say("Let go!")
      phase, t_release = "free", t
    elif phase == "free" and not relaxed:
      peak_tilt_after_release = max(peak_tilt_after_release, tilt)
      since = t - t_release
      cmd = (
        (0.0, 0.0, 0.0)
        if since < 6
        else (0.2, 0.0, 0.0)
        if since < 10
        else (0.0, 0.0, 0.5)
        if since < 13
        else (0.0, 0.0, 0.0)
      )
      if not a.no_shove and not relaxed and since >= 14 and t_shove is None:
        t_shove = t
        log.append(f"{t:6.2f}s  shove")
    # The fall check runs from the switch on (the person may let go early).
    if phase in ("balance", "free") and not relaxed and tilt > FALL_TILT_DEG:
      relaxed, fell_at = True, t
      say("@#$%! (fall: motors relaxed)")
      log.append(f"{t:6.2f}s  tilt {tilt:.0f} deg > {FALL_TILT_DEG:g}: relax")

    # ---- the controllers ----
    if relaxed:
      target, kp, kd = q, 0.0, 0.1  # relaxed: estop_kd damping only
    elif ctrl is None:
      target, (kp, kd) = stand_target, (policy["kp"], policy["kd"])
    else:
      ctrl.update(t, q, gyro_b, grav_b, cmd)
      target, (kp, kd) = ctrl.target, ctrl.gains
    set_gains(kp, kd)
    pending.append(np.asarray(target))
    d.ctrl[act] = pending.pop(0)

    # ---- the person ----
    d.xfrc_applied[base] = 0
    if phase in ("lift", "balance"):
      # Grab the rear of the torso and swing it up and over the front feet:
      # the target point moves along a circle about the front feet.
      feet = np.mean([d.site_xpos[s] for s in floor_feet], axis=0)
      rear = d.xpos[base] - 0.1 * R[:, 0]  # 10 cm behind the base origin
      radius = 0.24 + 0.1
      ang = min((t - lift_start) / 2.5, 1.0) * (math.pi / 2)  # 0: flat, 90: vertical
      head = R[:, 0].copy()
      head[2] = 0
      head /= max(np.linalg.norm(head), 1e-6)
      goal = feet + radius * (-math.cos(ang) * head + np.array([0, 0, math.sin(ang)]))
      vel = d.qvel[root_v : root_v + 3]
      force = np.clip(60.0 * (goal - rear) - 3.0 * vel, -25, 25)
      mujoco.mj_applyFT(m, d, force, np.zeros(3), rear, base, d.qfrc_applied)
    if t_shove is not None and t - t_shove < 0.1:
      d.xfrc_applied[base, :3] = [0, 25.0, 0]

    mujoco.mj_step(m, d)
    d.qfrc_applied[:] = 0
    t += PHYS_DT
    if renderer is not None and int(round(t / PHYS_DT)) % 10 == 0:
      renderer.update_scene(d, cam)
      frames.append(renderer.render())

  print("\n".join(log))
  fell_before_shove = fell_at is not None and (t_shove is None or fell_at < t_shove)
  print()
  print(
    f"stretch, lift, 2 s vertical gate:  {'PASS' if t_switch else 'FAIL (never vertical)'}"
  )
  if t_release is None:
    print("balance after 'Let go!':           FAIL (fell before the release)")
  else:
    verdict = "FAIL (fell)" if fell_before_shove else "PASS"
    print(
      f"balance after 'Let go!':           {verdict}, peak tilt "
      f"{peak_tilt_after_release:.1f} deg"
    )
  if t_shove:
    caught = fell_at is not None and fell_at > t_shove
    print(
      "shove:                             "
      + (
        f"fell, caught and relaxed after {fell_at - t_shove:.2f} s"
        if caught
        else "stayed up"
      )
    )
  if a.video and frames:
    import mediapy

    mediapy.write_video(str(a.video), frames, fps=round(1 / (PHYS_DT * 10)))
    print("video:", a.video)


if __name__ == "__main__":
  main()
