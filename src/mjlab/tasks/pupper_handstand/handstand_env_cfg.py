"""Handstand walk: Pupper balances and walks on its two FRONT legs.

Why the front legs and not the hind legs (worked out from ``pupper_v3.xml``):

* Mass. The 1.5 kg torso's COM sits 2.5 cm ahead of the body center, so the
  whole robot's COM is ~1 cm forward: 6.4 cm from the front hip axis versus
  8.6 cm from the back one. Less lever arm to get over the support feet.
* Stance. The front hips are 16.7 cm apart, the back ones 14.5 cm: a wider
  base against tipping sideways.
* Joint range. Standing on the hind legs means swinging them to point along
  body -x, which is the hip's -1.22 rad limit (no room left to step). The
  front legs point along body +x at ~1.9 rad, comfortably inside the 2.51 rad
  limit, so the policy can step both ways.

Everything else (actuators, latency, domain randomization, the 36-dim
proprioceptive actor, the privileged critic) is the flat Pupper velocity task.
The episode STARTS in the handstand, so the policy learns to balance and walk;
kicking up into it from four legs is a separate, harder skill.
"""

from __future__ import annotations

import math

from mjlab.asset_zoo.robots.pupper_v3.pupper_constants import JOINT_NAMES
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import is_alive, is_terminated
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.pupper import mdp
from mjlab.tasks.pupper.pupper_env_cfg import pupper_flat_env_cfg
from mjlab.tasks.pupper_handstand import handstand_mdp as hs
from mjlab.tasks.velocity.mdp import illegal_contact

# Handstand pose, JOINT_NAMES order (_1 hip fore/aft, _2 abduction, _3 knee).
# Front legs point straight at the floor with the feet under the whole-robot
# COM (solved with forward kinematics); hind legs fold up toward the sky.
HANDSTAND_POSE: tuple[float, ...] = (
  1.94, 0.0, -0.52,
  -1.94, 0.0, 0.52,
  -1.0, 0.0, -1.2,
  1.0, 0.0, 1.2,
)  # fmt: skip

# base_link height with the front feet on the floor (foot x in the body frame
# plus the 2 cm foot sphere).
HANDSTAND_HEIGHT: float = 0.237
# Height the reward asks for: under load the knees give ~2 cm (PD-hold test).
HANDSTAND_TARGET_HEIGHT: float = 0.225

# Torso pitched +90 deg about y: body +x (the nose) points at the floor.
HANDSTAND_QUAT: tuple[float, float, float, float] = (
  math.sqrt(0.5),
  0.0,
  math.sqrt(0.5),
  0.0,
)

HANDSTAND_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, HANDSTAND_HEIGHT + 0.005),
  rot=HANDSTAND_QUAT,
  joint_pos=dict(zip(JOINT_NAMES, HANDSTAND_POSE, strict=True)),
  joint_vel={".*": 0.0},
)

# Commands, in the handstand frame (forward = where the belly faces).
HANDSTAND_MAX_LIN_VEL_X: tuple[float, float] = (-0.2, 0.3)
HANDSTAND_MAX_LIN_VEL_Y: float = 0.1
HANDSTAND_MAX_ANG_VEL_Z: float = 0.6

# Command curriculum (iteration, vx range, vy, yaw). Balance first, then walk.
_STEPS_PER_ITER = 24
HANDSTAND_COMMAND_STAGES: tuple[tuple[int, tuple[float, float], float, float], ...] = (
  (0, (-0.03, 0.03), 0.0, 0.1),
  (300, (-0.1, 0.15), 0.05, 0.3),
  (800, HANDSTAND_MAX_LIN_VEL_X, HANDSTAND_MAX_LIN_VEL_Y, HANDSTAND_MAX_ANG_VEL_Z),
)

# Termination: tipped more than this off vertical, or base this low.
HANDSTAND_FELL_ANGLE: float = math.radians(45.0)
HANDSTAND_MIN_HEIGHT: float = 0.15

# The designed reward weights. The notebook prints these and lets you override
# any of them before training. Positive = reward, negative = penalty.
HANDSTAND_REWARD_WEIGHTS: dict[str, float] = {
  # --- Task: stay in the handstand, at height, and follow the command. ---
  "handstand_orientation": 4.0,  # main signal: nose straight down
  "handstand_height": 1.5,  # front legs extended, not collapsing
  "track_lin_vel": 3.0,  # walk where commanded (handstand frame)
  "track_yaw": 1.5,  # spin where commanded (about world z)
  "alive": 0.5,  # every surviving step is worth something
  "front_air_time": 0.5,  # take real steps when told to move
  # --- Falling and bad contacts. ---
  "termination": -10.0,  # falling costs ~20 steps of 'alive'
  "front_knee_ground": -2.0,  # no kneeling on the front knees
  "self_collision_l": -1.0,
  "self_collision_r": -1.0,
  # --- Stability. ---
  "lin_vel_z": -1.0,  # no bouncing
  "tip_rate": -0.1,  # damp the world x/y angular rates (tipping)
  "front_foot_slip": -0.5,  # planted feet stay planted
  # --- Posture and smoothness. ---
  "hind_leg_pose": -0.3,  # keep the hind legs folded (a light counterweight)
  "front_abduction": -0.1,  # front legs straight under the shoulders
  "stand_still_joint_velocity": -0.05,
  "action_rate_l2": -0.02,  # light: balancing needs quick corrections
  "joint_torques_l2": -2.0e-4,
  "joint_acc_l2": -1.5e-7,
}


def pupper_handstand_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = pupper_flat_env_cfg(play=play)

  # Swap in the handstand as the default pose: the reset, the action offset
  # (target = default + 0.75 * action) and the pose penalties all follow it.
  cfg.scene.entities["robot"].init_state = HANDSTAND_KEYFRAME

  # Contact sensors for the front feet (air time, slip), the front knees, and
  # anything on the hind legs touching the floor (that is a fall).
  def _ground(name: str, mode: str, pattern: str, air: bool = False):
    return ContactSensorCfg(
      name=name,
      primary=ContactMatch(mode=mode, pattern=pattern, entity="robot"),  # type: ignore[arg-type]
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      track_air_time=air,
    )

  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    _ground("front_feet_contact", "subtree", r"^leg_front_(r|l)_3$", air=True),
    _ground("front_knee_contact", "geom", r"^leg_front_(r|l)_2_collision$"),
    _ground("hind_leg_contact", "geom", r"^leg_back_(r|l)_(2|3)_collision$"),
  )

  # Reset: spin the handstand to any heading. The reset composes the sampled
  # rotation in the BODY frame, and body x is world vertical here, so "roll"
  # is the heading. Small pitch/yaw = a slight random tilt to recover from.
  reset = cfg.events["reset_base"]
  reset.params["pose_range"] = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (0.0, 0.01),
    "roll": (-math.pi, math.pi),
    "pitch": (-0.1, 0.1),
    "yaw": (-0.1, 0.1),
  }
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)

  # Commands.
  twist = cfg.commands["twist"]
  assert isinstance(twist, mdp.PupperVelocityCommandCfg)
  twist.debug_vis = False  # its arrows assume a level torso
  twist.rel_standing_envs = 0.25  # plenty of pure balancing
  twist.rel_forward_envs = 0.15
  twist.rel_turn_envs = 0.1
  twist.turn_min = 0.15
  cfg.curriculum = {}
  if play:
    stage = HANDSTAND_COMMAND_STAGES[-1]
  else:
    stage = HANDSTAND_COMMAND_STAGES[0]
    cfg.curriculum["command_vel"] = CurriculumTermCfg(
      func=mdp.commands_vel,
      params={
        "command_name": "twist",
        "velocity_stages": [
          {
            "step": it * _STEPS_PER_ITER,
            "lin_vel_x": vx,
            "lin_vel_y": (-vy, vy),
            "ang_vel_z": (-wz, wz),
          }
          for it, vx, vy, wz in HANDSTAND_COMMAND_STAGES
        ],
      },
    )
  twist.ranges.lin_vel_x = stage[1]
  twist.ranges.lin_vel_y = (-stage[2], stage[2])
  twist.ranges.ang_vel_z = (-stage[3], stage[3])

  # Rewards: a fresh menu (the level-torso terms do not apply here).
  front = SceneEntityCfg("robot", joint_names=(r"leg_front_.*",))
  w = HANDSTAND_REWARD_WEIGHTS
  cfg.rewards = {
    "handstand_orientation": RewardTermCfg(
      func=hs.handstand_orientation, weight=w["handstand_orientation"],
      params={"std": 0.35},
    ),
    "handstand_height": RewardTermCfg(
      func=mdp.base_height, weight=w["handstand_height"],
      params={"target_height": HANDSTAND_TARGET_HEIGHT, "std": 0.03},
    ),
    "track_lin_vel": RewardTermCfg(
      func=hs.handstand_track_lin_vel, weight=w["track_lin_vel"],
      params={"command_name": "twist", "std": 0.1},
    ),
    "track_yaw": RewardTermCfg(
      func=hs.handstand_track_yaw, weight=w["track_yaw"],
      params={"command_name": "twist", "sigma": 0.25},
    ),
    "alive": RewardTermCfg(func=is_alive, weight=w["alive"]),
    "front_air_time": RewardTermCfg(
      func=mdp.feet_air_time, weight=w["front_air_time"],
      params={
        "sensor_name": "front_feet_contact", "threshold_min": 0.05,
        "threshold_max": 0.3, "command_name": "twist", "command_threshold": 0.05,
      },
    ),
    "termination": RewardTermCfg(func=is_terminated, weight=w["termination"]),
    "front_knee_ground": RewardTermCfg(
      func=mdp.self_collision_cost, weight=w["front_knee_ground"],
      params={"sensor_name": "front_knee_contact", "force_threshold": 1.0},
    ),
    **{
      f"self_collision_{s}": RewardTermCfg(
        func=mdp.self_collision_cost, weight=w[f"self_collision_{s}"],
        params={"sensor_name": f"self_collision_{s}", "force_threshold": 1.0},
      )
      for s in ("l", "r")
    },
    "lin_vel_z": RewardTermCfg(func=hs.world_lin_vel_z_l2, weight=w["lin_vel_z"]),
    "tip_rate": RewardTermCfg(func=hs.world_ang_vel_xy_l2, weight=w["tip_rate"]),
    "front_foot_slip": RewardTermCfg(
      func=mdp.feet_slip, weight=w["front_foot_slip"],
      params={
        "sensor_name": "front_feet_contact", "command_name": "twist",
        "command_threshold": 0.0,
        "asset_cfg": SceneEntityCfg(
          "robot",
          site_names=("leg_front_r_3_foot_site", "leg_front_l_3_foot_site"),
        ),
      },
    ),
    "hind_leg_pose": RewardTermCfg(
      func=hs.joint_deviation_from_default_l2, weight=w["hind_leg_pose"],
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r"leg_back_.*",))},
    ),
    "front_abduction": RewardTermCfg(
      func=hs.joint_deviation_from_default_l2, weight=w["front_abduction"],
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r"leg_front_._2",))},
    ),
    "stand_still_joint_velocity": RewardTermCfg(
      func=mdp.stand_still_joint_velocity, weight=w["stand_still_joint_velocity"],
      params={"command_name": "twist", "command_threshold": 0.05, "asset_cfg": front},
    ),
    "action_rate_l2": RewardTermCfg(
      func=mdp.action_rate_l2, weight=w["action_rate_l2"]
    ),
    "joint_torques_l2": RewardTermCfg(
      func=mdp.joint_torques_l2, weight=w["joint_torques_l2"]
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=w["joint_acc_l2"]),
  }  # fmt: skip

  # Terminations: the level-torso fell_over check would fire at once.
  cfg.terminations.pop("fell_over", None)
  cfg.terminations["handstand_fell"] = TerminationTermCfg(
    func=hs.handstand_fell, params={"limit_angle": HANDSTAND_FELL_ANGLE}
  )
  cfg.terminations["too_low"] = TerminationTermCfg(
    func=mdp.root_height_below_minimum,
    params={"minimum_height": HANDSTAND_MIN_HEIGHT},
  )
  cfg.terminations["hind_leg_down"] = TerminationTermCfg(
    func=illegal_contact,
    params={"sensor_name": "hind_leg_contact", "force_threshold": 1.0},
  )
  return cfg
