"""Reward and termination terms for the front-leg handstand walk.

In the handstand the torso points nose-down: body +x is world -z. That breaks
every term that assumes a level torso (body-frame velocity tracking, the
"upright" reward, the 30 deg fell-over check, heading from body +x), so this
module measures everything in a *handstand frame* instead:

* down axis  -- body +x, which should point at the floor.
* forward    -- the belly direction (body -z) flattened onto the floor. This is
                the way the dog faces while upside down, and it stays well
                defined for any tilt the task allows (it only degenerates when
                the torso is level, which terminates long before).
* left       -- world up x forward.
* yaw rate   -- spin about the world vertical axis.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


def _axis_w(asset: Entity, axis: tuple[float, float, float]) -> torch.Tensor:
  q = asset.data.root_link_quat_w
  v = torch.tensor(axis, device=q.device, dtype=q.dtype).expand(q.shape[0], 3)
  return quat_apply(q, v)


def handstand_tilt(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT):
  """Angle [rad] between body +x and world down (0 = perfect handstand)."""
  asset: Entity = env.scene[asset_cfg.name]
  down = _axis_w(asset, (1.0, 0.0, 0.0))
  return torch.acos(torch.clamp(-down[:, 2], -1.0, 1.0))


def _handstand_heading(asset: Entity) -> tuple[torch.Tensor, torch.Tensor]:
  belly = -_axis_w(asset, (0.0, 0.0, 1.0))[:, :2]
  fwd = belly / torch.clamp(torch.norm(belly, dim=1, keepdim=True), min=1e-6)
  left = torch.stack([-fwd[:, 1], fwd[:, 0]], dim=1)
  return fwd, left


def handstand_orientation(
  env: "ManagerBasedRlEnv", std: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """Reward the nose-down handstand pose, exp(-tilt^2 / std^2)."""
  tilt = handstand_tilt(env, asset_cfg)
  env.extras["log"]["Metrics/handstand_tilt_deg"] = torch.rad2deg(tilt).mean()
  return torch.exp(-torch.square(tilt) / std**2)


def handstand_track_lin_vel(
  env: "ManagerBasedRlEnv",
  command_name: str,
  std: float,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """Track (vx, vy) in the handstand frame, exp(-||err||^2 / std^2)."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  fwd, left = _handstand_heading(asset)
  v = asset.data.root_link_lin_vel_w[:, :2]
  vel = torch.stack([(v * fwd).sum(1), (v * left).sum(1)], dim=1)
  err = torch.sum(torch.square(command[:, :2] - vel), dim=1)
  env.extras["log"]["Metrics/handstand_error_vel_xy"] = torch.sqrt(err).mean()
  return torch.exp(-err / std**2)


def handstand_track_yaw(
  env: "ManagerBasedRlEnv",
  command_name: str,
  sigma: float,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """Track the yaw command as spin about world z, exp(-err^2 / sigma)."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  err = torch.square(command[:, 2] - asset.data.root_link_ang_vel_w[:, 2])
  env.extras["log"]["Metrics/handstand_error_yaw"] = torch.sqrt(err).mean()
  return torch.exp(-err / sigma)


def world_lin_vel_z_l2(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT):
  """Penalize vertical (world z) base velocity: bobbing up and down."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.root_link_lin_vel_w[:, 2])


def world_ang_vel_xy_l2(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT):
  """Penalize tipping rates (world x/y angular velocity), not the yaw spin."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_ang_vel_w[:, :2]), dim=1)


def joint_deviation_from_default_l2(
  env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """Penalize the selected joints away from the default (handstand) pose (L2)."""
  asset: Entity = env.scene[asset_cfg.name]
  default = asset.data.default_joint_pos
  assert default is not None
  ids = asset_cfg.joint_ids
  return torch.sum(torch.square(asset.data.joint_pos[:, ids] - default[:, ids]), dim=1)


def handstand_fell(
  env: "ManagerBasedRlEnv",
  limit_angle: float,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """Terminate once the torso tips more than ``limit_angle`` off the handstand."""
  return handstand_tilt(env, asset_cfg) > limit_angle
