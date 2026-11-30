from mjlab.tasks.pupper.rl import PupperOnPolicyRunner
from mjlab.tasks.pupper_gait.rl_cfg import pupper_gait_ppo_runner_cfg
from mjlab.tasks.pupper_handstand.handstand_env_cfg import pupper_handstand_env_cfg
from mjlab.tasks.registry import register_mjlab_task

# Handstand walk: balance and walk on the two front legs (see handstand_env_cfg
# for why the front legs). Starts every episode in the handstand.
_handstand_rl = pupper_gait_ppo_runner_cfg()
_handstand_rl.experiment_name = "pupper_handstand"
# Start with gentler exploration noise than the walking tasks (1.0): random
# flailing at full noise topples the handstand in ~0.3 s and its joint-accel and
# tip-rate penalties outweigh every positive term, which teaches "fall fast".
_handstand_rl.actor.distribution_cfg["init_std"] = 0.5
register_mjlab_task(
  task_id="Mjlab-Handstand-Flat-Pupper-v3",
  env_cfg=pupper_handstand_env_cfg(),
  play_env_cfg=pupper_handstand_env_cfg(play=True),
  rl_cfg=_handstand_rl,
  runner_cls=PupperOnPolicyRunner,
)
