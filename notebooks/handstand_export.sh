#!/bin/bash
# Export checkpoint N of the newest handstand run for the robot, then rehearse
# the robot's get-up with it in simulation (handstand_handoff_sim.py).
#   bash notebooks/handstand_export.sh 1750   ->  /content/handstand_policy_1750.json
# Runs from Colab's terminal while training keeps going in the notebook.
set -eo pipefail
N=${1:?usage: handstand_export.sh <checkpoint number>}
cd "$(dirname "$0")/.."
RUN=$(ls -td logs/rsl_rl/pupper_handstand/*/ | head -1)
OUT=/content/handstand_policy_$N.json
echo "run: $RUN  checkpoint: model_$N.pt"
export-pupper-policy Mjlab-Handstand-Flat-Pupper-v3 --checkpoint-file "$RUN/model_$N.pt" \
  --output "$OUT" 2>&1 | grep -v "^Module " | grep -E "INFO|parity|Wrote|Error|error" | tail -6
MUJOCO_GL=egl python notebooks/handstand_handoff_sim.py "$OUT" --video "/content/handoff_$N.mp4" \
  2>&1 | grep -v "^Module " | grep -vE "^\[|^\+|^\|" | tail -14
ls -la "$OUT"
