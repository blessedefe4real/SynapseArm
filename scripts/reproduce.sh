#!/usr/bin/env bash
# Regenerate SynapseArm's results.
#
#   scripts/reproduce.sh quick   # ~6 min: tests, then redraw every MuJoCo figure from the saved results
#   scripts/reproduce.sh paper   # ~6-7 h on 2 cores: every number and figure in the fault-detection study
#                                #   (UR5e and Panda; main and strict false-alarm runs)
#   scripts/reproduce.sh all     # paper + every other experiment in the README (~8 h)
#
# Seeds are fixed throughout; reruns have reproduced every detector's AUC exactly. Install the exact
# versions first: pip install -r requirements-lock.txt (PyTorch from the CPU index, see that file).
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-quick}"
run() { echo; echo "== $* =="; "$@"; }

case "$mode" in
  quick)
    run python -m pytest -q
    for args in "" "--robot panda" "--strict" "--strict --robot panda"; do
      run python scripts/mujoco_fault_detection.py --plot-only $args
    done
    ;;
  paper|all)
    for args in "" "--robot panda" "--strict" "--strict --robot panda"; do
      run python scripts/mujoco_fault_detection.py $args
    done
    if [ "$mode" = all ]; then
      for s in fault_detection arm_learning train_neural_ik tune_controller train_rl_controller \
               learn_dynamics train_dexterity_map plot_workspace; do
        run python "scripts/$s.py"
      done
    fi
    run python -m pytest -q
    ;;
  *) echo "usage: $0 [quick|paper|all]" >&2; exit 2 ;;
esac
echo; echo "Done. Results are in results/; compare with the tables in README.md."
