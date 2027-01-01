#!/bin/zsh
# The simulated golfers that judge v5 against the network in use (configs/experiments/h2h_v5.yaml): 360,448, about 1 h 45 min. Finished sets are kept.
#   caffeinate -i zsh scripts/h2h_v5_sets.sh
cd /Users/aaronmiles/Documents/Analyses/GolfFittingPFN
for s in kept:20320301 told:20320301 untold:20320301 mix:20320302 several_clubs:20320303 generations:20320304; do
  name=h2h_v5_${s%%:*} run=runs/h2h_v5_${s%%:*}-seed${s##*:} log=runs/logs/h2h_v5_${s%%:*}.log
  if [[ -d $run ]] && grep -q "written to" $log 2>/dev/null; then echo "have $run"; continue; fi
  uv run python scripts/generate_tasks.py configs/experiments/$name.yaml --workers 9 > $log 2>&1
  echo "$(date) exit $? $run"
done
