#!/bin/zsh
# The simulated golfers of the head to head (configs/experiments/head_to_head.yaml), about 15 min. Finished sets are kept.
cd /Users/aaronmiles/Documents/Analyses/GolfFittingPFN
for s in h2h_tier_f:20320201 h2h_tier_f_no_credit:20320201 h2h_several_clubs:20320202 h2h_generations:20320203; do
  name=${s%%:*} run=runs/${s%%:*}-seed${s##*:} log=runs/logs/${s%%:*}.log
  if [[ -d $run ]] && grep -q "written to" $log 2>/dev/null; then echo "have $run"; continue; fi
  uv run python scripts/generate_tasks.py configs/experiments/$name.yaml --workers 9 > $log 2>&1
  echo "$(date) exit $? $run"
done
