#!/bin/zsh
# The simulated golfers that judge and calibrate the v4 network (configs/experiments/v4_marks.yaml). About 1 h; none of it
# depends on the network, so it can run before the training. Finished sets are kept.
#   caffeinate -i zsh scripts/v4_sets.sh
cd /Users/aaronmiles/Documents/Analyses/GolfFittingPFN
E=configs/experiments
L=runs/logs
make() {  # config, seed, extra arguments; a set is finished when its log says where it was written
  local name=$1 log=$L/v4_set_$1${3:+-$4}.log
  local run=runs/$name-seed$2${3:+-$4}
  if [[ -d $run ]] && grep -q "written to" $log 2>/dev/null; then echo "have $run"; return; fi
  uv run python scripts/generate_tasks.py $E/$name.yaml --workers 9 ${@:3} > $log 2>&1
  local code=$?
  echo "$(date) exit $code $run"
}
make v4_tier_f 20310121
make v4_club_tests_check 20310104
make v4_tier_f_phase8 20310123
make v4_tier_f_heldout 20310124
make v4_generations 20310125
make v4_cold_start 20310126
make v4_advice_fresh 20310132
make v4_advice_fit 20310133
make v4_tier_f 20310121 --shift adaptation_wide
make v4_club_tests_check 20310104 --shift adaptation_wide
