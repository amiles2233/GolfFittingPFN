#!/bin/zsh
# The simulated golfers that judge and calibrate the v5 network (configs/experiments/v5_marks.yaml). About 20 min; none of it
# depends on the network, so it can run before the training. Finished sets are kept.
#   caffeinate -i zsh scripts/v5_sets.sh
cd /Users/aaronmiles/Documents/Analyses/GolfFittingPFN
E=configs/experiments
L=runs/logs
make() {  # config, seed, extra arguments; a set is finished when its log says where it was written
  local name=$1 log=$L/v5_set_$1${3:+-$4}.log
  local run=runs/$name-seed$2${3:+-$4}
  if [[ -d $run ]] && grep -q "written to" $log 2>/dev/null; then echo "have $run"; return; fi
  uv run python scripts/generate_tasks.py $E/$name.yaml --workers 9 ${@:3} > $log 2>&1
  local code=$?
  echo "$(date) exit $code $run"
}
make v5_tier_f 20320121
make v5_mix 20320122
make v5_dropped_not 20320127
make v5_dropped_told 20320127
make v5_dropped_unsaid 20320127
make v5_dropped_counted 20320127
make v5_uneven_counted 20320127
make v5_uneven_unsaid 20320127
make v5_several_clubs 20320106
make v5_club_tests_check 20320104
make v5_tier_f_phase8 20320123
make v5_tier_f_heldout 20320124
make v5_generations 20320125
make v5_cold_start 20320126
make v5_advice_fresh 20320132
make v5_advice_fit 20320133
make v5_mix 20320122 --shift adaptation_wide
make v5_club_tests_check 20320104 --shift adaptation_wide
