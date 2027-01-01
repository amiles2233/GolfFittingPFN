#!/bin/zsh
# The v4 network from start to finish: simulated golfers (kept if made already), training, calibrations, its gate, then the
# simulated checks. Nothing real: the owner's sessions, CaddieSet and the videos are scored by hand, once, afterward.
# About 9 h. Nothing here installs the network. Each step logs to runs/logs/v4_<step>.log, progress to v4_run.log.
#   nohup caffeinate -i zsh scripts/v4_tonight.sh > runs/logs/v4_tonight.out 2>&1 &
cd /Users/aaronmiles/Documents/Analyses/GolfFittingPFN
L=runs/logs
E=configs/experiments
V4=v4_tier_f_train/best.pt
step() {
  local name=$1; shift
  echo "$(date) start $name" >> $L/v4_run.log
  "$@" > $L/v4_$name.log 2>&1
  local code=$?
  echo "$(date) exit $code $name" >> $L/v4_run.log
  return $code
}
step sets zsh scripts/v4_sets.sh
step tier_f_train uv run python scripts/train_pfn.py $E/v4_tier_f_train.yaml --checkpoint-every 20000 || exit 1
step tier_f_train-nocontext uv run python scripts/train_pfn.py $E/v4_tier_f_train.yaml --no-context --steps 10000
step fit_coverage uv run python scripts/fit_coverage.py $E/v4_tier_f_train.yaml --write
step fit_advice uv run python scripts/fit_advice.py $E/v4_advice.yaml --write
step fit_gaps uv run python scripts/fit_gaps.py $E/v4_carry_gap.yaml --write
step fit_club_tests uv run python scripts/fit_club_tests.py $E/v4_club_tests.yaml --write
step gate uv run python scripts/v2_gate.py --marks $E/v4_marks.yaml
echo "$(date) GATEDONE" >> $L/v4_run.log
# Sessions typed as averages: the spreads first, since the other three read them.
step fit_patterns uv run python scripts/fit_patterns.py $E/v4_patterns.yaml --no-real --write
step fit_advice_averages uv run python scripts/fit_advice.py $E/v4_advice_averages.yaml --write
step fit_gaps_averages uv run python scripts/fit_gaps.py $E/v4_carry_gap_averages.yaml --write
step fit_club_tests_averages uv run python scripts/fit_club_tests.py $E/v4_club_tests_averages.yaml --write
step best_club uv run python scripts/check_best_club.py $E/v4_club_tests.yaml
step best_club_averages uv run python scripts/check_best_club.py $E/v4_club_tests_averages.yaml
echo "$(date) ALLDONE" >> $L/v4_run.log
