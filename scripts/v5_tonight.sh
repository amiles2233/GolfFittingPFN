#!/bin/zsh
# The v5 network from start to finish: simulated golfers (kept if made already), training, calibrations, its gate, then the
# simulated checks. Nothing real: the owner's sessions, CaddieSet and the videos are scored by hand, once, afterward.
# About 11 h. Nothing here installs the network. Each step logs to runs/logs/v5_<step>.log, progress to v5_run.log.
#   nohup caffeinate -i zsh scripts/v5_tonight.sh > runs/logs/v5_tonight.out 2>&1 &
cd /Users/aaronmiles/Documents/Analyses/GolfFittingPFN
L=runs/logs
E=configs/experiments
V5=v5_tier_f_train/best.pt
# How it will be compared with the network in use is settled before training (v5_marks.yaml, last entry).
if grep -q "^head_to_head_settled: null" $E/v5_marks.yaml; then
  echo "the owner has not approved the bar for v5: nothing started"
  exit 1
fi
step() {
  local name=$1; shift
  echo "$(date) start $name" >> $L/v5_run.log
  "$@" > $L/v5_$name.log 2>&1
  local code=$?
  echo "$(date) exit $code $name" >> $L/v5_run.log
  return $code
}
step sets zsh scripts/v5_sets.sh
step tier_f_train uv run python scripts/train_pfn.py $E/v5_tier_f_train.yaml --checkpoint-every 20000 || exit 1
step tier_f_train-nocontext uv run python scripts/train_pfn.py $E/v5_tier_f_train.yaml --no-context --steps 10000
step fit_coverage uv run python scripts/fit_coverage.py $E/v5_tier_f_train.yaml --write
step fit_advice uv run python scripts/fit_advice.py $E/v5_advice.yaml --write
step fit_gaps uv run python scripts/fit_gaps.py $E/v5_carry_gap.yaml --write
step fit_carry uv run python scripts/fit_carry.py $E/v5_carry_gap.yaml --write
step fit_club_tests uv run python scripts/fit_club_tests.py $E/v5_club_tests.yaml --write
step gate uv run python scripts/v2_gate.py --marks $E/v5_marks.yaml
echo "$(date) GATEDONE" >> $L/v5_run.log
# Sessions typed as averages: the spreads first, since the other three read them.
step fit_patterns uv run python scripts/fit_patterns.py $E/v5_patterns.yaml --no-real --write
step fit_advice_averages uv run python scripts/fit_advice.py $E/v5_advice_averages.yaml --write
step fit_gaps_averages uv run python scripts/fit_gaps.py $E/v5_carry_gap_averages.yaml --write
step fit_carry_averages uv run python scripts/fit_carry.py $E/v5_carry_gap_averages.yaml --write
step fit_club_tests_averages uv run python scripts/fit_club_tests.py $E/v5_club_tests_averages.yaml --write
step best_club uv run python scripts/check_best_club.py $E/v5_club_tests.yaml
step best_club_averages uv run python scripts/check_best_club.py $E/v5_club_tests_averages.yaml
# Against the network in use. Without the real shots, scored by hand afterward, it gives no verdict.
step h2h_sets zsh scripts/h2h_v5_sets.sh
step head_to_head uv run python scripts/head_to_head.py v5_tier_f_train --rule $E/h2h_v5.yaml
echo "$(date) ALLDONE" >> $L/v5_run.log
