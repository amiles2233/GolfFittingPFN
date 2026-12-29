#!/bin/zsh
# Tonight's run (2026-12-29): the full Tier F training on the corrected simulator, then everything
# that depends on it, in order. Waits for the hour given (default 22), then logs to runs/logs/.
#   nohup caffeinate -i scripts/v3_tonight.sh 22 > runs/logs/v3_tonight.out 2>&1 &
cd /Users/aaronmiles/Documents/Analyses/GolfFittingPFN
L=runs/logs
E=configs/experiments
while [ "$(date +%Y%m%d%H)" -lt "20261229${1:-22}" ]; do sleep 30; done
step() {
  local name=$1; shift
  echo "$(date) start $name" >> $L/v3_after.log
  "$@" > $L/v3_$name.log 2>&1
  local code=$?
  echo "$(date) exit $code $name" >> $L/v3_after.log
  return $code
}
step tier_f_train uv run python scripts/train_pfn.py $E/v3_tier_f_train.yaml --checkpoint-every 10000 || exit 1
step tier_f_train-nocontext uv run python scripts/train_pfn.py $E/v3_tier_f_train.yaml --no-context --steps 10000
step fit_advice uv run python scripts/fit_advice.py $E/v3_advice.yaml --write
step fit_gaps uv run python scripts/fit_gaps.py $E/v3_carry_gap.yaml --write
step fit_club_tests uv run python scripts/fit_club_tests.py $E/v3_club_tests.yaml --write
step gate uv run python scripts/v2_gate.py --marks $E/v3_marks.yaml
echo "$(date) GATEDONE" >> $L/v3_after.log
# Sessions typed as averages: the spreads first, since the other three read them.
step fit_patterns uv run python scripts/fit_patterns.py $E/v3_patterns.yaml --no-real --write
step fit_advice_averages uv run python scripts/fit_advice.py $E/v3_advice_averages.yaml --write
step fit_gaps_averages uv run python scripts/fit_gaps.py $E/v3_carry_gap_averages.yaml --write
step fit_club_tests_averages uv run python scripts/fit_club_tests.py $E/v3_club_tests_averages.yaml --write
step tier_s_train uv run python scripts/train_pfn.py $E/v3_tier_s_train.yaml
step tier_s_train-nocontext uv run python scripts/train_pfn.py $E/v3_tier_s_train.yaml --no-context --steps 10000
echo "$(date) ALLDONE" >> $L/v3_after.log
