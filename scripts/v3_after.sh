#!/bin/zsh
# After scripts/v3_tonight.sh has finished: simulated checks only, nothing real (the videos and the
# owner's sessions are scored by hand, once). Waits for its ALLDONE; each step logs to runs/logs/.
#   nohup caffeinate -i scripts/v3_after.sh > /dev/null 2>&1 &
cd /Users/aaronmiles/Documents/Analyses/GolfFittingPFN
L=runs/logs
E=configs/experiments
until grep -q -E "ALLDONE|exit [1-9][0-9]* tier_f_train$" $L/v3_after.log 2>/dev/null; do sleep 60; done
grep -q ALLDONE $L/v3_after.log || exit 1
step() {
  local name=$1; shift
  echo "$(date) start $name" >> $L/v3_extra.log
  "$@" > $L/v3_$name.log 2>&1
  local code=$?
  echo "$(date) exit $code $name" >> $L/v3_extra.log
}
V3=v3_tier_f_train/best.pt
# Where each of three clubs stands, on simulated walk-ins.
step best_club uv run python scripts/check_best_club.py $E/v3_club_tests.yaml
step best_club_averages uv run python scripts/check_best_club.py $E/v3_club_tests_averages.yaml
# By kind of comparison: at home, and on the sessions of v2's simulator.
step breakdown uv run python scripts/v2_breakdown.py --marks $E/v3_marks.yaml --out v3_breakdown
step breakdown_v2_world uv run python scripts/v2_breakdown.py --model $V3 --out v3_breakdown_v2_world
step gate_v2_world uv run python scripts/v2_gate.py --model $V3
# The network against the exact posterior on Tier S (about an hour of sampling).
step reference uv run python scripts/fit_reference.py $E/v3_reference.yaml --workers 3
step tier_s_gate uv run python scripts/phase5_gate.py --prefix v3 --tiers s --pfn "v3_tier_{tier}_train" --baseline "v3_tier_{tier}_train-nocontext" --reference runs/v3_reference-seed20300127 --reference-tasks runs/v3_reference-seed20300127 --out v3_tier_s_gate
echo "$(date) EXTRADONE" >> $L/v3_extra.log
