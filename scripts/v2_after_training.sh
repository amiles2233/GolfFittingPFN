#!/bin/zsh
# What follows the full Tier F training, in order. Each step logs to runs/logs/. Written 2026-12-28 23:40.
cd /Users/aaronmiles/Documents/Analyses/GolfFittingPFN
L=runs/logs
until [ -f runs/v2_tier_f_train/last.pt ]; do sleep 60; done
echo "$(date) training done" >> $L/v2_after.log
step() { echo "$(date) start $1" >> $L/v2_after.log; shift; "$@"; echo "$(date) exit $? " >> $L/v2_after.log; }
step baseline uv run python scripts/train_pfn.py configs/experiments/v2_tier_f_train.yaml --no-context --steps 10000 > $L/v2_tier_f_train-nocontext.log 2>&1
step advice uv run python scripts/fit_advice.py configs/experiments/v2_advice.yaml --write > $L/v2_fit_advice.log 2>&1
step gaps uv run python scripts/fit_gaps.py configs/experiments/v2_carry_gap.yaml --write > $L/v2_fit_gaps.log 2>&1
step club_tests uv run python scripts/fit_club_tests.py configs/experiments/v2_club_tests.yaml --write > $L/v2_fit_club_tests.log 2>&1
step gate uv run python scripts/v2_gate.py > $L/v2_gate.log 2>&1
echo "$(date) GATEDONE" >> $L/v2_after.log
step tier_s uv run python scripts/train_pfn.py configs/experiments/v2_tier_s_train.yaml > $L/v2_tier_s_train.log 2>&1
step tier_s_baseline uv run python scripts/train_pfn.py configs/experiments/v2_tier_s_train.yaml --no-context --steps 10000 > $L/v2_tier_s_train-nocontext.log 2>&1
echo "$(date) ALLDONE" >> $L/v2_after.log
