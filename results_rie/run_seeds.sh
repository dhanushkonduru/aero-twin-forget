#!/bin/bash
# Multi-seed run with attack-budget and attacker-sample sensitivity.
cd "$(dirname "$0")/.."
for s in 42 43 44 45 46; do
  mkdir -p results_rie/seed_$s
  python -m experiments.run_all --seed $s --out results_rie/seed_$s \
      --budgets 20,40,60,100 --samples 4,8,16 > results_rie/seed_$s/log.txt 2>&1
  echo "seed $s exit $?"
done
