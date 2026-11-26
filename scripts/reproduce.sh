#!/usr/bin/env bash
# Rebuild every table and figure of the project.
#
#   bash scripts/reproduce.sh            analysis only: uses the stored results (about a minute)
#   bash scripts/reproduce.sh --train    train first (about 5 CPU-hours for all 192 models)
#
# Training skips every (model, seed) that already has a line in results/<grid>.jsonl. To retrain
# from scratch, delete results/*.jsonl first.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${1:-}" == "--train" ]]; then
    for grid in baseline baseline_extra hybrid conductance nonneg depth wiring dale feedback extra combo dsweep noisytrain; do
        python scripts/run_grid.py "$grid" --save-models
    done
    python scripts/run_ktree.py --protocol original --ks 1          # Paper A check (slow: up to 2,000 epochs per tree)
    python scripts/eval_robustness.py hybrid baseline baseline_extra  # noise test for the Experiment 1-2 models
fi

python scripts/make_figures.py                      # Experiments 1-2, k-tree: figures/fig1-7, results/summary.md
python scripts/analyze_hybrid.py > /dev/null        # Experiments 3-6: results/summary_hybrid.md and .json
python scripts/noise_sources.py hybrid_lrelu_free   # which pixels let the noise in
python scripts/rare_synapses.py                     # weights by pixel use, pruning test
python scripts/learned_params.py                    # trained channel conductances, synaptic gains, cable conductances
python scripts/unit_linearity.py > /dev/null        # how close to a straight line each unit is
python scripts/make_figures_hybrid.py               # figures/fig0, fig8-13
echo "done: see results/summary.md, results/summary_hybrid.md and figures/"
