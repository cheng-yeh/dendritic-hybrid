# Code guide

For teammates who want to read, run or extend the code. The results and their interpretation are
in [REPORT.md](REPORT.md).

## How a run flows through the code

```
scripts/run_grid.py            picks (tag, model settings, seed) from a named grid
  └─ dhybrid.train.run         trains one model
       ├─ dhybrid.data.get_data        images in [0, 1], 90/10 train/validation split, optional noise
       ├─ dhybrid.models.build         kind = 'dann' | 'vann' | 'hybrid'
       ├─ the training loop            Adam, lr 0.001, batch 128, cross-entropy, 25 epochs
       └─ dhybrid.train.robustness     noise and shift test of the trained model
  └─ results/<grid>.jsonl      one JSON line per trained model (append-only)

scripts/make_figures.py        Experiments 1-2 and the k-tree  -> results/summary.md, fig1-7
scripts/analyze_hybrid.py      Experiments 3-6                 -> results/summary_hybrid.md / .json
scripts/make_figures_hybrid.py                                 -> fig0, fig8-13
```

## Modules

| File | What is in it |
|---|---|
| `dhybrid/models.py` | `DendriticANN`: Paper B's model, re-implemented to match the authors' code. `VanillaANN`: the fully connected control. `make_act`, `build` |
| `dhybrid/hybrid.py` | `HybridDANN`: the same model with every switch of this project. `DSLayer` (one dendrite-to-soma layer), `SynapseMap` (Paper A's synapse), `nn_init` / `nn_get` (non-negative parameters), `wire` (wiring dispatcher) |
| `dhybrid/masks.py` | Wiring rules. `local_rf` and `random_inputs` reproduce Paper B's sampling bit for bit. `usage_rf`, `variance_rf`, `oriented_rf`, `foveated_rf`, `mixed_rf`, `random_fixed` are new |
| `dhybrid/nacak.py` | The NaCaK equations (`i_na`, `i_ca`, `i_k`, `nacak`) and the `NaCaK` activation module with optional trainable conductances |
| `dhybrid/ktree.py` | Paper A's k-tree neuron without its sparse-matrix dependencies |
| `dhybrid/data.py` | `load_fmnist`, `get_data` |
| `dhybrid/train.py` | `run`, `evaluate`, `robustness`, `append_result`, `load_results`, `load_model` |
| `dhybrid/analysis.py` | `summarize`, `hidden_activity`, `selectivity` (used by Experiments 1 and 2) |

### Two model classes

`DendriticANN` (`kind="dann"`) is the careful port of Paper B that Experiments 1 and 2 use. It has
only two switches, `dend_act` and `cable`. `HybridDANN` (`kind="hybrid"`) is a superset written for
Experiments 3 to 6. With default arguments the two give the same output for the same seed, which
`tests/test_hybrid.py` checks. New work should use `HybridDANN`.

Storage: Paper B keeps a dense 784 x (S·D) weight matrix and multiplies it by a 0/1 mask. Here only
the synapses that exist are parameters (`w_syn`), and `synaptic_matrix()` scatters them into a
dense matrix on every forward pass. The function and the gradients are the same, the optimizer
handles 2% of the memory, and `n_params()` is simply the number of parameters.

## Switch reference

| Argument | Value | Computation | Where |
|---|---|---|---|
| `front` | `raw` | pixels as they are | `HybridDANN.front_end` |
| | `onoff` | `c = 2 (x - blur(x))`; ON = `max(c, 0)`, OFF = `max(-c, 0)`; each synapse reads one of the two | `front_end` |
| | `synmap` | `V = (g_e E_e + g_i E_i + g_0 E_0) / (g_e + g_i + g_0)`, `g_e = exp(a1 x + a2)`, `g_i = exp(b1 x + b2)`, per pixel | `SynapseMap` |
| `synapse` | `linear` | `u_d = sum_j w_j x_j + b` | `DSLayer.forward` |
| | `cond` | `V_d = (E_e G_e + E_i G_i) / (G_e + G_i + g_L)`, `G_e = sum max(w, 0) x`, `G_i = sum max(-w, 0) x` | `DSLayer.forward` |
| `dend_act`, `soma_act` | `lrelu` | LeakyReLU, slope 0.1 | `models.make_act` |
| | `nacak` | `(NaCaK(s u) - NaCaK(0)) / s`, `s = v_scale` mV per unit | `nacak.NaCaK` |
| `cable` | `free` | `u_s = sum_d c_d a_d + b` | `DSLayer.forward` |
| | `nonneg` | the same with `c_d >= 0` | `nn_get` |
| | `cond` | `V_s = sum_d g_d a_d / (sum_d g_d + g_L)` | `DSLayer.forward` |
| `how` | `abs`, `clamp` | project the stored value after each optimizer step | `nn_get` |
| | `softplus`, `exp` | store `theta`, use `softplus(theta)` or `exp(theta)` | `nn_init`, `nn_get` |
| `learn_g` | `True` | per-unit trainable `g_Na`, `g_Ca`, `g_K`, kept non-negative by `abs` | `nacak.NaCaK` |
| `wiring` | `lrf` | Paper B's local receptive fields | `masks.local_rf` |
| | `usage` | synapses only on pixels with training mean >= 0.05; each dendrite takes the 16 used pixels nearest its center | `masks.usage_rf` |
| | others | see the docstrings in `masks.py` | |
| `depth` | `L` | layers above the first read 16 random somata of the layer below | `HybridDANN.__init__` |
| `feedback` | `True` | `gain = 1 + tanh(F softmax(logits) + b)`; second read-out from `soma * gain` | `HybridDANN.forward` |
| `norm` | `div` | `soma / (1 + k mean(soma))`, `k >= 0` trainable | `HybridDANN.forward` |

Voltages in the conductance path are carried in units of 115 mV (`V_REF`), with `E_e = 115` and
`E_i = -5` mV relative to rest. `COND_W0`, `COND_C0` and `V_OUT` in `hybrid.py` set the starting
scale of the conductance models.

## What one result line contains

```
kind, tag, seed, epochs, lr, batch, sigma      what was run (sigma > 0: noise in training and test images)
config                                         every model argument
n_params                                       trainable weights
test_acc, test_loss                            after the last epoch (no early stopping)
best_val_epoch, seconds
history                                        train/val/test loss and accuracy for every epoch
robust                                         test accuracy with noise_0.25, noise_0.5, noise_0.75,
                                               noise_1.0 and shift_1, shift_2 (models trained with sigma = 0)
```

Load them with `dhybrid.train.load_results("results/depth.jsonl")`. Runs of Experiments 1 and 2 were
made before the noise test existed; `scripts/eval_robustness.py` wrote theirs to
`results/robust_*.jsonl`, and `scripts/analyze_hybrid.py` merges the two.

## Every experiment

`python scripts/run_grid.py --list` prints this table from the code. All `hybrid` models have
S = 128 somata and D = 8 dendrites unless a setting says otherwise.

| Exp. | Grid | Tag | Settings that differ from Paper B's model |
|---|---|---|---|
| 1 | `baseline` | `dANN-LRF_D1` | `S=256`, `D=1` |
| 1 | `baseline` | `vANN_D1` | fully connected control, `S=256`, `D=1` |
| 1 | `baseline` | `dANN-LRF_D2` | `S=256`, `D=2` |
| 1 | `baseline` | `vANN_D2` | fully connected control, `S=256`, `D=2` |
| 1 | `baseline` | `dANN-LRF_D4` | `S=256`, `D=4` |
| 1 | `baseline` | `vANN_D4` | fully connected control, `S=256`, `D=4` |
| 1 | `baseline` | `dANN-LRF_D8` | `S=256`, `D=8` |
| 1 | `baseline` | `vANN_D8` | fully connected control, `S=256`, `D=8` |
| 1 | `baseline_extra` | `dANN-LRFdiag_D1` | `S=256`, `D=1`, `sampling=lrf_diag` |
| 1 | `baseline_extra` | `dANN-R_D1` | `S=256`, `D=1`, `sampling=random` |
| 1 | `baseline_extra` | `dANN-LRFdiag_D2` | `S=256`, `D=2`, `sampling=lrf_diag` |
| 1 | `baseline_extra` | `dANN-R_D2` | `S=256`, `D=2`, `sampling=random` |
| 1 | `baseline_extra` | `dANN-LRFdiag_D4` | `S=256`, `D=4`, `sampling=lrf_diag` |
| 1 | `baseline_extra` | `dANN-R_D4` | `S=256`, `D=4`, `sampling=random` |
| 1 | `baseline_extra` | `dANN-LRFdiag_D8` | `S=256`, `D=8`, `sampling=lrf_diag` |
| 1 | `baseline_extra` | `dANN-R_D8` | `S=256`, `D=8`, `sampling=random` |
| 2 | `hybrid` | `lrelu_free` | `S=128`, `D=8`, `dend_act=lrelu`, `cable=free` |
| 2 | `hybrid` | `linear_free` | `S=128`, `D=8`, `dend_act=linear`, `cable=free` |
| 2 | `hybrid` | `nacak10_free` | `S=128`, `D=8`, `dend_act=nacak`, `v_scale=10.0`, `cable=free` |
| 2 | `hybrid` | `lrelu_nonneg` | `S=128`, `D=8`, `dend_act=lrelu`, `cable=nonneg` |
| 2 | `hybrid` | `linear_nonneg` | `S=128`, `D=8`, `dend_act=linear`, `cable=nonneg` |
| 2 | `hybrid` | `nacak10_nonneg` | `S=128`, `D=8`, `dend_act=nacak`, `v_scale=10.0`, `cable=nonneg` |
| 2 | `hybrid` | `relu_free` | `S=128`, `D=8`, `dend_act=relu`, `cable=free` |
| 2 | `hybrid` | `nacak1_free` | `S=128`, `D=8`, `dend_act=nacak`, `v_scale=1.0`, `cable=free` |
| 2 | `hybrid` | `nacak3_free` | `S=128`, `D=8`, `dend_act=nacak`, `v_scale=3.0`, `cable=free` |
| 2 | `hybrid` | `nacak30_free` | `S=128`, `D=8`, `dend_act=nacak`, `v_scale=30.0`, `cable=free` |
| 2 | `hybrid` | `nacak100_free` | `S=128`, `D=8`, `dend_act=nacak`, `v_scale=100.0`, `cable=free` |
| 2 | `hybrid` | `nacak10-learng_free` | `S=128`, `D=8`, `dend_act=nacak`, `v_scale=10.0`, `cable=free`, `learn_g=True` |
| 3 | `conductance` | `nacak-all_free` | `dend_act=nacak`, `soma_act=nacak`, `v_scale=10.0` |
| 3 | `conductance` | `nacak-all_nonneg` | `dend_act=nacak`, `soma_act=nacak`, `v_scale=10.0`, `cable=nonneg` |
| 3 | `conductance` | `nacak-all-learng_free` | `dend_act=nacak`, `soma_act=nacak`, `v_scale=10.0`, `learn_g=True` |
| 3 | `conductance` | `synmap_lrelu_free` | `front=synmap` |
| 3 | `conductance` | `synmap_nacak-all_nonneg` | `dend_act=nacak`, `soma_act=nacak`, `v_scale=10.0`, `front=synmap`, `cable=nonneg` |
| 3 | `conductance` | `cond-dend_lrelu_free` | `synapse=cond`, `dend_act=linear` |
| 3 | `conductance` | `all-conductance` | `synapse=cond`, `cable=cond`, `dend_act=nacak`, `soma_act=nacak` |
| 3 | `nonneg` | `lrelu_nonneg-clamp` | `cable=nonneg`, `how=clamp` |
| 3 | `nonneg` | `lrelu_nonneg-softplus` | `cable=nonneg`, `how=softplus` |
| 3 | `nonneg` | `lrelu_nonneg-exp` | `cable=nonneg`, `how=exp` |
| 4 | `depth` | `lrelu_L2` | `depth=2` |
| 4 | `depth` | `nacak-all_L2` | `dend_act=nacak`, `soma_act=nacak`, `v_scale=10.0`, `depth=2` |
| 4 | `depth` | `lrelu_L3` | `depth=3` |
| 4 | `depth` | `nacak-all_L3` | `dend_act=nacak`, `soma_act=nacak`, `v_scale=10.0`, `depth=3` |
| 5 | `wiring` | `wire-variance` | `wiring=variance` |
| 5 | `wiring` | `wire-oriented` | `wiring=oriented` |
| 5 | `wiring` | `wire-mixed` | `wiring=mixed` |
| 5 | `wiring` | `wire-foveated` | `wiring=foveated` |
| 5 | `wiring` | `front-onoff` | `front=onoff` |
| 5 | `dale` | `dale-raw` | `syn_sign=nonneg`, `cable=nonneg` |
| 5 | `dale` | `dale-onoff` | `syn_sign=nonneg`, `cable=nonneg`, `front=onoff` |
| 5 | `dale` | `dale-onoff-inh` | `syn_sign=nonneg`, `cable=nonneg`, `front=onoff`, `norm=div` |
| 5 | `feedback` | `feedback` | `feedback=True` |
| 3 | `extra` | `linear-all` | `dend_act=linear`, `soma_act=linear` |
| 3 | `extra` | `lrelu_small-init` | `syn_init=0.1` |
| 6 | `noisytrain` | `noisy0.5_lrelu_free` | `sigma=0.5` |
| 6 | `noisytrain` | `noisy0.5_vANN` | fully connected control, `S=128`, `D=8`, `sigma=0.5` |
| 6 | `noisytrain` | `noisy0.5_synmap_lrelu_free` | `front=synmap`, `sigma=0.5` |
| 6 | `noisytrain` | `noisy0.5_wire-usage` | `wiring=usage`, `sigma=0.5` |
| 5 | `combo` | `wire-usage` | `wiring=usage` |
| 5 | `combo` | `wire-usage+synmap` | `wiring=usage`, `front=synmap` |
| 5 | `combo` | `wire-usage+nacak-all_nonneg` | `dend_act=nacak`, `soma_act=nacak`, `v_scale=10.0`, `wiring=usage`, `cable=nonneg` |
| 5 | `dsweep` | `wire-usage_S256_D1` | `S=256`, `D=1`, `wiring=usage` |
| 5 | `dsweep` | `wire-usage_S256_D2` | `S=256`, `D=2`, `wiring=usage` |
| 5 | `dsweep` | `wire-usage_S256_D4` | `S=256`, `D=4`, `wiring=usage` |
| 5 | `dsweep` | `wire-usage_S256_D8` | `S=256`, `D=8`, `wiring=usage` |

## Analysis scripts

| Script | Reads | Writes |
|---|---|---|
| `make_figures.py` | `baseline*.jsonl`, `hybrid.jsonl`, `ktree_*.jsonl`, seed-1 models | `results/summary.md`, `figures/fig1` to `fig7` |
| `eval_robustness.py <grids>` | saved models of older grids | `results/robust_<grid>.jsonl` |
| `analyze_hybrid.py` | every `results/*.jsonl` | `results/summary_hybrid.md`, `summary_hybrid.json` |
| `noise_sources.py <grid_tag>` | saved models, e.g. `hybrid_lrelu_free` | `results/noise_sources.json`: accuracy with noise on part of the pixels |
| `rare_synapses.py` | the three `hybrid_lrelu_free` models | `results/rare_synapses.json`: weight size by pixel use, pruning test |
| `learned_params.py` | saved models with trainable conductances, the synaptic mapping and the four non-negativity methods | `results/learned_params.json` |
| `unit_linearity.py` | the unit equations only | `results/unit_linearity.json`: how close to a straight line each unit is |
| `make_figures_hybrid.py` | the outputs above | `figures/fig0`, `fig8` to `fig13` |

Only the saved models these scripts read are kept in the repository (see `.gitignore`).
`run_grid.py --save-models` writes the others to `results/models/`.

## How to extend

**A new activation.** Add a branch to `make_act` in `dhybrid/models.py`. It is then available as
`dend_act` and `soma_act` in both model classes.

**A new wiring rule.** Write a function in `dhybrid/masks.py` that returns an integer array of shape
`(S*D, n_syn)` holding the pixel indices of every dendrite, add a branch to `wire` in
`dhybrid/hybrid.py`, and add the rule to `test_new_wiring_rules_give_16_distinct_pixels`.

**A new experiment.** Add an entry to `NEW_GRIDS` in `scripts/run_grid.py`: a grid name and a list
of `(tag, settings)`. Run it, then add each tag to `LABELS` in `scripts/analyze_hybrid.py` so the
tables name it.

**More seeds.** `python scripts/run_grid.py <grid> --seeds 4 5`. The analysis picks them up.

**A second dataset.** Three places assume Fashion-MNIST: `data.load_fmnist` and `data.get_data`
(loading), `hybrid.pixel_stats` (pixel statistics for the `usage` and `variance` wiring), and the
default image size `(28, 28)` in `HybridDANN` and `train.robustness`. For a grey-scale dataset of
another size, add a loader and pass `n_in` and `img_hw`. For color images the wiring functions in
`masks.py` also need to place synapses across channels, which they do not do yet.

## Conventions

- **Seeds.** The seed sets the wiring, the initial weights and the data order, so two models with
  the same seed differ only in the setting under test. Compare per seed.
- **Tags.** A tag names one configuration and is the key of every table. Do not reuse a tag for a
  different configuration.
- **Results are append-only.** Never edit a `.jsonl` by hand. To redo a model, delete its line.
- **Tests.** `python -m pytest tests -q`. Set `DANN_ORIG=<path to dendritic_anns/codes_>` to also
  compare the wiring with the authors' code.
- **Threads.** `run_grid.py` uses one CPU thread per process by default (`--threads`), so run as
  many shards as you have cores.
