# Results summary

Fashion-MNIST, 25 epochs, Adam (lr 1e-3), batch 128, mean ± s.d. over seeds (n in last column).
Test metrics are taken after the last epoch, as in the original code (no early stopping).

## Experiment 1: reproduction (S = 256)

| model | D | parameters | test accuracy (%) | test loss | n |
|---|---|---|---|---|---|
| dANN-LRF | 1 | 7,434 | 87.79 ± 0.15 | 0.346 ± 0.003 | 3 |
| dANN-LRF | 2 | 12,042 | 88.50 ± 0.04 | 0.322 ± 0.003 | 3 |
| dANN-LRF | 4 | 21,258 | 89.25 ± 0.15 | 0.300 ± 0.003 | 3 |
| dANN-LRF | 8 | 39,690 | 89.99 ± 0.19 | 0.283 ± 0.007 | 3 |
| dANN-LRFdiag | 1 | 7,434 | 82.38 ± 0.48 | 0.486 ± 0.014 | 3 |
| dANN-LRFdiag | 2 | 12,042 | 83.85 ± 0.09 | 0.450 ± 0.002 | 3 |
| dANN-LRFdiag | 4 | 21,258 | 84.27 ± 0.31 | 0.433 ± 0.006 | 3 |
| dANN-LRFdiag | 8 | 39,690 | 84.89 ± 0.39 | 0.415 ± 0.008 | 3 |
| dANN-R | 1 | 7,434 | 87.65 ± 0.03 | 0.347 ± 0.005 | 3 |
| dANN-R | 2 | 12,042 | 88.33 ± 0.09 | 0.326 ± 0.001 | 3 |
| dANN-R | 4 | 21,258 | 88.82 ± 0.11 | 0.311 ± 0.003 | 3 |
| dANN-R | 8 | 39,690 | 89.30 ± 0.27 | 0.298 ± 0.001 | 3 |
| vANN | 1 | 269,322 | 89.13 ± 0.91 | 0.367 ± 0.028 | 3 |
| vANN | 2 | 535,818 | 89.31 ± 0.24 | 0.384 ± 0.026 | 3 |
| vANN | 4 | 1,068,810 | 89.55 ± 0.40 | 0.374 ± 0.028 | 3 |
| vANN | 8 | 2,134,794 | 89.40 ± 0.56 | 0.376 ± 0.006 | 3 |

* vANN_D8: mean validation loss is lowest at epoch 9 (0.326) and ends at 0.410; mean training loss ends at 0.141.
* dANN-LRF_D8: mean validation loss is lowest at epoch 25 (0.298) and ends at 0.298; mean training loss ends at 0.231.

## Experiment 2: biological constraints in the dANN-LRF (S = 128, D = 8)

| dendritic nonlinearity | cable weights | parameters | test accuracy (%) | test loss | n |
|---|---|---|---|---|---|
| linear | free | 19,850 | 88.46 ± 0.26 | 0.322 ± 0.005 | 3 |
| linear | nonneg | 19,850 | 88.42 ± 0.23 | 0.324 ± 0.001 | 3 |
| nacak10 | free | 19,850 | 88.08 ± 0.33 | 0.333 ± 0.004 | 3 |
| nacak10 | nonneg | 19,850 | 88.09 ± 0.04 | 0.333 ± 0.004 | 3 |
| lrelu | free | 19,850 | 89.15 ± 0.19 | 0.302 ± 0.007 | 3 |
| lrelu | nonneg | 19,850 | 88.77 ± 0.21 | 0.319 ± 0.005 | 3 |
| relu | free | 19,850 | 89.41 ± 0.37 | 0.298 ± 0.005 | 3 |
| nacak1 | free | 19,850 | 88.11 ± 0.14 | 0.333 ± 0.003 | 3 |
| nacak3 | free | 19,850 | 88.05 ± 0.18 | 0.333 ± 0.003 | 3 |
| nacak30 | free | 19,850 | 88.31 ± 0.11 | 0.328 ± 0.005 | 3 |
| nacak100 | free | 19,850 | 88.18 ± 0.17 | 0.329 ± 0.004 | 3 |
| nacak10-learng | free | 22,922 | 88.27 ± 0.20 | 0.330 ± 0.005 | 3 |

NaCaK slope range over -100..120 mV: 0.359 to 0.805.

## Selectivity (S = 256, D = 8, seed 1; units active for no class excluded)

A unit 'responds' to a class if it is active (> 0) on more than 40% of that class's test images.

| model | layer | respond to >= 5 classes | respond to <= 2 classes | respond to all 10 | respond to exactly 1 |
|---|---|---|---|---|---|
| dANN-LRF | dend | 81% | 9% | 50% | 4% |
| vANN | dend | 13% | 66% | 2% | 43% |
| dANN-LRF | soma | 88% | 0% | 29% | 0% |
| vANN | soma | 10% | 55% | 0% | 26% |

## Diagnostics of the Experiment 2 models (seed 1)

* `lrelu_free`: 53% of trained cable weights are negative.
* `lrelu_nonneg`: 0% of trained cable weights are negative.
* `nacak1_free`: 98% of dendritic voltages lie between -4 and 4 mV; 100% lie inside [-70, 50] mV.
* `nacak10_free`: 98% of dendritic voltages lie between -46 and 36 mV; 100% lie inside [-70, 50] mV.
* `nacak30_free`: 98% of dendritic voltages lie between -121 and 109 mV; 90% lie inside [-70, 50] mV.
* `nacak100_free`: 98% of dendritic voltages lie between -393 and 355 mV; 68% lie inside [-70, 50] mV.
* `nacak10-learng_free`: mean learned conductances g_Na = 1.31, g_Ca = 0.69, g_K = 0.60 (all start at 1).

## Paper A check: k-tree on Fashion-MNIST class 0 vs 6 (1,000 training images per trial)

| protocol | nonlinearity | k | test accuracy (%) | trials | trials below 55% |
|---|---|---|---|---|---|
| original | lrelu | 1 | 79.92 ± 1.45 | 3 | 0 |
| original | nacak | 1 | 82.25 ± 1.21 | 3 | 0 |
| short | lrelu | 1 | 76.89 ± 3.34 | 5 | 0 |
| short | nacak | 1 | 62.13 ± 13.60 | 5 | 2 |
| short | lrelu | 4 | 81.57 ± 1.29 | 3 | 0 |
