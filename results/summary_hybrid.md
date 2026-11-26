# Experiments 3 to 6: summary

Fashion-MNIST, 25 epochs. Accuracy: mean ± s.d. over seeds. 'vs baseline': mean ± s.d. of the per-seed difference to `lrelu_free`. Noise and shift columns: test accuracy (%) of the clean-trained model on perturbed test images.


## At a glance: every S = 128, D = 8 model

'Change' is the mean per-seed difference to `lrelu_free` in points.

| Group | Model | tag | Weights | Clean (%) | Change | Noise 0.25 (%) | Noise 0.5 (%) | Shift 2 px (%) |
|---|---|---|---|---|---|---|---|---|
| Units | Paper B baseline: LeakyReLU, free cable | `lrelu_free` | 19,850 | 89.15 ± 0.19 | reference | 60.6 | 28.5 | 64.0 |
|  | ReLU dendrites | `relu_free` | 19,850 | 89.41 ± 0.37 | +0.26 | 56.3 | 25.1 | 66.2 |
|  | Conductance dendrite | `cond-dend_lrelu_free` | 19,850 | 88.77 ± 0.15 | -0.38 | 34.6 | 17.2 | 64.0 |
|  | Linear dendrites (control) | `linear_free` | 19,850 | 88.46 ± 0.26 | -0.69 | 57.4 | 28.2 | 59.7 |
|  | NaCaK dendrites | `nacak10_free` | 19,850 | 88.08 ± 0.33 | -1.07 | 62.6 | 30.3 | 60.0 |
|  | All-conductance: conductance dendrite, NaCaK, conductance cable | `all-conductance` | 19,850 | 87.28 ± 0.16 | -1.87 | 32.8 | 18.7 | 65.4 |
|  | Synaptic voltage mapping + LeakyReLU | `synmap_lrelu_free` | 23,770 | 87.05 ± 0.17 | -2.10 | 69.7 | 44.9 | 65.8 |
|  | NaCaK + non-negative cable (the brief's hybrid) | `nacak-all_nonneg` | 19,850 | 86.67 ± 0.15 | -2.48 | 67.6 | 34.1 | 59.5 |
|  | NaCaK with trainable channel conductances | `nacak-all-learng_free` | 23,306 | 86.67 ± 0.17 | -2.48 | 69.3 | 35.2 | 58.9 |
|  | NaCaK dendrites and somata | `nacak-all_free` | 19,850 | 86.47 ± 0.14 | -2.68 | 69.7 | 35.3 | 59.1 |
|  | Paper A's full neuron: mapping + NaCaK + non-negative cable | `synmap_nacak-all_nonneg` | 23,770 | 86.05 ± 0.11 | -3.10 | 70.7 | 45.5 | 64.8 |
|  | Linear everywhere (control) | `linear-all` | 19,850 | 85.93 ± 0.10 | -3.22 | 60.6 | 30.4 | 55.7 |
| Non-negative cable | Non-negative cable, |w| after each step (Paper A) | `lrelu_nonneg` | 19,850 | 88.77 ± 0.21 | -0.38 | 61.5 | 27.0 | 63.7 |
|  | Non-negative cable, clip at 0 | `lrelu_nonneg-clamp` | 19,850 | 88.73 ± 0.25 | -0.42 | 61.8 | 27.4 | 63.5 |
|  | Non-negative cable, softplus | `lrelu_nonneg-softplus` | 19,850 | 87.62 ± 0.08 | -1.53 | 68.4 | 34.6 | 64.3 |
|  | Non-negative cable, exponential | `lrelu_nonneg-exp` | 19,850 | 87.71 ± 0.08 | -1.44 | 67.8 | 34.4 | 64.4 |
| Depth | LeakyReLU, 2 layers | `lrelu_L2` | 38,410 | 89.45 ± 0.08 | +0.30 | 58.7 | 29.4 | 64.6 |
|  | LeakyReLU, 3 layers | `lrelu_L3` | 56,970 | 89.17 ± 0.35 | +0.02 | 53.0 | 23.5 | 65.1 |
|  | NaCaK, 2 layers | `nacak-all_L2` | 38,410 | 87.12 ± 0.33 | -2.03 | 68.9 | 32.2 | 60.1 |
|  | NaCaK, 3 layers | `nacak-all_L3` | 56,970 | 86.98 ± 0.18 | -2.17 | 65.0 | 32.1 | 60.7 |
| Wiring and other designs | Use-dependent wiring (no synapses on rarely lit pixels) | `wire-usage` | 19,850 | 89.10 ± 0.14 | -0.05 | 71.2 | 44.7 | 68.2 |
|  | Receptive fields placed by pixel variance | `wire-variance` | 19,850 | 89.01 ± 0.11 | -0.14 | 67.9 | 37.5 | 66.7 |
|  | Oriented (strip) receptive fields | `wire-oriented` | 19,850 | 89.05 ± 0.13 | -0.10 | 63.7 | 30.5 | 63.7 |
|  | Foveated map | `wire-foveated` | 19,850 | 89.10 ± 0.06 | -0.05 | 61.8 | 29.9 | 65.0 |
|  | Half local, half wide dendrites | `wire-mixed` | 19,850 | 89.14 ± 0.12 | -0.01 | 57.8 | 28.0 | 62.4 |
|  | Two-zone units with feedback | `feedback` | 21,258 | 89.25 ± 0.14 | +0.10 | 54.0 | 26.0 | 64.3 |
|  | ON and OFF channels in front | `front-onoff` | 19,850 | 88.94 ± 0.17 | -0.21 | 29.5 | 15.5 | 60.5 |
| Sign constraints | All weights non-negative, ON and OFF input | `dale-onoff` | 19,850 | 87.17 ± 0.01 | -1.98 | 29.8 | 14.9 | 56.1 |
|  | ... plus one divisive inhibitory unit | `dale-onoff-inh` | 19,851 | 87.23 ± 0.07 | -1.92 | 29.6 | 14.7 | 56.1 |
|  | All weights non-negative, raw pixels | `dale-raw` | 19,850 | 85.94 ± 0.21 | -3.21 | 58.9 | 28.6 | 59.2 |
| Combinations and controls | Use-dependent wiring + synaptic mapping | `wire-usage+synmap` | 23,770 | 87.20 ± 0.13 | -1.95 | 70.6 | 46.7 | 65.6 |
|  | Use-dependent wiring + the brief's hybrid | `wire-usage+nacak-all_nonneg` | 19,850 | 86.47 ± 0.12 | -2.68 | 74.7 | 49.5 | 64.1 |
|  | Paper B model, initial synaptic weights 10x smaller (control) | `lrelu_small-init` | 19,850 | 89.10 ± 0.24 | -0.05 | 61.2 | 28.4 | 63.9 |


## Experiment 3: activation functions and conductance units (S = 128, D = 8)

| Variant | tag | n | Weights | Test acc. (%) | vs baseline | Test loss | σ=0.25 | σ=0.5 | σ=0.75 | σ=1.0 | shift 1px | shift 2px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paper B baseline: LeakyReLU, free cable | `lrelu_free` | 3 | 19,850 | 89.15 ± 0.19 |  | 0.302 | 60.6 | 28.5 | 17.0 | 13.4 | 82.4 | 64.0 |
| ReLU dendrites | `relu_free` | 3 | 19,850 | 89.41 ± 0.37 | +0.26 ± 0.19 | 0.298 | 56.3 | 25.1 | 15.2 | 12.2 | 83.2 | 66.2 |
| Linear dendrites (control) | `linear_free` | 3 | 19,850 | 88.46 ± 0.26 | -0.69 ± 0.19 | 0.322 | 57.4 | 28.2 | 17.8 | 14.0 | 80.3 | 59.7 |
| Linear everywhere (control) | `linear-all` | 3 | 19,850 | 85.93 ± 0.10 | -3.22 ± 0.24 | 0.417 | 60.6 | 30.4 | 18.7 | 14.1 | 76.4 | 55.7 |
| NaCaK dendrites | `nacak10_free` | 3 | 19,850 | 88.08 ± 0.33 | -1.07 ± 0.21 | 0.333 | 62.6 | 30.3 | 18.2 | 14.0 | 79.9 | 60.0 |
| NaCaK dendrites and somata | `nacak-all_free` | 3 | 19,850 | 86.47 ± 0.14 | -2.68 ± 0.28 | 0.392 | 69.7 | 35.3 | 20.8 | 14.7 | 78.2 | 59.1 |
| NaCaK + non-negative cable (the brief's hybrid) | `nacak-all_nonneg` | 3 | 19,850 | 86.67 ± 0.15 | -2.48 ± 0.05 | 0.388 | 67.6 | 34.1 | 19.9 | 14.0 | 78.5 | 59.5 |
| NaCaK with trainable channel conductances | `nacak-all-learng_free` | 3 | 23,306 | 86.67 ± 0.17 | -2.48 ± 0.27 | 0.387 | 69.3 | 35.2 | 20.6 | 14.7 | 78.4 | 58.9 |
| Synaptic voltage mapping + LeakyReLU | `synmap_lrelu_free` | 3 | 23,770 | 87.05 ± 0.17 | -2.10 ± 0.24 | 0.366 | 69.7 | 44.9 | 30.2 | 22.9 | 80.3 | 65.8 |
| Paper A's full neuron: mapping + NaCaK + non-negative cable | `synmap_nacak-all_nonneg` | 3 | 23,770 | 86.05 ± 0.11 | -3.10 ± 0.08 | 0.398 | 70.7 | 45.5 | 31.4 | 23.3 | 79.2 | 64.8 |
| Conductance dendrite | `cond-dend_lrelu_free` | 3 | 19,850 | 88.77 ± 0.15 | -0.38 ± 0.32 | 0.313 | 34.6 | 17.2 | 12.9 | 11.3 | 81.1 | 64.0 |
| All-conductance: conductance dendrite, NaCaK, conductance cable | `all-conductance` | 3 | 19,850 | 87.28 ± 0.16 | -1.87 ± 0.24 | 0.359 | 32.8 | 18.7 | 14.1 | 12.3 | 79.9 | 65.4 |


## Experiment 3b: four ways of keeping a conductance non-negative (cable weights)

| Variant | tag | n | Weights | Test acc. (%) | vs baseline | Test loss | σ=0.25 | σ=0.5 | σ=0.75 | σ=1.0 | shift 1px | shift 2px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paper B baseline: LeakyReLU, free cable | `lrelu_free` | 3 | 19,850 | 89.15 ± 0.19 |  | 0.302 | 60.6 | 28.5 | 17.0 | 13.4 | 82.4 | 64.0 |
| Non-negative cable, |w| after each step (Paper A) | `lrelu_nonneg` | 3 | 19,850 | 88.77 ± 0.21 | -0.38 ± 0.15 | 0.319 | 61.5 | 27.0 | 15.2 | 12.1 | 82.1 | 63.7 |
| Non-negative cable, clip at 0 | `lrelu_nonneg-clamp` | 3 | 19,850 | 88.73 ± 0.25 | -0.42 ± 0.15 | 0.319 | 61.8 | 27.4 | 15.6 | 12.3 | 82.1 | 63.5 |
| Non-negative cable, softplus | `lrelu_nonneg-softplus` | 3 | 19,850 | 87.62 ± 0.08 | -1.53 ± 0.15 | 0.354 | 68.4 | 34.6 | 20.2 | 14.3 | 80.8 | 64.3 |
| Non-negative cable, exponential | `lrelu_nonneg-exp` | 3 | 19,850 | 87.71 ± 0.08 | -1.44 ± 0.13 | 0.352 | 67.8 | 34.4 | 20.2 | 14.2 | 80.9 | 64.4 |


## Experiment 4: depth

| Variant | tag | n | Weights | Test acc. (%) | vs baseline | Test loss | σ=0.25 | σ=0.5 | σ=0.75 | σ=1.0 | shift 1px | shift 2px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paper B baseline: LeakyReLU, free cable | `lrelu_free` | 3 | 19,850 | 89.15 ± 0.19 |  | 0.302 | 60.6 | 28.5 | 17.0 | 13.4 | 82.4 | 64.0 |
| LeakyReLU, 2 layers | `lrelu_L2` | 3 | 38,410 | 89.45 ± 0.08 | +0.30 ± 0.17 | 0.290 | 58.7 | 29.4 | 18.4 | 14.4 | 82.6 | 64.6 |
| LeakyReLU, 3 layers | `lrelu_L3` | 3 | 56,970 | 89.17 ± 0.35 | +0.02 ± 0.54 | 0.300 | 53.0 | 23.5 | 15.3 | 12.8 | 82.8 | 65.1 |
| NaCaK, 2 layers | `nacak-all_L2` | 3 | 38,410 | 87.12 ± 0.33 | -2.03 ± 0.27 | 0.369 | 68.9 | 32.2 | 17.4 | 12.7 | 79.2 | 60.1 |
| NaCaK, 3 layers | `nacak-all_L3` | 3 | 56,970 | 86.98 ± 0.18 | -2.17 ± 0.07 | 0.367 | 65.0 | 32.1 | 17.9 | 13.2 | 79.6 | 60.7 |


## Experiment 5: wiring rules, front end, feedback

| Variant | tag | n | Weights | Test acc. (%) | vs baseline | Test loss | σ=0.25 | σ=0.5 | σ=0.75 | σ=1.0 | shift 1px | shift 2px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paper B baseline: LeakyReLU, free cable | `lrelu_free` | 3 | 19,850 | 89.15 ± 0.19 |  | 0.302 | 60.6 | 28.5 | 17.0 | 13.4 | 82.4 | 64.0 |
| Use-dependent wiring (no synapses on rarely lit pixels) | `wire-usage` | 3 | 19,850 | 89.10 ± 0.14 | -0.05 ± 0.05 | 0.307 | 71.2 | 44.7 | 30.7 | 23.2 | 82.9 | 68.2 |
| Receptive fields placed by pixel variance | `wire-variance` | 3 | 19,850 | 89.01 ± 0.11 | -0.14 ± 0.09 | 0.305 | 67.9 | 37.5 | 23.7 | 18.1 | 82.9 | 66.7 |
| Foveated map | `wire-foveated` | 3 | 19,850 | 89.10 ± 0.06 | -0.05 ± 0.14 | 0.304 | 61.8 | 29.9 | 17.9 | 13.9 | 82.7 | 65.0 |
| Oriented (strip) receptive fields | `wire-oriented` | 3 | 19,850 | 89.05 ± 0.13 | -0.10 ± 0.12 | 0.308 | 63.7 | 30.5 | 17.8 | 13.7 | 82.4 | 63.7 |
| Half local, half wide dendrites | `wire-mixed` | 3 | 19,850 | 89.14 ± 0.12 | -0.01 ± 0.20 | 0.303 | 57.8 | 28.0 | 18.2 | 14.2 | 81.7 | 62.4 |
| ON and OFF channels in front | `front-onoff` | 3 | 19,850 | 88.94 ± 0.17 | -0.21 ± 0.11 | 0.323 | 29.5 | 15.5 | 12.3 | 11.2 | 81.0 | 60.5 |
| Two-zone units with feedback | `feedback` | 3 | 21,258 | 89.25 ± 0.14 | +0.10 ± 0.33 | 0.300 | 54.0 | 26.0 | 16.1 | 13.0 | 82.3 | 64.3 |


## Experiment 5b: sign constraints (Dale's law)

| Variant | tag | n | Weights | Test acc. (%) | vs baseline | Test loss | σ=0.25 | σ=0.5 | σ=0.75 | σ=1.0 | shift 1px | shift 2px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paper B baseline: LeakyReLU, free cable | `lrelu_free` | 3 | 19,850 | 89.15 ± 0.19 |  | 0.302 | 60.6 | 28.5 | 17.0 | 13.4 | 82.4 | 64.0 |
| All weights non-negative, raw pixels | `dale-raw` | 3 | 19,850 | 85.94 ± 0.21 | -3.21 ± 0.16 | 0.408 | 58.9 | 28.6 | 16.4 | 12.6 | 77.7 | 59.2 |
| All weights non-negative, ON and OFF input | `dale-onoff` | 3 | 19,850 | 87.17 ± 0.01 | -1.98 ± 0.20 | 0.378 | 29.8 | 14.9 | 11.8 | 11.0 | 77.7 | 56.1 |
| ... plus one divisive inhibitory unit | `dale-onoff-inh` | 3 | 19,851 | 87.23 ± 0.07 | -1.92 ± 0.18 | 0.377 | 29.6 | 14.7 | 11.7 | 10.9 | 77.8 | 56.1 |


## Experiments 5 and 6: combinations and controls

| Variant | tag | n | Weights | Test acc. (%) | vs baseline | Test loss | σ=0.25 | σ=0.5 | σ=0.75 | σ=1.0 | shift 1px | shift 2px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paper B baseline: LeakyReLU, free cable | `lrelu_free` | 3 | 19,850 | 89.15 ± 0.19 |  | 0.302 | 60.6 | 28.5 | 17.0 | 13.4 | 82.4 | 64.0 |
| Use-dependent wiring + synaptic mapping | `wire-usage+synmap` | 3 | 23,770 | 87.20 ± 0.13 | -1.95 ± 0.07 | 0.362 | 70.6 | 46.7 | 33.2 | 25.7 | 80.4 | 65.6 |
| Use-dependent wiring + the brief's hybrid | `wire-usage+nacak-all_nonneg` | 3 | 19,850 | 86.47 ± 0.12 | -2.68 ± 0.30 | 0.392 | 74.7 | 49.5 | 35.1 | 27.1 | 79.0 | 64.1 |
| Paper B model, initial synaptic weights 10x smaller (control) | `lrelu_small-init` | 3 | 19,850 | 89.10 ± 0.24 | -0.05 ± 0.09 | 0.304 | 61.2 | 28.4 | 17.0 | 13.3 | 82.4 | 63.9 |


## Experiment 6: use-dependent wiring at other sizes (compare with dANN-LRF_D* below)

| Variant | tag | n | Weights | Test acc. (%) | vs baseline | Test loss | σ=0.25 | σ=0.5 | σ=0.75 | σ=1.0 | shift 1px | shift 2px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Use-dependent wiring, S=256, D=1 | `wire-usage_S256_D1` | 3 | 7,434 | 88.04 ± 0.23 | -1.11 ± 0.09 | 0.341 | 63.9 | 41.3 | 29.6 | 23.0 | 81.9 | 68.5 |
| Use-dependent wiring, S=256, D=2 | `wire-usage_S256_D2` | 3 | 12,042 | 88.60 ± 0.17 | -0.55 ± 0.23 | 0.319 | 66.8 | 40.7 | 27.9 | 22.2 | 82.8 | 68.9 |
| Use-dependent wiring, S=256, D=4 | `wire-usage_S256_D4` | 3 | 21,258 | 89.32 ± 0.12 | +0.17 ± 0.16 | 0.298 | 70.6 | 45.4 | 31.1 | 23.3 | 83.4 | 69.3 |
| Use-dependent wiring, S=256, D=8 | `wire-usage_S256_D8` | 3 | 39,690 | 89.84 ± 0.12 | +0.69 ± 0.21 | 0.283 | 70.3 | 44.5 | 30.2 | 22.8 | 84.1 | 69.6 |


## Experiment 6b: Paper B's noise protocol (noise in training and test images; 'vs baseline' is against the clean-trained model)

| Variant | tag | n | Weights | Test acc. (%) | vs baseline | Test loss | σ=0.25 | σ=0.5 | σ=0.75 | σ=1.0 | shift 1px | shift 2px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paper B model, noise 0.5 in training and test | `noisy0.5_lrelu_free` | 3 | 19,850 | 78.20 ± 0.58 | -10.95 ± 0.41 | 0.603 |  |  |  |  |  |  |
| Use-dependent wiring, noise 0.5 in training and test | `noisy0.5_wire-usage` | 3 | 19,850 | 78.71 ± 0.31 | -10.44 ± 0.13 | 0.591 |  |  |  |  |  |  |
| Synaptic mapping, noise 0.5 in training and test | `noisy0.5_synmap_lrelu_free` | 3 | 23,770 | 78.86 ± 0.10 | -10.29 ± 0.28 | 0.585 |  |  |  |  |  |  |
| Fully connected ANN (784-1024-128-10), noise 0.5 in training and test | `noisy0.5_vANN` | 3 | 936,330 | 77.72 ± 0.57 | -11.43 ± 0.39 | 1.535 |  |  |  |  |  |  |


## All other runs

| Variant | tag | n | Weights | Test acc. (%) | vs baseline | Test loss | σ=0.25 | σ=0.5 | σ=0.75 | σ=1.0 | shift 1px | shift 2px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dANN-LRF_D1 | `dANN-LRF_D1` | 3 | 7,434 | 87.79 ± 0.15 | -1.36 ± 0.30 | 0.346 | 51.4 | 27.3 | 17.4 | 13.4 | 81.7 | 66.7 |
| dANN-LRF_D2 | `dANN-LRF_D2` | 3 | 12,042 | 88.50 ± 0.04 | -0.65 ± 0.16 | 0.322 | 56.5 | 26.7 | 16.3 | 12.9 | 82.0 | 64.1 |
| dANN-LRF_D4 | `dANN-LRF_D4` | 3 | 21,258 | 89.25 ± 0.15 | +0.10 ± 0.21 | 0.300 | 62.7 | 31.1 | 20.0 | 15.2 | 82.9 | 65.8 |
| dANN-LRF_D8 | `dANN-LRF_D8` | 3 | 39,690 | 89.99 ± 0.19 | +0.84 ± 0.11 | 0.283 | 57.6 | 28.0 | 17.9 | 14.0 | 83.6 | 65.9 |
| dANN-LRFdiag_D1 | `dANN-LRFdiag_D1` | 3 | 7,434 | 82.38 ± 0.48 | -6.77 ± 0.37 | 0.486 | 49.8 | 26.8 | 18.3 | 14.8 | 75.0 | 60.5 |
| dANN-LRFdiag_D2 | `dANN-LRFdiag_D2` | 3 | 12,042 | 83.85 ± 0.09 | -5.30 ± 0.23 | 0.450 | 51.8 | 27.6 | 18.7 | 15.0 | 76.1 | 61.5 |
| dANN-LRFdiag_D4 | `dANN-LRFdiag_D4` | 3 | 21,258 | 84.27 ± 0.31 | -4.88 ± 0.15 | 0.433 | 51.2 | 25.7 | 17.2 | 14.5 | 76.9 | 62.2 |
| dANN-LRFdiag_D8 | `dANN-LRFdiag_D8` | 3 | 39,690 | 84.89 ± 0.39 | -4.26 ± 0.58 | 0.415 | 48.1 | 23.8 | 15.9 | 13.7 | 77.2 | 62.4 |
| dANN-R_D1 | `dANN-R_D1` | 3 | 7,434 | 87.65 ± 0.03 | -1.50 ± 0.22 | 0.347 | 64.8 | 31.7 | 18.8 | 14.3 | 80.0 | 61.6 |
| dANN-R_D2 | `dANN-R_D2` | 3 | 12,042 | 88.33 ± 0.09 | -0.82 ± 0.18 | 0.326 | 65.0 | 32.6 | 19.2 | 14.7 | 80.4 | 60.8 |
| dANN-R_D4 | `dANN-R_D4` | 3 | 21,258 | 88.82 ± 0.11 | -0.33 ± 0.16 | 0.311 | 61.7 | 30.4 | 18.6 | 14.5 | 81.0 | 60.6 |
| dANN-R_D8 | `dANN-R_D8` | 3 | 39,690 | 89.30 ± 0.27 | +0.15 ± 0.17 | 0.298 | 61.6 | 29.1 | 17.8 | 13.6 | 81.6 | 61.1 |
| linear_nonneg | `linear_nonneg` | 3 | 19,850 | 88.42 ± 0.23 | -0.73 ± 0.24 | 0.324 | 57.6 | 29.0 | 18.4 | 14.3 | 80.1 | 59.2 |
| nacak10-learng_free | `nacak10-learng_free` | 3 | 22,922 | 88.27 ± 0.20 | -0.88 ± 0.10 | 0.330 | 61.7 | 30.1 | 18.5 | 14.2 | 80.1 | 60.1 |
| nacak100_free | `nacak100_free` | 3 | 19,850 | 88.18 ± 0.17 | -0.97 ± 0.05 | 0.329 | 58.1 | 27.8 | 17.6 | 13.6 | 80.1 | 60.3 |
| nacak10_nonneg | `nacak10_nonneg` | 3 | 19,850 | 88.09 ± 0.04 | -1.06 ± 0.22 | 0.333 | 61.4 | 31.2 | 19.4 | 14.7 | 80.0 | 60.3 |
| nacak1_free | `nacak1_free` | 3 | 19,850 | 88.11 ± 0.14 | -1.04 ± 0.25 | 0.333 | 60.7 | 29.4 | 18.2 | 14.1 | 80.1 | 59.9 |
| nacak30_free | `nacak30_free` | 3 | 19,850 | 88.31 ± 0.11 | -0.84 ± 0.08 | 0.328 | 59.0 | 28.5 | 17.4 | 13.5 | 80.2 | 60.1 |
| nacak3_free | `nacak3_free` | 3 | 19,850 | 88.05 ± 0.18 | -1.10 ± 0.16 | 0.333 | 60.9 | 30.0 | 18.5 | 14.3 | 80.2 | 59.9 |
| vANN_D1 | `vANN_D1` | 3 | 269,322 | 89.13 ± 0.91 | -0.02 ± 1.10 | 0.367 | 58.5 | 26.9 | 16.4 | 13.2 | 81.5 | 62.4 |
| vANN_D2 | `vANN_D2` | 3 | 535,818 | 89.31 ± 0.24 | +0.16 ± 0.20 | 0.384 | 64.2 | 35.5 | 23.4 | 18.2 | 82.2 | 64.0 |
| vANN_D4 | `vANN_D4` | 3 | 1,068,810 | 89.55 ± 0.40 | +0.40 ± 0.59 | 0.374 | 61.9 | 31.1 | 19.3 | 15.3 | 82.5 | 63.9 |
| vANN_D8 | `vANN_D8` | 3 | 2,134,794 | 89.40 ± 0.56 | +0.25 ± 0.39 | 0.376 | 62.9 | 30.7 | 18.9 | 15.1 | 82.6 | 64.2 |
