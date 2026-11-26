# Biophysical dendrites in a dendritic neural network

BMED 7610 final project report. Fashion-MNIST, 192 trained models, three seeds per model.
Code and commands: [../README.md](../README.md) and [CODE_GUIDE.md](CODE_GUIDE.md).

## 1. Summary

**Question.** If the biophysical parts of Jones & Kording (2022, "Paper A") are put into the
dendritic network of Chavlis & Poirazi (2025, "Paper B"), does the network become more accurate,
more efficient per weight, or more robust to noise?

**Answer.** Not more accurate and not more efficient. One biological idea made the network much
more robust to noise, and it concerns where the synapses go, not how the units compute.

1. Paper B's headline reproduces: 39,690 weights give 89.99%, the accuracy of fully connected
   networks with 7 to 54 times more weights (Experiment 1).
2. Most of the dendritic network's accuracy comes from its wiring. With linear dendrites it still
   reaches 88.46% (Experiment 2).
3. The hybrid of the project brief, NaCaK in every unit with non-negative cable weights, reaches
   86.67% against 89.15% for Paper B's model with the same 19,850 weights. NaCaK is 98.4% a
   straight line over its working range (Experiment 3).
4. Conductances train with the ordinary optimizer once they are kept non-negative. The gradient of
   a conductance is a driving force divided by the total conductance (Section 8).
5. A second dendrite-to-soma layer adds 0.3 points and a third adds none. A wider single layer
   adds 0.8 points for the same weights (Experiment 4).
6. None of ten biological designs raised clean accuracy. Use-dependent wiring raised accuracy
   under unseen noise of s.d. 0.5 from 28.5% to 44.7% at no cost. The trained Paper B model puts
   its largest weights on rarely lit pixels, and noise lights them all at once (Experiments 5, 6).

## 2. The two papers

**Paper A**, Jones & Kording (2022), models one neuron as a binary tree: 1,024 inputs at the
leaves, ten levels, one output. It asks whether three biological constraints hurt the tree's
ability to learn: an ion-channel activation function (NaCaK), a conductance-based synapse in
front of every input, and non-negative weights. Its answer is that they do not, and that NaCaK
trees do better than LeakyReLU trees.

**Paper B**, Chavlis & Poirazi (2025), builds a network of many simple dendritic neurons. Each
dendrite reads only 16 input pixels, each soma reads only its own dendrites, and everything else
is an ordinary network with LeakyReLU units. It reports that such networks match fully connected
ones with far fewer weights, overfit less and cope better with noise.

The project brief asks for a hybrid: Paper A's NaCaK units and non-negative cable weights inside
Paper B's wiring. After the first group meeting three more questions were added: more depth,
conductance-based activation functions and how to train them, and whether other biological
designs improve the network.

## 3. Model and setup

![model](../figures/fig0_model.png)

Every experiment changes one or two switches and leaves the rest on Paper B's setting.

| Item | Setting |
|---|---|
| Data | Fashion-MNIST: 54,000 training, 6,000 validation and 10,000 test images |
| Base model | 128 somata, 8 dendrites per soma, 16 synapses per dendrite: 19,850 weights (Experiment 1 uses 256 somata) |
| Training | Adam, learning rate 0.001, batch 128, 25 epochs, cross-entropy, no early stopping (Paper B's code settings) |
| Repeats | 3 seeds; the seed sets the wiring, the initial weights and the data order |
| Accuracy | Test accuracy after the last epoch, mean ± s.d. over seeds |
| Change | Mean difference to Paper B's model with the same seed, in percentage points |
| Noise test | Trained on clean images, tested with Gaussian pixel noise of s.d. 0.25 to 1.0 added to the test images (same noise for every model) |
| Shift test | Test images moved by 1 or 2 pixels |

With three seeds, a difference under about 0.4 points is within the spread between seeds.

## 4. Experiment 1: does the paper's headline hold? (S = 256 somata)

![Experiment 1](../figures/fig1_reproduction.png)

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

* **Same accuracy, far fewer weights.** The dANN-LRF with D = 8 has 39,690 weights and
  reaches 89.99 ± 0.19%. The four vANNs have 269,322 to 2,134,794 weights and reach
  89.13 to 89.55%.
* **Less overfitting.** Test loss 0.283 for that dANN against 0.367 to 0.384 for the vANNs. The
  largest vANN's validation loss bottoms out at epoch 9 (0.326) and rises to
  0.410; the dANN's is still falling at epoch 25 (0.298).
* **Local receptive fields beat random inputs by a little** (89.99 vs 89.30% at D = 8), as in the paper.
* **Receptive fields confined to the image diagonal cost about 5 points** (82.38 to 84.89%
  for D = 1 to 8). This is what the public code did between Oct 2024 and Apr 2026 (see
  [UPSTREAM_NOTES.md](UPSTREAM_NOTES.md)). The paper's reported accuracies are in the range of the full-image version, not this one.

![Wiring](../figures/fig6_wiring.png)

## 5. Experiment 2: Paper A's constraints inside the dANN (S = 128, D = 8, 19,850 weights)

![Experiment 2](../figures/fig3_hybrid.png)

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

* **Most of the accuracy is wiring.** With *linear* dendrites (no dendritic nonlinearity at all) the
  dANN still reaches 88.46%. LeakyReLU dendrites add 0.69 points.
* **NaCaK does no better than linear.** 88.08%, which is 1.07 below LeakyReLU and
  0.38 below linear, in all three seeds. The voltage scale does not matter (88.05 to 88.31%
  from 1 to 100 mV per unit of drive, `fig4_operating_range.png`). Trainable per-dendrite
  conductances add 0.19 points.
* **Non-negative cable weights are cheap.** They cost 0.38 points with LeakyReLU dendrites,
  0.04 with linear and 0.00 with NaCaK dendrites.

![NaCaK](../figures/fig2_nacak.png)

Why NaCaK behaves like a linear unit here: its slope stays between 0.36 and 0.80 over the whole
voltage range. Jones & Kording apply it ten times in a row down a tree; a dANN dendrite applies
its nonlinearity once.

![Weights and selectivity](../figures/fig5_weights_selectivity.png)

Left: with free cable weights about half of them end up negative, in two clumps with a gap at
zero (as in the paper's Fig. 5a). Middle and right: dANN units respond to many classes, vANN units
to one or two (as in the paper's Fig. 5c).

## 6. Paper A check: the k-tree neuron

![k-tree](../figures/fig7_ktree.png)

`dhybrid/ktree.py` is a dependency-free port of the k-tree. This is a first look, not a
replication: few trials, k = 1 (and 4 for LeakyReLU) only. See the last table of
`results/summary.md`. With the original stopping rule (up to 2,000 epochs) NaCaK trees reach 82.25 ± 1.21% and
LeakyReLU trees 79.92 ± 1.45% at k = 1 (3 trials each): the same ordering as the paper's Fig. 2B
and roughly the same values. With a short budget of 300 epochs, 2 of 5 NaCaK trees were still at
chance. NaCaK trees learn slowly at first, which is why the paper's long training matters.

## 7. Conductance-based units

All the biophysical units used here come from one equation. At steady state the currents into a
compartment cancel, so its voltage is the average of the reversal potentials, weighted by the
conductances:

```math
C\,\frac{dV}{dt} = \sum_k g_k\,(E_k - V) = 0 \quad\Longrightarrow\quad V = \frac{\sum_k g_k\,E_k}{\sum_k g_k}
```

An ordinary network unit computes a weighted sum and has no denominator. The denominator is the
whole difference: it keeps the voltage between the reversal potentials and it makes inhibition
divide the response.

![units](../figures/fig8_units.png)

**NaCaK activation (Paper A).** The node adds three voltage-dependent currents to its input
voltage V, in mV relative to rest:

```math
\mathrm{NaCaK}(V) = \tfrac{1}{2}\left[\,V + g_{Na} I_{Na}(V) + g_{Ca} I_{Ca}(V) + g_{K} I_{K}(V)\,\right]
```

```math
I_{Na} = \frac{0.0878\,(113.68 - V)}{1 + e^{\,6.39 - V/8.98}} \qquad
I_{Ca} = \frac{0.129\,(69.62 - V)}{1 + e^{-4.40 - V/4.25}} \qquad
I_{K} = \frac{-2.23}{0.436 + e^{-0.132\,(V - 16.74)}}
```

Paper A fixes every g at 1. Inside the network a unit's drive u is turned into millivolts with a
scale s of 10 mV per unit, and the activation is `[NaCaK(s u) - NaCaK(0)] / s`.

**Synaptic voltage mapping (Paper A).** Every input x gets its own synapse with an excitatory
conductance, an inhibitory conductance and a leak:

```math
V_{syn}(x) = \frac{g_e E_e + g_i E_i + g_0 E_0}{g_e + g_i + g_0}, \qquad g_e = e^{a_1 x + a_2}, \quad g_i = e^{b_1 x + b_2}
```

with reversal potentials of 50, -70 and -65 mV. When the leak is small this is exactly a logistic
function of the input, which `tests/test_hybrid.py` checks:

```math
V_{syn}(x) = E_i + (E_e - E_i)\,\sigma\!\left((a_1 - b_1)\,x + (a_2 - b_2)\right)
```

So the mapping is a trainable sigmoid on every pixel, with its own gain and threshold. It adds 5
parameters per pixel, 3,920 in total.

**Conductance dendrite (new here).** The same equation applied to a dendrite with its 16 synapses.
The sign of a stored weight says whether the synapse is excitatory or inhibitory and its size is
the conductance:

```math
V_d = \frac{E_e\,G_e + E_i\,G_i}{G_e + G_i + g_L}, \qquad G_e = \sum_j \max(w_j, 0)\,x_j, \quad G_i = \sum_j \max(-w_j, 0)\,x_j
```

Voltages are relative to rest, with E_e = +115 mV and E_i = -5 mV. The leak `g_L` takes the place
of the bias, so the model has exactly as many parameters as Paper B's. The dendrite saturates
below 115 mV. Because E_i sits only 5 mV below rest, inhibition barely subtracts; it adds to the
denominator and scales the response down (shunting inhibition). With excitation equal to the
leak, the response is 58 mV without inhibition, 37 mV with inhibition of one leak and 20 mV with
three (right panel above).

**Conductance cable (new here).** Paper A's constraint makes the cable weights non-negative but
still sums them. A real axial conductance also appears in the denominator:

```math
V_s = \frac{\sum_d g_d\,V_d}{\sum_d g_d + g_L}, \qquad g_d \ge 0
```

The soma voltage is then a weighted average of its dendrites and of rest.

## 8. How a conductance is trained alongside ordinary weights

A conductance is trained exactly like a weight. It is a parameter, backpropagation gives its
gradient, and the same Adam optimizer updates it in the same step with the same learning rate.
Two things differ: its gradient has a physical meaning, and it must stay non-negative.

**The gradient of a channel conductance is the current through that channel.**

```math
\frac{\partial\,\mathrm{NaCaK}}{\partial g_{Na}} = \tfrac{1}{2}\,I_{Na}(V)
```

A unit's sodium conductance goes up when more sodium current would lower the loss. A channel that
carries no current at the unit's working voltage gets no update.

**The gradient of a synaptic conductance is a driving force divided by the total conductance.**

```math
\frac{\partial V_d}{\partial G_e} = \frac{E_e - V_d}{G_e + G_i + g_L} \qquad
\frac{\partial V_d}{\partial G_i} = \frac{E_i - V_d}{G_e + G_i + g_L} \qquad
\frac{\partial V_s}{\partial g_d} = \frac{V_d - V_s}{\sum_d g_d + g_L}
```

An ordinary weight has the gradient x_j, whatever state the unit is in. A conductance's gradient
shrinks as the voltage nears the reversal potential and as the total conductance grows, so a
saturated or heavily shunted dendrite slows its own learning.

**Keeping it non-negative.** Four standard ways, tested on the cable weights of Paper B's model:

| Method | Rule | Effect on the update | Test accuracy (%) | Mean cable conductance after training |
|---|---|---|---|---|
| Reflect (Paper A's tree weights) | w ← abs(w) after every step | none while w > 0 | 88.77 ± 0.21 | 0.49 |
| Clip | w ← max(w, 0) after every step | none while w > 0 | 88.73 ± 0.25 | 0.50 |
| Softplus | g = ln(1 + e^θ), train θ | step scaled by a factor below 1 | 87.62 ± 0.08 | 0.11 |
| Exponential (Paper A's synapses) | g = e^θ, train θ | step proportional to g itself | 87.71 ± 0.08 | 0.11 |

Reflecting and clipping are equivalent and cost 0.4 points against free cable weights (89.15%).
The two re-parametrizations cost another point. The reason is speed: with g = e^θ one step
changes g by a fixed percentage, so a conductance that starts small stays small. Cable
conductances start at 0.04 on average; after 25 epochs they had grown 14-fold under reflect or
clip and 3-fold under softplus or exponential (last column, seed 1). Projecting after each step
is the safer default. A re-parametrized conductance needs a larger learning rate or a larger
starting value, which was not tested.

**Where to start.** A conductance unit learns only if it starts on the steep part of its curve.
Each synaptic conductance starts between 0 and 0.15 of the leak, and the soma voltage is read out
in units of 20 mV. Both values came from a three-epoch pilot over five settings.

**What training did to the channel conductances.** With trainable g_Na, g_Ca and g_K in every unit,
all starting at 1, training turned sodium up and the other two down. Dendrites ended at 1.27,
0.77 and 0.62 on average, somata at 1.46, 0.59 and 0.52. Sodium is the current that grows steeply
above 20 mV and potassium is the one that flattens the curve, so training pushed each unit toward
a rectifier. The gain was 0.2 points for 3,456 extra parameters. Paper A's code has the same
switches but its published runs left them off, so trainable channel conductances are an extension.

## 9. Experiment 3: biophysical units inside the dendritic network

No biophysical unit beats LeakyReLU. The hybrid of the brief reaches 86.67% against 89.15% for
Paper B's model with the same 19,850 weights.

![units accuracy](../figures/fig9_units_accuracy.png)

The two dashed lines are Paper B's model (right) and the same network with every unit made linear
(left, 85.93%), which is a linear classifier behind sparse wiring. Every biophysical variant
falls between them.

- **NaCaK is close to a straight line.** Over the voltages the trained network uses (-46 to 36 mV),
  a straight line explains 98.4% of NaCaK's output; for LeakyReLU the figure is 85.7%. A network
  of NaCaK units is therefore close to a linear classifier and scores 0.5 points above one.
  (`scripts/unit_linearity.py`)
- **The cost adds up stage by stage.** NaCaK in the dendrites alone costs 1.1 points; in dendrites
  and somata it costs 2.7.
- **The non-negative cable is cheap.** With NaCaK it changes nothing measurable (86.67% against
  86.47%); with LeakyReLU it costs 0.4 points.
- **The conductance dendrite keeps most of the accuracy:** 88.77% with the same parameters, above
  both the linear and the NaCaK dendrite.
- **Conductance-based summing helps NaCaK.** The all-conductance network (conductance dendrite,
  NaCaK, conductance cable) reaches 87.28%, 0.8 points above plain NaCaK with the same weights.
- **Paper A's synaptic mapping costs accuracy here:** 87.05% with LeakyReLU, and Paper A's full
  neuron model (mapping, NaCaK, non-negative cable) is the lowest at 86.05% with 3,920 more
  weights. The mapping pays back under noise (Experiment 6).

**Parameter efficiency.** Paper B's model with 7,434 weights already reaches 87.79% (Experiment 1).
The hybrid needs 19,850 weights for 86.67%, so it is less than half as efficient.

**Why does NaCaK win in Paper A and lose here?** In our run of Paper A's tree, NaCaK beat LeakyReLU
(82.25% against 79.92%, Section 6). That tree is ten levels deep with two inputs per node. A
gentle function carries a signal through ten levels, and a hard rectifier throws part of it away
at each one. The dendritic network has two stages with 16 inputs per dendrite, so each stage has
to do a lot of nonlinear work. This interpretation fits both results; it was not tested directly.

## 10. Experiment 4: depth

A second dendrite-to-soma layer adds 0.3 points and a third adds nothing. For the same number of
weights, a wider single layer does better.

![depth](../figures/fig10_depth.png)

- **LeakyReLU.** One, two and three layers reach 89.15%, 89.45% and 89.17%. The second layer takes
  the model from 19,850 to 38,410 weights. A single layer with twice the somata has 39,690 weights
  and reaches 89.99%.
- **NaCaK.** One, two and three layers reach 86.47%, 87.12% and 86.98%. The gap to LeakyReLU
  narrows from 2.7 to 2.2 points and does not close.
- **Why depth does not rescue NaCaK.** Its slope is about 0.5 at every voltage, so each stage
  halves the signal. Three layers are six stages and pass about 2% of it at the start of training.

Paper B reports that its networks improve or become more stable with more layers (its
Supplementary Fig. 6). At this size we see the small gain at two layers and none at three. One
limit: layers above the first read 16 somata chosen at random, because somata have no position in
the image. A network whose somata keep the image map might gain more from depth.

## 11. Experiment 5: biological wiring designs and sign constraints

None of the ten designs raised clean accuracy. Every wiring rule landed within 0.2 points of
Paper B's model and the sign constraints cost 2 to 3 points. One design, use-dependent wiring,
raised accuracy under noise by 16 points at no cost.

![designs](../figures/fig11_designs.png)

| Design | What changes | Extra weights |
|---|---|---|
| Use-dependent wiring | No synapse on a pixel that is rarely lit (training mean below 0.05). Each dendrite takes the 16 used pixels nearest its center | 0 |
| Fields placed by pixel variance | Receptive-field centers drawn in proportion to pixel variance | 0 |
| Oriented fields | Each dendrite reads a thin strip of pixels at a random angle | 0 |
| Foveated map | Centers dense in the middle of the image, fields wider toward the edge | 0 |
| Half local, half wide | 4 of a soma's 8 dendrites sample the whole image | 0 |
| Two-zone units with feedback | The class probabilities of a first pass scale each soma's output in a second pass | 1,408 |
| ON and OFF channels | A fixed center-surround filter splits the image into two non-negative channels | 0 |
| All weights non-negative | Synaptic and cable weights kept at 0 or above, as for a network of excitatory cells | 0 |
| ... plus an inhibitory unit | One unit divides every soma by the mean activity of the layer | 1 |

- **Wiring rules barely matter for clean accuracy at this size.** With 1,024 dendrites of 16 pixels
  each, any sensible rule covers the image. Experiment 1 shows where wiring does matter:
  confining fields to the image diagonal cost 5 points.
- **Sign constraints cost 2 to 3 points, and ON and OFF input recovers more than a third of it.**
  With raw pixels and non-negative weights a dendrite can only respond to bright pixels (-3.2
  points). With an OFF channel it can also respond to dark ones (-2.0). One inhibitory unit adds
  nothing measurable.
- **Feedback gave no reliable gain:** +0.1 points, with seeds from -0.2 to +0.4, for 1,408 weights.
- **The ON and OFF filter hurts under noise.** It is a high-pass filter and amplifies pixel noise:
  accuracy at noise 0.5 falls by 13 points.

## 12. Experiment 6: noise robustness

Paper B's model loses most of its accuracy when noise appears only at test time: 89.15% falls to
60.6% at noise 0.25 and to 28.5% at noise 0.5. A fully connected network falls the same way.
Use-dependent wiring lifts those two figures to 71.2% and 44.7% with the same weights and the
same clean accuracy.

![noise](../figures/fig12_noise.png)

**Where the noise gets in.** The damage comes from the empty parts of the image. Noise of 0.5 is
added to some pixels only, and Paper B's model is tested (`results/noise_sources.json`):

| Noise added to | Test accuracy (%) |
|---|---|
| No pixel | 89.15 |
| The object only (pixels above 0 in that image) | 79.39 |
| The 143 rarely lit pixels only (18% of the pixels, 1% of the brightness) | 70.11 |
| The background only (pixels at 0 in that image) | 37.66 |
| Every pixel | 28.79 |

**Why.** A pixel that is rarely lit is very informative when it is lit, so training gives its
synapses large weights: 0.35 on average for pixels lit in under 5% of the images, against 0.17 for
pixels lit in over 80%. On clean images these strong synapses are silent most of the time. Noise
switches them all on at once.

![weights by use](../figures/fig13_weights_by_use.png)

**Three ways to close the door.** Each brings accuracy at noise 0.5 to about 45%.

| Model | Weights | Clean (%) | Noise 0.25 (%) | Noise 0.5 (%) | Shift 2 px (%) |
|---|---|---|---|---|---|
| Paper B's model | 19,850 | 89.15 | 60.6 | 28.5 | 64.0 |
| Same trained model, synapses on the 143 rare pixels removed (16% of synapses, no retraining) | about 17,200 | 88.65 | 72.7 | 45.0 | 67.4 |
| Use-dependent wiring, trained from scratch | 19,850 | 89.10 | 71.2 | 44.7 | 68.2 |
| Paper A's synaptic mapping | 23,770 | 87.05 | 69.7 | 44.9 | 65.8 |
| Conductance dendrite | 19,850 | 88.77 | 34.6 | 17.2 | 64.0 |

- **Pruning and use-dependent wiring are the same idea.** Synapses that are rarely used are
  removed, or never made. This is activity-dependent pruning, which the developing cortex does,
  and it is the one biological design in this project that improved the network.
- **The synaptic mapping works for the same reason.** With it, the weights on rare pixels end up
  five times smaller (0.08 against 0.35, seed 1). It reaches the same robustness and costs 2.1
  points of clean accuracy.
- **The conductance dendrite goes the other way.** Every lit pixel adds to the denominator of its
  voltage equation, so noise on the background probably shunts the whole dendrite. This
  explanation was not tested.
- **A control.** Starting Paper B's model with synaptic weights ten times smaller changes nothing
  (28.4% at noise 0.5). The large weights are learned, not left over from initialization.

**The gain holds at every size tested.** With 256 somata and 1, 2, 4 or 8 dendrites each (7,434 to
39,690 weights), use-dependent wiring raises accuracy at noise 0.5 by 14 to 17 points, to between
41% and 45%. Clean accuracy stays within 0.25 points of Paper B's wiring at all four sizes. So
this wiring buys robustness and does not make the model more efficient on clean images.

**Under Paper B's own protocol the picture changes.** Paper B adds the noise to the training
images as well. With noise of 0.5 in training and test images:

| Model | Weights | Test accuracy (%) | Test loss |
|---|---|---|---|
| Paper B's model | 19,850 | 78.20 ± 0.58 | 0.60 |
| Use-dependent wiring | 19,850 | 78.71 ± 0.31 | 0.59 |
| Synaptic mapping | 23,770 | 78.86 ± 0.10 | 0.59 |
| Fully connected ANN | 936,330 | 77.72 ± 0.57 | 1.53 |

Paper B's claim holds in our runs: trained on noise, the dendritic network matches a fully
connected one with 47 times the weights and overfits far less. And a model that sees the noise in
training learns to handle it, so the wiring and the mapping stop mattering. Use-dependent wiring
protects against noise the model was never trained on.

## 13. Every model at a glance

All models below have 128 somata with 8 dendrites each and were trained on clean images.
The tag is the model's name in `scripts/run_grid.py` and in the result files. Full tables, with
standard deviations of every column: `results/summary.md` and `results/summary_hybrid.md`.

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

## 14. What it means

On Fashion-MNIST, biophysical node activations do not improve the accuracy or the parameter
efficiency of the dendritic network. They cost between 0.4 and 3.1 points at an equal or higher
number of weights.

1. **How nonlinear a unit is matters more than how biological it is.** A straight line explains
   85.7% of LeakyReLU, 98.4% of NaCaK and 100% of a linear unit. Networks built from them score
   89.15%, 86.47% and 85.93%.
2. **A conductance is a weight with a denominator.** The denominator bounds the unit and makes
   inhibition divide. A dendrite built this way kept 88.77% with the same parameters. The same
   denominator made it fragile: accuracy at noise 0.5 fell to 17%.
3. **Biology helped in the wiring and not in the units.** This matches Experiment 2, where linear
   dendrites still gave 88.46%. The principle that paid off was use-dependence: keep no synapses
   on inputs that are rarely active.

### Limits

- **One dataset, with an empty background.** The noise result depends on pixels that are almost
  never lit. Natural images have none.
- **Unseen noise only.** When the noise is also in the training images, as in Paper B, the
  advantage of use-dependent wiring disappears.
- **Small scale.** At most 57,000 weights, 25 epochs, 3 seeds.
- **Uneven tuning.** The conductance models had a short pilot for their starting scale. Paper B's
  model had none, and nothing else was tuned.
- **Depth.** Layers above the first were wired at random.
- **Data.** The Fashion-MNIST copy may be split differently from the official one
  ([UPSTREAM_NOTES.md](UPSTREAM_NOTES.md)).

### What can and cannot be claimed

| Claim | Supported? |
|---|---|
| The hybrid of the brief underperforms Paper B's model because NaCaK is nearly linear | Yes, on 3 seeds with a linear control |
| Conductances can replace weights one for one and train with the same optimizer | Yes, at a cost of 0.4 points for the dendrite alone and 1.9 for the all-conductance network, which also uses NaCaK |
| The dendritic network's weakness to unseen noise sits in synapses on rarely lit pixels, and removing them fixes it at no clean cost | Yes on Fashion-MNIST; untested elsewhere |
| Biophysical units never help a dendritic network | No. One dataset and one network size |
| Use-dependent wiring helps on natural images | No. Not tested, and the simple rule cannot apply there |
| Depth is of no use to dendritic networks | No. Only random upper-layer wiring was tried |

## References

- Jones IS, Kording KP (2022). [Do biological constraints impair dendritic computation?](https://doi.org/10.1016/j.neuroscience.2021.07.036) *Neuroscience* 489:262-274. Code: [ilennaj/ktree_constraints](https://github.com/ilennaj/ktree_constraints).
- Chavlis S, Poirazi P (2025). [Dendrites endow artificial neural networks with accurate, robust and parameter-efficient learning](https://doi.org/10.1038/s41467-025-56297-9). *Nature Communications* 16:943. Code: [Poirazi-Lab/dendritic_anns](https://github.com/Poirazi-Lab/dendritic_anns).
