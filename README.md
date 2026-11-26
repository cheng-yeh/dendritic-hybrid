# dendritic-hybrid

**Does biology help a dendritic neural network?** Final project for BMED 7610 (Quantitative Neuroscience).

We start from the dendritic ANN of Chavlis & Poirazi (2025), called **Paper B** here, and switch in
the biophysical parts of Jones & Kording (2022), called **Paper A**: ion-channel (NaCaK) activations,
conductance-based synapses and non-negative cable weights. We also test stacked layers and ten
wiring and sign-constraint designs taken from cortical anatomy. Everything is measured on
Fashion-MNIST by accuracy, accuracy per weight, and robustness to noise.

![The model and its switches](figures/fig0_model.png)

192 trained models and 14 figures, all made on a two-core CPU. One model trains in 1 to 5 minutes.

## Findings

1. **Paper B's headline reproduces.** A dendritic ANN with 39,690 weights reaches 89.99%, the same
   as fully connected networks with 7 to 54 times more weights (89.13 to 89.55%). *Experiment 1*
2. **Most of that comes from the wiring.** With linear dendrites, that is with no dendritic
   nonlinearity at all, the network still reaches 88.46% (89.15% with LeakyReLU). *Experiment 2*
3. **The biophysical hybrid is less accurate.** NaCaK in every unit with non-negative cable weights
   reaches 86.67%, against 89.15% for Paper B's model with the same 19,850 weights. NaCaK is 98.4%
   a straight line over its working range, and the same network with no nonlinearity at all scores
   85.93%. *Experiment 3*
4. **Conductances train like ordinary weights.** Same optimizer, same learning rate. Keep them
   non-negative by reflecting or clipping after each step (88.77%, 88.73%), not by a softplus or
   exponential re-parametrization (87.62%, 87.71%). A dendrite built from conductances keeps 88.77%
   with the same number of parameters. *Experiment 3*
5. **Depth helps little.** A second dendrite-to-soma layer adds 0.3 points and a third adds
   nothing. A wider single layer adds 0.8 points for the same number of weights. *Experiment 4*
6. **One biological design helps, and it helps on noise.** None of ten designs raised clean
   accuracy. Use-dependent wiring, which makes no synapses on rarely lit pixels, raised accuracy
   under unseen pixel noise (s.d. 0.5) from 28.5% to 44.7% with unchanged clean accuracy and
   weights. The cause: the trained Paper B model puts its largest weights on rarely lit pixels.
   *Experiments 5 and 6*

| Accuracy by type of unit | Accuracy under noise |
|---|---|
| ![units](figures/fig9_units_accuracy.png) | ![noise](figures/fig12_noise.png) |

The full analysis, with equations, every figure and every table, is in
**[docs/REPORT.md](docs/REPORT.md)**.

## Quick start

```bash
pip install -r requirements.txt        # numpy, torch, torchvision, matplotlib, pytest (CPU is enough)
python -m pytest tests -q              # 10 checks, a few seconds
python examples/demo.py                # trains 3 small models and compares them, about 1 minute
bash scripts/reproduce.sh              # rebuilds every table and figure from the stored results
```

Train one model from Python:

```python
from dhybrid.train import run

# Paper B's dendritic ANN: 128 somata x 8 dendrites x 16 synapses, 19,850 weights
res, model = run(kind="hybrid", S=128, D=8, seed=1)

# the hybrid of the project brief: NaCaK units and non-negative cable weights
res, model = run(kind="hybrid", S=128, D=8, seed=1, dend_act="nacak", soma_act="nacak", cable="nonneg")

print(res["test_acc"], res["n_params"], res["robust"])   # accuracy, weights, noise and shift test
```

`python scripts/run_grid.py --list` prints every experiment and every model in it.

## Repository map

| Path | Contents |
|---|---|
| [docs/REPORT.md](docs/REPORT.md) | The write-up: setup, equations, six experiments, limits, what can be claimed |
| [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md) | How the code is organized, every switch, every experiment, how to extend it |
| [docs/UPSTREAM_NOTES.md](docs/UPSTREAM_NOTES.md) | How faithful the re-implementation is, issues found in the two public code bases, the data caveat |
| `dhybrid/` | The library: models, wiring rules, NaCaK, training loop, analysis helpers |
| `scripts/` | Experiment runner, analysis and figure scripts, `reproduce.sh` |
| `examples/demo.py` | A one-minute tour of the code |
| `tests/` | 10 checks: wiring identical to the original code, equations, constraints, every variant trains |
| `results/` | One JSON line per trained model (`*.jsonl`), summary tables (`summary.md`, `summary_hybrid.md`), analysis outputs (`*.json`), and the saved models the analyses read |
| `figures/` | `fig0` to `fig13` |
| `data/fmnist.npz` | The Fashion-MNIST copy used for every result |
| `patches/` | The one-line patch needed to run the original `dendritic_anns` code on current Keras |

## The model and its switches

The network is `pixels -> dendrites -> somata -> classes`. Each dendrite reads 16 pixels and each
soma owns `D` dendrites. `dhybrid.hybrid.HybridDANN` builds it, and every argument below changes
one part. The first value in each row is Paper B's choice; with all of them the model is Paper B's
dendritic ANN, weight for weight.

| Argument | Values | What it changes |
|---|---|---|
| `front` | `raw`, `onoff`, `synmap` | Input stage: raw pixels, fixed ON and OFF center-surround channels, or Paper A's synaptic voltage mapping (a trainable sigmoid per pixel) |
| `synapse` | `linear`, `cond` | Dendrite sums weighted inputs, or its voltage is a conductance-weighted mean of reversal potentials |
| `syn_sign` | `free`, `nonneg` | Sign of the synaptic weights |
| `dend_act`, `soma_act` | `lrelu`, `nacak`, `linear`, `relu` | Activation of dendrites and somata |
| `cable` | `free`, `nonneg`, `cond` | Dendrite-to-soma weights: any sign, non-negative (Paper A), or true conductances (weighted average with a leak) |
| `how` | `abs`, `clamp`, `softplus`, `exp` | How a non-negative parameter is kept non-negative |
| `learn_g` | `False`, `True` | Fixed or trainable Na, Ca, K conductances in every NaCaK unit |
| `wiring` | `lrf`, `usage`, `variance`, `oriented`, `foveated`, `mixed`, `random` | Which 16 pixels each dendrite reads |
| `depth` | `1`, `2`, `3` | Number of stacked dendrite-to-soma layers |
| `feedback` | `False`, `True` | A second pass in which the first-pass class probabilities scale each soma |
| `norm` | `None`, `div` | One inhibitory unit that divides every soma by the mean activity |

## Experiments

| # | Question | Grids in `scripts/run_grid.py` | Models | Figures |
|---|---|---|---|---|
| 1 | Does Paper B's efficiency claim hold? | `baseline`, `baseline_extra` | 48 | fig1, fig6 |
| 2 | Wiring or dendritic nonlinearity? Paper A's constraints in the dendrites | `hybrid` | 36 | fig2 to fig5 |
| A | Does NaCaK beat LeakyReLU in Paper A's own tree? | `scripts/run_ktree.py` | 19 trees | fig7 |
| 3 | Do conductance-based units help? How is a conductance trained? | `conductance`, `nonneg`, `extra` | 36 | fig8, fig9 |
| 4 | Does depth help? | `depth` | 12 | fig10 |
| 5 | Do wiring designs, sign constraints or feedback help? | `wiring`, `dale`, `feedback`, `combo`, `dsweep` | 48 | fig11 |
| 6 | Which models survive noise, and why? | the noise test stored with every run, `noisytrain` | 12 | fig12, fig13 |

Every model is trained with Paper B's settings (Adam, learning rate 0.001, batch 128, 25 epochs,
cross-entropy) on three seeds. The seed fixes the wiring, the initial weights and the order of the
training data.

## Reproducing

```bash
bash scripts/reproduce.sh              # analysis only, about a minute: all tables and figures
bash scripts/reproduce.sh --train      # retrain first, about 5 CPU-hours (delete results/*.jsonl to start clean)
python scripts/run_grid.py depth --shard 0/2 &   # a grid can be split over processes
python scripts/run_grid.py depth --shard 1/2 &
```

Training appends to `results/<grid>.jsonl` and skips what is already there, so it can be stopped
and restarted. On the same machine a given seed reproduces the stored numbers exactly.

## Read this before quoting numbers

- **One dataset.** Fashion-MNIST only. CIFAR-10 was not run.
- **The data copy.** `data/fmnist.npz` came from a package mirror and its train/test split may
  differ from the official one. See [docs/UPSTREAM_NOTES.md](docs/UPSTREAM_NOTES.md).
- **Three seeds.** A difference under about 0.4 points is within the spread between seeds.
- **Two noise protocols.** Most of the noise results test clean-trained models on noise they never
  saw. Paper B trains on the noise. Under Paper B's protocol use-dependent wiring gives no advantage.
- **The noise result needs an empty background.** It relies on pixels that are almost never lit,
  which natural images do not have.
- **Uneven tuning.** The conductance models had a three-epoch pilot for their starting scale.
  Nothing else was tuned.

## Next steps

1. Run the key models on a second dataset (CIFAR-10 or KMNIST). `docs/CODE_GUIDE.md` lists what to change.
2. Five seeds for the four comparisons that carry the report: Paper B's model, the hybrid, the
   conductance dendrite, use-dependent wiring.
3. A stacked network whose somata keep the image map, to give depth a fair test.
4. A NaCaK variant tuned to work in its nonlinear range.

## License and credits

GPL-3.0, because `dhybrid/masks.py` is a port of code from
[Poirazi-Lab/dendritic_anns](https://github.com/Poirazi-Lab/dendritic_anns) (GPL-3.0).
`dhybrid/nacak.py` and `dhybrid/ktree.py` are ports from
[ilennaj/ktree_constraints](https://github.com/ilennaj/ktree_constraints) (CC0).

* Chavlis S, Poirazi P (2025). Dendrites endow artificial neural networks with accurate, robust
  and parameter-efficient learning. *Nature Communications* 16:943.
* Jones IS, Kording KP (2022). Do biological constraints impair dendritic computation?
  *Neuroscience* 489:262-274.
* Jones IS, Kording KP (2021). Might a single neuron solve interesting machine learning problems
  through successive computations on its dendritic tree? *Neural Computation* 33:1554-1571.
