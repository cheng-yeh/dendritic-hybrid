# Faithfulness to Paper B, notes on the upstream code, and the data

Three things a reader should know before trusting or re-using the numbers in this repository.

## How faithful is this to the original dendritic ANN?

* **Wiring**: `masks.py` re-implements the sampling of `receptive_fields.py` and consumes random
  numbers in the same order. For the same seed the masks are identical to the original's
  (`tests/test_equivalence.py`, run with `DANN_ORIG=<path to dendritic_anns/codes_>`).
* **Model and training**: same layer sizes, LeakyReLU slope 0.1, Glorot-uniform initial weights
  drawn as for the dense Keras layers, zero biases, Adam (lr 1e-3, eps 1e-7), batch 128,
  cross-entropy, 25 epochs on Fashion-MNIST, 90/10 train/validation split, no early stopping.
* **Storage**: the original keeps dense matrices and masks weights and gradients. We store only
  the synapses that exist and scatter them into a dense matrix on each forward pass. Same
  function, same gradients, about half the training time on a CPU.
* **Check against the original code**: the authors' `main_pytorch.py` (patched, see `patches/`)
  and this code were run on the same configuration (dANN-LRF, D = 8, S = 64, seed 1): 87.91% vs
  88.12% test accuracy, test loss 0.333 vs 0.334.

## Notes on the two upstream repositories

Found while reading and running the code. Each was checked by running the relevant function.

1. **`dendritic_anns`, global receptive fields are broken at HEAD.** After the April 2026
   refactor of `receptive_fields.py`, the branch that should enlarge a soma's neighbourhood has
   an inverted condition. With D = 16, S = 64, 483 of 1,024 dendrites get no synapses. Local
   receptive fields are not affected. Commit `3cd77a6` (Feb 2025) has the original logic.
2. **`dendritic_anns`, diagonal receptive fields between Oct 2024 and Apr 2026.** From commit
   `8ce67ae` (23 Oct 2024) to commit `0d41171` (24 Apr 2026), row and column of each
   receptive-field centre were drawn from two generators with the same seed. With a seed
   (which `main.py` passes) every centre lay on the image diagonal and only 232 of 784 pixels
   were read (see `fig6_wiring.png`). The fixing commit is titled "fix seed in receptive fields
   to avoid the diagonal sampling". The first public version (Aug 2024) drew the two
   coordinates independently, and the paper was submitted in April 2024, so the published
   figures may well be unaffected; we cannot tell from the repository. `sampling="lrf_diag"`
   reproduces the behaviour so its effect can be measured.
3. **`dendritic_anns`, `main.py` drops two flags.** `sparse` and `input_sample` are never passed
   to `make_masks`, so model types 4 and 7 to 11 (vANN-R, the sparse ANNs, the partly dendritic
   ANN) are built with other wiring than their names say. Types 0, 2 and 3 are fine.
4. **`dendritic_anns`, small paper/code differences.** 25 epochs in code vs 20 in the text for
   Fashion-MNIST; a 3x3 block plus 7 pixels of the next ring in code vs "4x4 neighbourhood".
5. **`dendritic_anns` on current libraries.** The PyTorch-backend loop passes a tensor to
   Keras's progress bar; `patches/opt_progbar.patch` fixes it.
6. **`ktree_constraints`** needs PyTorch 1.6-era `torch_sparse`/`sparselinear` and a GPU
   (`.cuda()` is hard-coded). In its training loop the early-stopping signal is the running
   mean of all validation losses so far, it is only consulted after epoch 200, and the best
   checkpoint is not reloaded before testing. `Node_vary=True` and `learn=True` (per-node and
   trainable conductances) exist in the code but are not used in the paper.

## Data

Fashion-MNIST (60,000 training and 10,000 test images). `dhybrid/data.py` reads
`data/fmnist.npz`; if the file is missing it downloads the official files with torchvision.

The copy used for the results in this repo was **not** downloaded from the official source,
because the machine these runs were made on could not reach it. It was converted from the
`fashion-mnist` npm package, which stores all 70,000 images grouped by class. We took the
first 1,000 images of each class as the test set and the remaining 6,000 as the training set.
Pixel statistics match the official dataset (mean 0.2862, s.d. 0.3530) and labels were checked
by eye, but **the train/test partition may differ from the official one**. Compared with the
paper, our vANN accuracies (89.1 to 89.6%) agree with its best vANN (89.3%), while our dANN-LRF
accuracies are roughly 0.5 to 0.9 points above the values read off its Fig. 2e for the same
sizes. The split, later changes to the public sampling code, or reading error could each
explain that. `data/fmnist.npz` is shipped with the repository so that every number here can be reproduced
exactly. To use the official files instead, delete it: `dhybrid/data.py` then downloads them
with torchvision. Do that before quoting absolute accuracies outside the course.

