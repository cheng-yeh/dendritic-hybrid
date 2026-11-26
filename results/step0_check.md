# Step 0: the original code and this rewrite on the same configuration

Configuration: dANN with local receptive fields, D = 8 dendrites per soma, S = 64 somata,
16 synapses per dendrite, Fashion-MNIST, 25 epochs, seed 1.

| code | command | test accuracy | test loss |
|---|---|---|---|
| Authors' code (Poirazi-Lab/dendritic_anns at fadc384, with `patches/opt_progbar.patch`) | `python main_pytorch.py 0 0 0 1 2 0.0 fmnist 8 64 1 16 0 0 0.001 out/` | 0.8791 | 0.3331 |
| This repo | `run(kind="dann", seed=1, S=64, D=8, sampling="lrf")` | 0.8812 | 0.3343 |

The two runs use the same wiring (the masks are identical for the same seed) but different
random number streams for the initial weights and the batch order, so they are not expected to
agree to the last digit.
