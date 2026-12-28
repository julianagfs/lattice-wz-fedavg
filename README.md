# Nested Lattice Design for Wyner–Ziv Coding with an Application to Federated Learning

How much can a decoder gain from having an approximation to the vector it needs to reconstruct? These two experiments study different parts of that question. The first changes the lattice and keeps the side information fixed. The second keeps the lattice fixed and changes how clients share the data.

**Start with a notebook.** Both notebooks include the explanations, code, measured results and figures. You can read them on GitHub without installing anything.

| Question | Step-by-step notebook | Saved data | Python script |
| --- | --- | --- | --- |
| Which of three four-dimensional lattices gives the smallest distortion at the same rate? | [1. Quantisation in four dimensions](quantisation_4d/quantisation_4d.ipynb) | [21 measurements](quantisation_4d/results.csv) | [Run experiment 1](quantisation_4d/quantisation_4d.py) |
| When does a compressed client update help the server decode the other four? | [2. One FedAvg round on MNIST](mnist_fedavg/mnist_fedavg.ipynb) | [11 data splits](mnist_fedavg/results.csv) | [Run experiment 2](mnist_fedavg/mnist_fedavg.py) |

## 1. What does the lattice change?

This illustrates the paper’s discussion of **higher dimensions**. Take one Gaussian matrix of size 128 × 128 and read each row four numbers at a time. Each of the 4,096 blocks has an approximation at distance at most one. The decoder knows this approximation. The encoder only needs the bound.

We compare the integer lattice, two copies of the hexagonal lattice, and the four-dimensional lattice $D_4$. For each pair $(\Lambda,q\Lambda)$, we use the innovation radius to choose the smallest scale in the paper’s decoding guarantee. At a given $q$, each method has $q^4$ labels and rate $R=\log_2 q$ bits per real coordinate. We test $q=2$ to $8$ with 100 dither draws per block. These are repeated measurements on **one matrix**.

![Measured and predicted mean squared error per real coordinate at seven rates](quantisation_4d/distortion_rate.png)

**Read vertically at one rate.** The markers show the measurements. The lines join the predictions from the innovation–distortion coefficient. At $q=2$, the measured errors are 0.3334, 0.2780 and 0.2169, respectively. The $D_4$ pair gives the smallest error of these three at every tested rate. This does not establish optimality over all four-dimensional pairs.

## 2. When does side information help?

This tests the paper’s **one-round FedAvg comparison**. Five clients each train on 1,000 MNIST images. We keep client 1 fixed and change which images clients 2 to 5 see. Each split starts from the same zero model. We compare two ways to send the resulting updates using the same hexagonal fine lattice.

- **Direct coding** sends a label for one of 19 points per two-dimensional block.
- **Wyner–Ziv (WZ)** sends client 1 directly. Its reconstructed update helps the server select a point from each received coset for the remaining clients.

Both methods use **83,300 update bits**. Step 6 follows eight real coordinates through four labels and one 17-bit word. It explains why grouping labels does not change the quantisation dimension.

![Ratio of WZ to direct aggregation MSE for eleven splits of the same MNIST images](mnist_fedavg/mismatch.png)

**Each dot is one split.** The horizontal coordinate $\Delta/a$ compares the largest original block mismatch with the largest original block length. The vertical coordinate divides the WZ mean squared error (MSE) of the aggregate by the direct MSE. Below 1, WZ gives less error. The vertical line at about 0.673 marks the predicted change for these scales. WZ gave less error on eight splits and direct coding on three.

The simulator uses the original updates to compute both bounds. The bit count includes the auxiliary update but excludes the cost of agreeing on scales and seeds, and network headers. The test measures compression error in one round, not accuracy or convergence over training.

## Run the experiments

1. Use **Code → Download ZIP** on GitHub and extract the folder. Open a terminal there.
2. Use Python 3 with NumPy and Matplotlib. For JupyterLab, run the following commands in order.

```sh
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab
```

3. Open an `.ipynb` file, choose the **Python 3** kernel and run the cells from top to bottom with **Shift + Enter**. The notebook and script for the same experiment are alternatives. Running either replaces its own CSV and figure.

If you prefer a script, install only the packages in `requirements.txt` and run either command from the repository root.

```sh
python quantisation_4d/quantisation_4d.py
python mnist_fedavg/mnist_fedavg.py
```

Experiment 1 runs offline. Experiment 2 downloads the two training files from the [CVDF mirror of MNIST](https://github.com/cvdfoundation/mnist) on the first run. To run it offline, place `train-images-idx3-ubyte.gz` and `train-labels-idx1-ubyte.gz` in `mnist_fedavg/data/`. The script checks both files and selects the first 500 images of each digit. To redraw only the MNIST plot, run steps 1 and 11 of the notebook.

We tested the scripts and notebooks with Python 3.13, NumPy 2.3.2 and Matplotlib 3.10.5. The seeds are in the code. Small differences in the last decimal places may occur across machines.

[Earlier synthetic experiments](https://github.com/julianagfs/lattice-wz-fedavg/tree/ee37baed5dad027e3770a2a5b8e036b1ffeeefc4) are available in the repository history.
