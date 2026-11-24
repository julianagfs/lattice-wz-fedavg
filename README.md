# Nested lattice Wyner–Ziv coding for federated averaging

This repository contains the SageMath notebook and numerical results for two experiments. The first compares square and hexagonal nested lattice pairs at the same rate and innovation bound. The second measures the error in one FedAvg aggregate at comparable uplink costs on synthetic clients whose updates are close by design. It does not measure end-to-end training performance.

## Reproduce the experiments

1. Open `comparisons.ipynb` in Jupyter with the **SageMath** kernel (tested with SageMath 10.8). No external dataset is needed.
2. For a quick check, keep `MODE = "smoke"`. To reproduce the reported plot and table, set `MODE = "full"` in the first code cell. Keep `SEED = 20261124`.
3. Run all cells in order. The notebook displays the plots and prints the index-13 comparison. New results are written to the output directory named in the notebook; the files alongside this README are the saved full-run results.

## Files

- [comparisons.ipynb](comparisons.ipynb) — self-contained experiments and code.
- [geometry.csv](geometry.csv) — theoretical and measured distortion for both lattice families.
- [one_round.csv](one_round.csv) — one-round aggregate errors and total transmitted bits. Select rows with `index = 13` to reproduce the table.
- [one_round.png](one_round.png) — measured aggregation error versus total uplink cost, including the auxiliary packet when used.
