# Nested Lattice Design for Wyner–Ziv Coding with an Application to Federated Learning

SageMath code and saved results for the paper's numerical evaluation. The experiments use synthetic data and measure block distortion or the error of **one FedAvg aggregate**, not training convergence. They require no external dataset. Both entry points were tested with SageMath 10.8.

| In the paper | Code | Saved result |
| --- | --- | --- |
| Gaussian and Eisenstein block distortion at 22 common indices | [Comparisons notebook](comparisons.ipynb) | [Predictions and measurements](geometry.csv) |
| Table of three matched mean uplink budgets | [Same notebook, one-round experiment](comparisons.ipynb) | [One-round measurements](one_round.csv) |
| Figure of Gaussian and Eisenstein WZ against direct hexagonal coding at 5,440 bits | [Fixed-budget SageMath script](experiment/mismatch-both.sage) | [Vector PDF](experiment/mismatch-both.pdf) · [Figure data](experiment/mismatch-both-summary.csv) · [Instance data](experiment/mismatch-both-instances.csv) |

## Reproduce the block comparison and table

Open `comparisons.ipynb` with the **SageMath** Jupyter kernel. Leave `MODE = "smoke"` for a quick check. For the paper, change it to `"full"`, keep `SEED = 20261124`, and run all cells. The full run writes to `results_full/`. The root CSVs are the saved full-run results.

The block experiment uses 50,000 dither draws per pair at each index. The table compares Gaussian WZ, Eisenstein WZ and an adapted rotated modulo quantiser (RMQ), using the same compressed auxiliary update. It reports the three lowest tested budgets (WZ indices 4, 9 and 13). Bits are the rounded **mean total bits per round**, including the auxiliary packet. The reported aggregation MSE uses five test instances with 100 compression draws each and is displayed in units of `1e-5`. The other budgets, the UVeQFed-style baseline and [the earlier plot](one_round.png) are supplementary, not the paper's fixed-budget comparison.

## Reproduce the fixed-budget figure

From the repository root, run:

```sh
sage experiment/mismatch-both.sage --plot-only  # redraw the PDF from the saved measurements
sage experiment/mismatch-both.sage              # repeat the experiment and regenerate the CSVs and PDF
```

Each scheme uses **exactly 5,440 uplink bits** on the same updates. Direct hexagonal coding uses no decoder side information. Both WZ schemes use the same 880-bit hexagonal auxiliary packet and nineteen 240-bit index-13 packets. Only the nonauxiliary nested pair changes. This direct baseline is not the full UVeQFed encoder.

The script uses seed `20261126`, 12 independent instances and 50 dither draws per instance at each mismatch level. The horizontal axis is the bound on the original client-to-auxiliary block distance divided by the block norm. The curves are predictions. Markers show the pooled WZ aggregation MSE divided by the pooled direct aggregation MSE (`ratio_of_mses` in the summary). A value below one favours WZ. At a relative mismatch of 0.75 the measured ratios are 0.938 for Eisenstein and 1.434 for Gaussian.
