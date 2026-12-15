# Published data inventory

This directory bundles the available numeric data from the Olympusv2 upload
and the working tree. [manifest.csv](manifest.csv) records the source, row
count and SHA-256 hash of each file. The files are copied byte for byte.

## Training metrics

`training/` preserves the uploaded model-run layout. Each `learner_metrics.csv`
is the learner log from one run. It contains optimization and training metrics,
not the transition replay used to train a model. The `reps/` files include the
DreamerV3, Orca recreation and Astraea recreation runs listed in the uploaded
comparison. `sac_crl/` contains the continual SAC service log. Additional
uploaded simulation and SAC runs are kept under their original names so their
provenance is clear. A run's inclusion does not establish that it appears in a
paper figure.

## Benchmark data

`benchmarks/astraea_sim_points.csv` is an existing aggregate-points file from
the working Olympusv2 tree. Its rows contain the values, uncertainties and
sample counts recorded in that file. It covers only the simulation-trained
Astraea recreation and is not a replacement for the full benchmark dataset.

The uploaded paper-figure script reads `intra/data/summary.csv`,
`inter/data/summary.csv` and `efficiency/data/metrics.csv`. Those input files
were not found in either the uploaded benchmark directory or the working
benchmark data directories. Episode-return CSVs and per-trial benchmark CSVs
were also absent from the upload. Consequently this bundle cannot reproduce
the complete comparison figures or episode-return plots. No values were
inferred from the PDFs.

Checkpoint weights, replay buffers, PDFs, images and resolved configurations
are not included. The upload's resolved configurations contain machine-specific
paths. See [weights](../WEIGHTS.md) for the separately distributed models.
