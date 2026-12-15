# Published data inventory

This directory bundles the available numeric data, run metadata and PDF
figures from the Olympusv2 upload and working tree. [manifest.csv](manifest.csv)
records the source and SHA-256 hashes. Source CSVs and PDFs are copied byte
for byte. The recovered benchmark CSVs are generated from PDF vectors.
Resolved configurations and run metadata have the original machine-specific
project path replaced with `${OLYMPUS_SOURCE_ROOT}`. The manifest records both
the source and sanitized hashes. These sanitized paths are for documentation;
set paths for your machine before using a configuration.

## Training metrics

`training/` preserves the uploaded model-run layout. It includes the available
`config.resolved.yaml` and `run_meta.json` files. Each `learner_metrics.csv`
is the learner log from one run. It contains optimization and training metrics,
not the transition replay used to train a model. The `reps/` files include the
DreamerV3, Orca recreation and Astraea recreation runs listed in the uploaded
comparison. `sac_crl/` contains the continual SAC service log. Additional
uploaded simulation and SAC runs retain their run IDs. Their original source
paths are recorded in the manifest. A run's inclusion does not establish that it appears in a
paper figure.

## Original figures

`source_figures/` contains the seven available episode-return PDFs, two
benchmark figure PDFs and two environment-return PDFs from the upload. These
are the original outputs and can be inspected alongside the data. They do not
contain the missing source CSVs as embedded files.

[benchmark_pdfs/](benchmark_pdfs/) contains 1,333 original benchmark PDFs
from the working Olympusv2 tree. The inter-RTT and intra-RTT folders each
contain 551 PDFs, and efficiency contains 231. Their original per-approach
and per-run paths are preserved. Only PDF files were copied from those
benchmark directories.

## Benchmark data

[benchmarks/](benchmarks/README.md) contains approximate inter-RTT, intra-RTT
and efficiency aggregates recovered from the original vector figures, plus
the existing `astraea_sim_points.csv` aggregate-points file from
the working Olympusv2 tree. Its rows contain the values, uncertainties and
sample counts recorded in that file. It covers only the simulation-trained
Astraea recreation and is not a replacement for the full benchmark dataset.

The uploaded paper-figure script reads `intra/data/summary.csv`,
`inter/data/summary.csv` and `efficiency/data/metrics.csv`. Those input files
were not found in either the uploaded benchmark directory or the working
benchmark data directories. Episode-return CSVs and per-trial benchmark CSVs
were also absent from the upload. Consequently this bundle does not include the original trial measurements or
the source CSVs for episode-return plots. Values in `benchmarks/recovered/`
are explicitly labeled approximations extracted from the PDFs.

Checkpoint weights, replay buffers and PNG files are not included. See
[weights](../WEIGHTS.md) for the separately distributed models.
