# Inter-RTT, intra-RTT and efficiency data

The uploaded Olympusv2 folder contains the published comparison PDFs but not
the original `summary.csv` and `metrics.csv` files used to draw them. This
folder contains the benchmark data available from both sources. The original
per-run and aggregate [benchmark PDFs](../benchmark_pdfs/) are stored separately
with their directory structure preserved.

- [astraea_sim_points.csv](astraea_sim_points.csv) is an existing aggregate
  file from the working Olympusv2 tree. It covers the simulation-trained
  Astraea recreation, including its recorded sample counts.
- [recovered/](recovered/) contains plotted aggregate values extracted from
  the vector PDFs. Each figure has a fairness CSV covering intra-RTT and
  inter-RTT, and an efficiency CSV covering normalized delay and throughput.

The files ending in `_approx.csv` are **approximations from the PDFs**, not
the original measurements. Fairness rows contain the plotted mean and standard
deviation. Efficiency rows contain the plotted mean coordinates. The PDF does
not retain the individual trial measurements or sample counts for these
series, so these files cannot reproduce the individual trials or confidence
ellipses. The two figures are kept separate because their Dreamer curves are
different. Their original PDFs are in [source_figures](../source_figures/benchmarks_paper/).

## How the values were recovered

[extract_benchmark_figures.py](../../tools/extract_benchmark_figures.py) reads
vector paths, error bars, marker positions and axis scales from each PDF. It
uses the figure's original legend order to identify approaches and rounds
values to six decimal places. It does not render images. Re-run it from the
repository root with the training environment active.

```bash
python tools/extract_benchmark_figures.py
```

As a check, the simulation-trained Astraea series extracted from
`paper_figure_sim.pdf` was compared with all 44 corresponding mean, standard
deviation and efficiency values in `astraea_sim_points.csv`. The largest
absolute difference was approximately 0.00000051. That comparison validates
the extraction on those points; it does not establish the accuracy of every
other series or recover data that were absent from the figures.
