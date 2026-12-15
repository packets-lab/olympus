# IFIP 2026 RTT fairness benchmarks

This directory adapts the inter-RTT, intra-RTT and efficiency experiments from [*An Experimental Study of
Congestion Control in LEO Satellite Networks*](https://dl.ifip.org/db/conf/networking/networking2026/1571261512.pdf)
(Mihai Mazilu et al.). The reference profile shares the sweep trial engine
and uses a distinct `config_reference.yaml` and `data_reference/` in each
experiment directory.

**Both flows always run the same protocol**, as in the paper. For Olympus
model approaches every flow gets its own listener + worker loading the same
checkpoint deterministically (`unique_cports` gives each flow its own client
port, so each listener attaches to exactly one flow). A trial fails loudly if
an RL worker did not attach to every flow, so a flow can never silently fall
back to the kernel CC.

## Reproduced setup

Both suites use a 100 Mbps dumbbell with a TBF bottleneck and drop-tail FIFO
queue, two flows, five repetitions, one-second receiver goodput samples, and
the paper's minimum/maximum goodput ratio. Flow 1 starts at 0 s, flow 2 joins
at 50 s, both stop at 200 s, and scoring pools the final 100 s. At run start the
driver temporarily raises `tcp_rmem`/`tcp_wmem` with the authors' 22x headroom
multiplier and disables NIC offloads (restored on exit).

- **inter** fixes flow 1 at 20 ms, sweeps flow 2 over 20–200 ms, and sizes the
  queue to 1x the joining flow's BDP.
- **intra** sweeps both flows together at a 1x BDP queue. It also records a
  per-cell delay ratio (SRTT / reference RTT) in the CSV.
- **efficiency** reproduces the mininettestbed figure-9 setup: four
  same-protocol flows staggered 25 s apart (each 125 s) at 10/100 ms RTT on
  the FIFO (drop-tail) bottleneck with a 1x BDP queue. Each run records
  normalized throughput (aggregate goodput / BW), normalized delay (pooled
  SRTT / RTT over each flow's 100 s window), and the retransmission rate. The
  figure is the scatter of normalized throughput vs normalized delay
  (x inverted) with per-run confidence ellipses:
  `efficiency_scatter_qmult1.pdf`.

## Run

```bash
python -m benchmarks --profile reference --approach cubic --dry-run
sudo -E ./venv_training/bin/python -m benchmarks --profile reference --experiment inter-rtt --approach orca-olympus
```

Each suite writes summary CSVs and figures under its `data_reference/`.
After running all three suites, use the combined figure script.

The three-panel PDF is written to `benchmarks/paper_figure.pdf`.

```bash
./venv_training/bin/python -m benchmarks.paper_figure
```

## Styling

Figures use SciencePlots (`pip install scienceplots`) with LaTeX text, matching
the paper's `core/plotting.py` palette. Each approach in `config.yaml` may set
`protocol: <name>` to adopt the exact paper colour/marker (cubic, orca, bbr3,
sage, astraea, …), or override `color`/`marker` directly; the legend uses
`plot_label`.

## External runtimes

The Astraea paper baseline requires the patched `astraea` kernel CC plus the
local `astraea_listener`. The original Orca baseline requires a built Orca
checkout containing `sender.sh`, `receiver.sh`, and
`rl-module/{orca-server-mahimahi,clientThr}`. Set `ORCA_INSTALL_DIR` or add an
`orca.install_dir` override in the suite's `config.yaml` if it is not installed
at `~/mininettestbed/CC/Orca`.
