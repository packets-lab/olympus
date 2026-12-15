# Olympus benchmarks

Run every experiment from the repository root with `python -m benchmarks`.
All profiles read [config.yaml](config.yaml). The `approaches` list defines each
controller once. The `profiles` section selects the defaults.

```bash
python -m benchmarks --list
python -m benchmarks --experiment inter-rtt --approach cubic --dry-run
```

## Choose a profile

| Profile | Experiments | Main use |
| --- | ---: | --- |
| `sweep` (default) | 11 | Compare controllers across RTTs, flow counts, bandwidth changes and loss |
| [`emulation`](emulation/README.md) | 5 | Study flow joins, convergence and responses to changing links in Mininet |
| [`scenarios`](scenarios/README.md) | 5 | Evaluate Olympus checkpoints on Mininet or RayNet from scenario manifests |
| [`reference`](REFERENCE.md) | 3 | Use the earlier IFIP inter-RTT, intra-RTT and efficiency settings |

Repeat `--approach` to select controllers and `--experiment` to select experiments.
Omitting the experiment runs the entire selected profile. `--dry-run` checks
the plan without launching traffic. `make dry-run` checks all four profiles
without trained weights. Use `-v` for detailed output.

## Run a comparison

First [build the selected backend](../BUILD.md) and
[install the weights](../WEIGHTS.md). Use a dedicated test host for Mininet.
Avoid concurrent training or benchmark jobs. The following command runs a
single experiment with two controllers.

```bash
sudo -E ./venv_training/bin/python -m benchmarks --profile sweep \
  --experiment intra-rtt --approach ma_dreamer_general --approach astraea
```

The sweep uses sampled actions by default. Pass `--deterministic` for mean
actions. The two modes use separate output folders. Check the kernel version
before labeling BBR results. The pinned kernel registers BBRv3 as `bbr`.

## Experiment files

- [Inter-RTT](inter/) varies propagation delay across flows. [Intra-RTT](intra/)
  uses equal propagation delays. Subdirectories contain staggered joins.
- [Efficiency](efficiency/) measures throughput, delay and retransmissions.
- [Responsiveness](responsiveness/) and [loss](responsiveness_loss/) compare
  matched changing links. [Bandwidth](bandwidth/) varies capacity.
- `config.yaml` sets deterministic sweep parameters, `config_stochastic.yaml`
  sets sampled actions, and `config_reference.yaml` defines the reference profile.
  Each file specifies its own output root. Scenario manifests use
  `defaults.output_root`.

Logs go to `benchmarks/logs/`. Keep a unique `data_folder` for each checkpoint
so that resumed runs cannot mix controllers. Retain the CSV summaries, raw
traces, resolved configuration and PDF figures with the run. The
[plot driver](plot_all.py) regenerates sweep figures from existing data.
