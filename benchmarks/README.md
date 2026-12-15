# Benchmarks

All experiments use one command and the shared controller [registry](../olympus/configs/benchmarks/config.yaml).
From the repository root, list the profiles and check a plan.

```bash
python -m benchmarks --list
python -m benchmarks --experiment inter-rtt --approach cubic --dry-run
```

| Profile | Experiments | Purpose |
| --- | ---: | --- |
| `sweep` | 11 | Compare RTTs, flow counts, bandwidth changes and loss |
| [`emulation`](emulation/README.md) | 5 | Study joins, convergence and changing links in Mininet |
| [`scenarios`](scenarios/README.md) | 5 | Evaluate checkpoints on Mininet or RayNet |
| [`reference`](REFERENCE.md) | 3 | Run the earlier IFIP RTT and efficiency settings |

`sweep` is the default. Select a profile with `--profile`, repeat `--experiment`
to select experiments, and repeat `--approach` to select controllers. Omit an
experiment to run the full profile. `--dry-run` validates the plan without
starting traffic. `make dry-run` checks all profiles without weights.

For a live comparison, [build the backend](../BUILD.md),
[install the weights](../WEIGHTS.md), and use a dedicated test host.

```bash
sudo -E ./venv_training/bin/python -m benchmarks --profile sweep \
  --experiment intra-rtt --approach ma_dreamer_general --approach astraea
```

The sweep samples actions by default. Use `--deterministic` for mean actions.
Each mode has a separate output folder. The pinned kernel registers BBRv3 as
`bbr`; check the running kernel before labeling results.

Configurations are grouped under [olympus/configs/benchmarks](../olympus/configs/benchmarks). Experiment folders contain the code and plots. `config.yaml` sets
deterministic sweep parameters, `config_stochastic.yaml` sets sampled actions,
and `config_reference.yaml` selects reference settings where available. Each
config sets its output root. Logs go to `benchmarks/logs/`.

Use a distinct `data_folder` for each checkpoint. Keep the raw traces, CSVs,
resolved configuration and PDF figures together. The [plot driver](plot_all.py)
regenerates sweep figures from saved results.
