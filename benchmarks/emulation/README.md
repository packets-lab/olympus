# Multi-Agent Benchmarks

This top-level folder runs the same benchmark suites against learned models
and kernel congestion controls configured in `benchmarks/config.yaml`.
Learned approaches own a resolved training `config` and `checkpoint`; kernel
approaches only name their `kernel_cc`. Suite configs contain experiment
settings shared by both.

## Suites

- `responsiveness`: one flow under changing BW/RTT.
- `responsive_fairness`: 2/4/5/7 flows join evenly over 45 seconds,
  then share a 15-second-cadence changing link for 300 seconds.
- `fairness`: two flows, with flow 2 joining at 20 seconds.
- `inter_rtt_fairness`: the same join test with unequal RTTs.
- `convergence_4flow`: four flows joining at 0, 25, 50, and 75 seconds.

## Run a join experiment

From the repository root, first check the plan with CUBIC. Use a dedicated
Mininet host for the live run.

```bash
python -m benchmarks --profile emulation --experiment fairness --approach cubic --dry-run
sudo -E ./venv_training/bin/python -m benchmarks --profile emulation --experiment fairness --approach cubic
```

Each experiment reads its own `config.yaml` and writes under its own `data/`.
The [shared registry](../config.yaml) defines the available controllers.
See the [benchmark guide](../README.md) for the other profiles.
