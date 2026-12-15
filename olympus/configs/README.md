# Configuration files

This directory contains the project YAML files, grouped by use.

- `training/` contains the training presets. `training/config.yaml` is the default.
- `environments/` contains Mininet and RayNet scenarios.
- `benchmarks/` contains the controller registry and experiment configurations.
- `deployment/` contains example configurations for each deployment service.

Run commands from the repository root. For example, check the default preset
and list benchmark experiments with the training environment active.

```bash
python olympus/train.py --config olympus/configs/training/config.yaml --help
python -m benchmarks --list
```

Benchmark output paths point back to their experiment directories. Resolved run
configurations are generated alongside checkpoints in each run's telemetry
directory. GitHub Actions keeps its workflow YAML under `.github/workflows/`.
