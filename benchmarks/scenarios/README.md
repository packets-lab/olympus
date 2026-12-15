# Checkpoint scenarios

Each experiment pairs a `scenario.yaml` network trace with a `config.yaml`
matrix of checkpoints and backends. The matrix accepts Olympus model keys
from the [controller registry](../config.yaml). Use `--approach` to override
the selected checkpoints. Kernel and external runtime baselines use the
[emulation profile](../emulation/README.md).

```bash
python -m benchmarks --profile scenarios --experiment fairness --debug --dry-run
```

`--debug` applies the shorter settings in `debug.yaml`. The dry run validates
the expanded scenarios without loading weights. For a live run, first
[install the checkpoints](../../WEIGHTS.md), build the selected backends and
omit `--dry-run`. Mininet requires root. RayNet can run as a normal user.

The runner invokes `olympus/eval.py` and plots the exported state and reward
metrics. Each experiment has its own `plot.py` and output location.
