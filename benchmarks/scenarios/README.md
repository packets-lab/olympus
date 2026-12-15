# Checkpoint scenarios

Each experiment combines a `scenario.yaml` network trace with a `config.yaml`
matrix of Olympus checkpoints and backends. Checkpoint names come from the
[configuration directory](../../olympus/configs/benchmarks/scenarios) and shared [controller registry](../../olympus/configs/benchmarks/config.yaml).

```bash
python -m benchmarks --profile scenarios --experiment fairness --debug --dry-run
```

`--debug` applies the shorter `debug.yaml` settings. The dry run validates the
expanded scenarios without loading weights. To run an experiment, install the
[checkpoints](../../WEIGHTS.md), build the selected backend, and omit `--dry-run`.
Mininet requires root. RayNet can run as a normal user. Use `--approach` to
select checkpoints instead of the matrix defaults.

The runner calls `olympus/eval.py`. Each experiment contains its own `plot.py`
and output settings. Kernel and external controllers are available in the
[emulation profile](../emulation/README.md).
