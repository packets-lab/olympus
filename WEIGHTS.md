# Trained weights

**Figshare record pending.** The trained checkpoints and their resolved
configurations are separate from this Git repository. The CPU checks and
CUBIC dry run work without a download.

## Find the files for an experiment

From the repository root, list the files expected by the chosen benchmark.
Omit the approach name to list the entire [registry](olympus/configs/benchmarks/config.yaml).

```bash
./venv_training/bin/python tools/weights.py ma_dreamer_general
./venv_training/bin/python tools/weights.py astraea-olympus orca-olympus dreamer
./venv_training/bin/python tools/weights.py
```

Restore the archive relative to the repository root. Keep each Olympus
checkpoint paired with its own resolved configuration. For example, the
`ma_dreamer_general` registration expects this layout.

```text
olympus/models/ma_dreamer_general/
  checkpoints/ma_dreamer_cwnd_model.pt
  telemetry/config.resolved.yaml
```

Some registrations also refer to a versioned preset under `olympus/`.
Keep the neighboring resolved configuration for direct evaluation and for
recovering model-specific parameters. Original Orca requires an external installation as described in the [baseline guide](benchmarks/REFERENCE.md).

## Continual-learning snapshots

The intended layout for continual-learning snapshots is
`olympus/models/continual_learning/`, with `champion/` for the starting SAC
checkpoint and `continual/` for the later service checkpoint. The model
directory is Git-ignored; snapshots and their manifest are not included in
this repository. Keep each checkpoint with its resolved configuration and
replay buffer, and verify its metadata and hashes before use.

## Check a local installation

```bash
./venv_training/bin/python tools/weights.py ma_dreamer_general --check
```

The command fails on missing or empty files and prints SHA-256 digests for
the files it finds. It reads bytes without deserializing the checkpoints.
Compare these hashes against the release manifest when available. A local
digest by itself cannot establish the origin or correctness of a file.
Only load trusted model files. You can change a registry's `checkpoint`
and `config` paths to use a different local run.
