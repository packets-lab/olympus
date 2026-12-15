# Reproducing an Olympus experiment

Run commands from the repository root. Begin with the [CPU checks](README.md#try-olympus-on-a-cpu).
For experiments, use the [build instructions](BUILD.md) for your backend.
Mininet, the TCP listeners and cleanup scripts share host resources. Use a
dedicated machine and run one training, evaluation or deployment job at a time.

## Training presets

| YAML under `olympus/configs/training/` | Learner | Collection | Episode budget |
| --- | --- | --- | ---: |
| [config.yaml](olympus/configs/training/config.yaml) | MA-Dreamer | Mininet, multiple flows and RTTs | 5,000 |
| [astraea_recreation.yaml](olympus/configs/training/paper_models/astraea_recreation.yaml) | MA-TD3 | Mininet | 1,000 |
| [orca_recreation.yaml](olympus/configs/training/paper_models/orca_recreation.yaml) | Orca | Mininet | 1,000 |
| [orca_raynet.yaml](olympus/configs/training/other/orca_raynet.yaml) | Orca | RayNet | 1,000 |
| [dreamer_simulation.yaml](olympus/configs/training/other/dreamer_simulation.yaml) | DreamerV3 | RayNet | 1,000 |
| [dreamer.yaml](olympus/configs/training/paper_models/dreamer.yaml) | DreamerV3 | RayNet warmup, then Mininet with mixed replay | 1,000 |
| [unify.yaml](olympus/configs/training/other/unify.yaml) | DreamerV3 | Mixed collection | 4,000 |
| [unify_testing.yaml](olympus/configs/training/other/unify_testing.yaml) | DreamerV3 | Mixed collection | 4,000 |
| [continual_sac.yaml](olympus/configs/training/paper_models/continual_sac.yaml) | SAC | Mininet | 500 |
| [continual_learning_champion.yaml](olympus/configs/training/other/continual_learning_champion.yaml) | SAC | Mininet with a held-out deployment regime | 400 |

The [training inventory](olympus/configs/training/README.md) distinguishes the
uploaded IFIP comparison from additional Olympus presets.

These are training budgets in the supplied YAML files. A published checkpoint
may be an intermediate snapshot or come from a different training run.
For that checkpoint, use the resolved configuration shipped alongside it.

## Simulation

Build the optional simulator from a Git clone. Use a regular user for the
RayNet-only run. For a short integration check, limit it to one episode.

```bash
./build.sh --with-sim sim
./venv_training/bin/python olympus/train.py --config olympus/configs/training/other/orca_raynet.yaml --episodes 1
```

Remove `--episodes 1` for the preset budget. A single episode exercises
collection and may end before the replay buffer is large enough for updates.

## Mininet

On a prepared host with the kernel modules loaded, check the build and
run a single MA-Dreamer episode.

```bash
./build.sh verify
sudo -E ./venv_training/bin/python olympus/train.py --config olympus/configs/training/config.yaml --episodes 1
```

Inspect the build report for missing requirements before launching training.
For a complete run, omit the episode override. The default uses 20 parallel
slots. Adjust `orchestrator.n_parallel` in a copy of the YAML for a smaller
machine. Mixed presets also specify parallelism per collection group.
Record any changes. Use `--verbose` for raw child output.

## Run outputs

Training prints a run directory under `outputs.root`. A new run usually has
the following structure.

```text
<run>/
  checkpoints/          rolling weights and configured snapshots
  telemetry/            config.resolved.yaml and learner metrics
  episodes/             per-flow traces
  plots/                one PDF per training episode
```

The dashboard log is in `olympus/logs/`. Keep `outputs.plot_episodes` enabled
and `outputs.plot_every_n` at 1. To resume from trusted weights, set
`algorithms.<algorithm>.training.resume_from` to the checkpoint path in a
copy of the training configuration. Check the state and action metadata.
Replay persistence depends on the learner and its configuration.

## Evaluate a checkpoint

For a Mininet checkpoint with a single training backend, set `RUN` to its
run directory. This example uses the MA-Dreamer entry in the shared
[benchmark registry](olympus/configs/benchmarks/config.yaml).

```bash
RUN=olympus/models/ma_dreamer_general
./venv_training/bin/python tools/weights.py ma_dreamer_general --check
sudo -E ./venv_training/bin/python olympus/eval.py \
  --checkpoint "$RUN/checkpoints/ma_dreamer_cwnd_model.pt" \
  --episodes 1 --n-parallel 1 --output-root results/evaluation
```

To use a newly trained model, change `RUN` and omit the registry check.
For mixed training, use the [manifest runner](benchmarks/scenarios/README.md)
to select each evaluation backend separately. Its standard and debug matrices
are checked by `make smoke`.

## Compare controllers

Use [the benchmark guide](benchmarks/README.md) to choose a profile.
For example, compare CUBIC and standard MA-Dreamer in the two-flow join
experiment after installing the matching weights. The last command starts traffic.

```bash
./venv_training/bin/python -m benchmarks --list
./venv_training/bin/python -m benchmarks --profile emulation --dry-run \
  --experiment fairness --approach cubic --approach ma_dreamer_general
sudo -E ./venv_training/bin/python -m benchmarks --profile emulation \
  --experiment fairness --approach cubic --approach ma_dreamer_general
```

## Training diagnostics

Use `--max-steps N` with standard MA-Dreamer to stop after N learner updates.
Set `algorithms.ma_dreamer.training.snapshot_every` to a positive step interval
to keep step snapshots. To evaluate them during Mininet training, set
`mini_benchmark.every_steps` to a multiple of that interval. For episode-based
evaluation use `mini_benchmark.every_episodes` alone. These comparisons require
the released Astraea baseline, CUBIC and BBRv3.

The [prediction diagnostics](olympus/algorithms/ma_dreamer/README.md#prediction-diagnostics)
use replay sequences. For offline forecasts on later episodes, retain the
per-flow CSVs, matching resolved configuration and timestamped checkpoints.

```bash
./venv_training/bin/python -m olympus.world_model_eval --list
./venv_training/bin/python -m olympus.world_model_eval --help
```

## Record the run

Capture the release revision, kernel build, Python packages and iperf3 version
on the host that performs the measurement. Record the selected YAML files,
seed, model hashes, command line, hardware and parallelism with the output.

```bash
git rev-parse HEAD
uname -r
./venv_training/bin/python -m pip freeze
iperf3 --version
```

Scheduling, network timing and stochastic training can affect a rerun.
Compare distributions over repeated trials and preserve failed trial logs.
