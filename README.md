# Olympus

Olympus trains and evaluates learned TCP congestion controllers. It connects a
learner to per-flow workers running in Mininet or the RayNet simulator. Workers
read network measurements and apply congestion-window actions. The learner
updates the policy from their experience.

The repository includes training, benchmarks, deployment services and application
workloads. Trained checkpoints will be available separately through Figshare.
See [weights](WEIGHTS.md) for the expected files.

## Get started

On Linux x86-64, install Python 3.8 with development headers, venv support,
Make and a C compiler. Run the following from the repository root.

```bash
python3.8 -m venv venv_training
. venv_training/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.4.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -r olympus/requirements.txt .
make smoke
```

The smoke test uses synthetic data. It needs no checkpoint, GPU, root access,
patched kernel or simulator build. Run `make check` for the full unit suite
and benchmark dry runs.

## Find your next step

| Goal | Guide |
| --- | --- |
| Find training, environment, benchmark or deployment settings | [Configuration files](olympus/configs/README.md) |
| Build Mininet, the kernel interface or RayNet | [Build guide](BUILD.md) |
| Train or evaluate a controller | [Experiment guide](QUICKSTART.md) |
| Install checkpoints | [Weights](WEIGHTS.md) |
| Inspect the available plot and training data | [Published data](data_published/README.md) |
| Compare controllers | [Benchmarks](benchmarks/README.md) |
| Deploy a policy | [Per-flow](olympus/deployment/README.md), [batch](olympus/deployment_batch/README.md), or [continual SAC](olympus/deployment_crl/README.md) |
| Measure application performance | [File transfers](workloads/file_transfer/README.md) or [Jellyfin](workloads/jellyfin/README.md) |
| Extend Olympus | [Algorithms](olympus/algorithms/README.md) and [environments](olympus/environments/README.md) |

## How it fits together

The training YAML selects an algorithm, state, reward, action and environment.
The orchestrator starts the learner and workers. Workers collect transitions
for the learner and receive updated policy parameters. Runs save checkpoints,
resolved configuration, telemetry and episode PDFs.

The default [MA-Dreamer preset](olympus/configs/training/config.yaml) uses the Astraea TCP
observation and action with the SAGE reward. The local model and shared actor
run per flow. A global world model supports training. Use a checkpoint trained
with the matching configuration.

Keep the resolved configuration, software versions, seed, checkpoint hash,
traces and benchmark CSVs with each result. [Sources and dependencies](SOURCES.md)
describes the source and external dependencies.
