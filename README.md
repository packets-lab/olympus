# Olympus

**A framework for training and evaluating learned TCP congestion controllers**

Olympus connects reinforcement learning policies to Linux TCP flows in Mininet
and to simulated flows in RayNet. A worker reads one flow's measurements,
constructs its observation and selects a congestion window. A learner trains
on the resulting transitions and distributes updated parameters to the workers.

This repository packages Olympus for IEEE INFOCOM 2027. It includes the simulator and emulation interfaces, training presets,
benchmark definitions, deployment services and application workloads.
[Trained weights](WEIGHTS.md) are distributed separately.

## Try Olympus on a CPU

From the repository root on Linux x86-64, use Python 3.8 with development
headers, venv support, Make and a C compiler. This reproduces the training
stack in an isolated environment. The Python Mininet package is needed for
imports. The tests use synthetic observations and temporary files.

```bash
python3.8 -m venv venv_training
. venv_training/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.4.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -r olympus/requirements.txt .
make smoke
```

A successful smoke test ends with `OK`. It runs two small MA-Dreamer updates,
checks finite parameters, exercises the RayNet adapter with a test client,
resolves the training and evaluation configurations, and renders a PDF from
synthetic measurements. No trained weights, GPU, root privileges, simulator
build or custom kernel are needed.

```bash
make check
```

This runs the unit suite and validates all 24 benchmark plans without sending
traffic. To use an existing environment, set `PYTHON` on the Make command line.

## Run benchmarks

All benchmark profiles use [one runner](benchmarks/README.md) and
[one controller registry](benchmarks/config.yaml). List the experiments and
check a single plan before running on a dedicated test host.

```bash
python -m benchmarks --list
python -m benchmarks --experiment inter-rtt --approach cubic --dry-run
```

## Default controller

[Standard MA-Dreamer](olympus/algorithms/ma_dreamer/README.md) trains one
global world model on the concatenated flow observations and membership mask.
The [default preset](olympus/config.yaml) selects Astraea's ten TCP features,
Astraea's relative congestion-window action, and the SAGE reward. Each worker
runs the local model and shared policy. The global model is used during training.
This preset requires a checkpoint trained with the same plugins and settings.

## Choose an experiment

| Goal | Start here | What you need |
| --- | --- | --- |
| Train an agent in simulation | [RayNet setup](BUILD.md#sim-optional) and [simulation recipe](QUICKSTART.md#simulation) | Git submodules, OMNeT++, INET and a Python 3.12 simulator environment |
| Control real TCP flows in emulation | [Build guide](BUILD.md) and [training recipe](QUICKSTART.md#mininet) | Dedicated Linux host, patched TCP stack, Mininet, iperf3 and root |
| Evaluate a checkpoint | [Weights and configuration](WEIGHTS.md) and [evaluation](QUICKSTART.md#evaluate-a-checkpoint) | A matching model and configuration, plus the selected backend |
| Compare controllers | [Benchmark guide](QUICKSTART.md#compare-controllers) | The selected baselines, network backend and any required weights |
| Deploy on a test host | [Per-flow](olympus/deployment/README.md), [batched](olympus/deployment_batch/README.md) or [continual](olympus/deployment_crl/README.md) | Patched kernel, listener, compatible model and controlled traffic |
| Measure application performance | [File transfers](workloads/file_transfer/README.md) and [Jellyfin playback](workloads/jellyfin/README.md) | Your own endpoints and separate workload dependencies |

## How Olympus fits together

```text
training YAML ──► orchestrator ──► Mininet + socket bridge  or  RayNet
                       │                       │
                       │                per-flow workers
                       │                │              ▲
                       ▼                ▼              │
                    learner ◄──── transitions     policy weights
                       │                               ▲
                       ├───────────────────────────────┘
                       └──► checkpoints, telemetry and episode PDFs
```

The [algorithm packages](olympus/algorithms/README.md) implement TD3, MBPO-TD3,
SAC, recurrent PPO, DreamerV3, MA-Dreamer, Orca and MA-TD3. The last two
include Olympus implementations of Orca and Astraea. The released TensorFlow
Astraea runtime is [separate](astraea/). The configuration selects the
[state](olympus/states/), [reward](olympus/rewards/), [action](olympus/actions/)
and [network environment](olympus/environments/README.md). See the
[architecture diagrams](olympus/docs/README.md) for details.

For a reproducible run, retain the configuration, software versions, seed,
checkpoint hash, episode traces and benchmark CSVs. The [reproduction guide](QUICKSTART.md)
explains where Olympus writes these files. See [provenance](PROVENANCE.md)
for the source snapshot, external dependencies and distribution scope.
