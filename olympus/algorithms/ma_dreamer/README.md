# MA-Dreamer

MA-Dreamer trains several congestion-control flows together. Each worker runs
a parameter-shared local world model and actor for its own flow. During training,
a global world model consumes the joint observations, actions and flow-presence
mask. It supports imagined trajectories shared across flows.

The learner aligns transitions by episode and step. It masks absent flows and
uses per-flow rewards and throughput fairness to form bounded credit targets.
The [default preset](../../../configs/training/config.yaml) uses Astraea observations and actions
with the SAGE reward.

From the repository root, begin with the CPU checks in the
[main guide](../../../README.md). For a real training run, follow the
[experiment guide](../../../QUICKSTART.md) and build the chosen backend.
Keep the resolved configuration with each checkpoint.

## Prediction diagnostics

Training can record world-model forecasts in the learner metrics. To inspect
available held-out runs or the evaluation options, use these commands.

```bash
python -m olympus.world_model_eval --list
python -m olympus.world_model_eval --help
```

The [technical reference](REFERENCE.md) explains the model, replay, reward,
prediction diagnostics and checkpoint metadata in detail.
