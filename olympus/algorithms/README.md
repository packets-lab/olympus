# Algorithms

An algorithm package contains a model, learner and worker. The model defines
networks and policy construction. The learner updates parameters and saves
checkpoints. Workers control individual flows and send transitions to the learner.
Select the package with `runtime.algorithm` in a training YAML.

Olympus includes TD3, MBPO-TD3, SAC, recurrent PPO, DreamerV3, MA-Dreamer,
Orca and MA-TD3. See [MA-Dreamer](ma_dreamer/README.md) for its local and
global models, and the [architecture reference](REFERENCE.md) for the full
learner and worker contracts.

## Add an algorithm

1. Copy [template_single_agent](template_single_agent/) or
   [template_multi_agent](template_multi_agent/) to a new package in this directory.
2. Implement the model, learner and worker. Keep `MULTI_AGENT` in `__init__.py`
   consistent with the rollout type.
3. Add a configuration selecting your package and its
   [state](../states/README.md), [reward](../rewards/README.md),
   [action](../actions/README.md) and [environment](../environments/README.md).
4. Add tests for your model, training update, checkpoint and worker. Run
   `make check` from the repository root.

For per-flow deployment, the model must provide `build_policy`. Its interface
is described in the [deployment guide](../deployment/README.md).
