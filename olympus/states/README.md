# State plugins

A state plugin converts one flow's raw measurements into the observation used
by a policy. Choose it with `runtime.state` in the training YAML. Shared
plugins live here; an algorithm can also provide its own `states` package.

Start with [astraea.py](astraea.py) or [dreamer.py](dreamer.py). A plugin
exposes `STATE_DIM`, `STATE_FEATURES`, `STATE_FEATURE_VERSION` and
`normalize_state(info)`. Include bounds and a reset function when the model or
plugin needs them. Feature metadata travels with checkpoints, so change the
version when the observation contract changes.

Test the output shape, finite values, reset behavior and checkpoint loading.
See [state_plugins.py](../common/state_plugins.py) for how modules are selected.
