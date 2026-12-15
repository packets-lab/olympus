# Action plugins

An action plugin maps a policy output to a congestion-window update. Select it
with `runtime.action` and configure its options under `actions` in the training
YAML. [astraea.py](astraea.py) and [cwnd_multiplier.py](cwnd_multiplier.py)
show the plugin interface.

Define the action name, dimensions, version and bounds, validate options, and
implement the mapping used by `apply_cwnd`. Keep training and deployment
semantics consistent. Checkpoint metadata records the action contract, so
change the version when that contract changes. Test bounds, rounding and the
forward and inverse mappings where supported.

[action_plugins.py](../common/action_plugins.py) loads and validates plugins.
