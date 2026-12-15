# Reward plugins

A reward plugin turns flow measurements into a training signal. Choose it with
`runtime.reward` in the training YAML. Use [sage.py](sage.py) for a compact
example or [astraea.py](astraea.py) for flow scheduling and link context.

Expose `make_reward_calc()`. Its calculator provides `step(info)` and may
publish `last_components` for logging. Keep units and any stateful history
explicit. Multi-agent learners can combine local rewards with team information.
Test reward values, missing measurements and episode resets before training.

The [runtime configuration helpers](../common/runtime_config.py) read the
resolved training configuration available to workers.
