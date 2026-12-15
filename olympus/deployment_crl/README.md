# Continual SAC deployment

This service controls live flows with recurrent SAC while a central learner
updates the policy from collected transitions. Workers periodically pull new
parameters. The required configuration selects `sac`, the `continual_learning` reward and
`astraea` state. Continual learning uses sender-observed goodput, RTT and loss.

Start with a trusted SAC checkpoint and matching configuration.

```bash
sudo -E ./venv_training/bin/python -m olympus.deployment_crl.run \
  --config olympus/configs/deployment/continual/config.example.yaml \
  --checkpoint /absolute/path/to/sac_cwnd_model.pt
```

The first launch copies the checkpoint to `deployment.continual.state_dir`.
Later launches resume its rolling model and replay. Choose a new empty state
directory to start again. The directory contains `config.resolved.yaml`,
`sac_continual.pt`, `sac_replay.pkl` and `learner_metrics.csv`. SIGINT or
SIGTERM stops the listener and gives the learner time to save.

Distillation uses a frozen teacher and replay anchors to retain selected
behavior. `teacher_update_every: 0` keeps the original teacher across restarts.
`updates_per_transition` and `max_update_burst` control optimization work.
Exploration is disabled by default and can be enabled in the continual config.
The service updates the live policy directly, so evaluate it on an
instrumented research host. It has no candidate promotion gate.
