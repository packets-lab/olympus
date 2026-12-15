# Mininet experiments

These experiments compare the controllers in the shared [registry](../../olympus/configs/benchmarks/config.yaml).
Each experiment has a config under [olympus/configs/benchmarks/emulation](../../olympus/configs/benchmarks/emulation). Results go under its `data/` directory.

- `responsiveness` changes bandwidth and RTT for one flow.
- `responsive_fairness` adds flows while the link changes.
- `fairness` measures a two-flow join.
- `inter_rtt_fairness` measures a join with unequal RTTs.
- `convergence_4flow` measures four staggered joins.

Check a plan, then run it on a dedicated Mininet host.

```bash
python -m benchmarks --profile emulation --experiment fairness --approach cubic --dry-run
sudo -E ./venv_training/bin/python -m benchmarks --profile emulation --experiment fairness --approach cubic
```

See the [benchmark guide](../README.md) for controller selection and other profiles.
