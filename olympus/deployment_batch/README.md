# Batched deployment

The batched service shares a policy in one inference server while retaining a
worker and recurrent state for each TCP flow. Requests arriving within
`max_wait_us` are combined up to `max_batch_size`. Supported algorithms are
TD3, MBPO-TD3, DreamerV3 and MA-Dreamer. MA-Dreamer inference uses the local
world model and actor.

Build the patched kernel and listener using the [build guide](../../BUILD.md).
Copy [config.example.yaml](../../configs/deployment/batch/config.example.yaml), set a trusted checkpoint and
matching configuration, then start the service on a dedicated host.

```bash
sudo -E ./venv_training/bin/python -m olympus.deployment_batch.run \
  --config /path/to/config.resolved.yaml --checkpoint /path/to/model.pt
```

Use `--max-batch-size 1` to compare singleton inference. Only one deployment
service can hold the shared service lock at a time.

The separate [iperf traffic command](../deployment/README.md) can exercise the
service. Both use `/tmp/olympus-deployment-traces` by default. Pass the same
`--trace-dir` to each to change it. The traffic command replaces its output
directory unless `--keep-history` is set. It saves traces and `flows.pdf`.
