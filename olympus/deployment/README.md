# Per-flow deployment

This service starts a worker process for each discovered TCP socket. Each worker
loads its policy, owns its recurrent state and controls its flow. Build the
patched kernel and listener using the [build guide](../../BUILD.md), then supply
a trusted checkpoint and its resolved training configuration.

```bash
sudo -E ./venv_training/bin/python -m olympus.deployment.run \
  --config /path/to/config.resolved.yaml --checkpoint /path/to/model.pt
```

Run one deployment service at a time. The listener selects sockets by the
configured congestion-control name, which can be overridden with `--cc-name`.
Orca deployment uses a timed CUBIC warmup. Its training worker can also hand
over on the first loss, so account for that difference when comparing runs.

To generate traffic, use an iperf3 server you are authorized to test.

```bash
./venv_training/bin/python -m olympus.deployment.public_iperf \
  --server SERVER --port 5201 --flows 4 --duration 40 --cc astraea \
  --output results/public_4flow
```

For staggered flows across several endpoints, see
`python -m olympus.deployment.public_iperf_pool --help`.

To support a new algorithm, expose `build_policy(ckpt, agent_cfg=None,
training_cfg=None, device='cpu', deterministic=True)` from its model. The
returned policy provides `act(state)` and `reset()`. See
[policy.py](../common/policy.py) and the deployment tests for the contract.
For shared inference or online SAC training, see [batch deployment](../deployment_batch/README.md)
and [continual deployment](../deployment_crl/README.md).
