# Environment backends

A backend turns a scenario into flows for Olympus workers. The configuration's
`environment.type` selects a package under this directory. Each package exports
`ENV_CLASS` from `env.py` and implements the [NetworkEnv](base.py) lifecycle.

| Method | Responsibility |
| --- | --- |
| `start()` | Create resources |
| `setup_environment(link_schedule)` | Configure the link and its schedule |
| `start_episode(...)` | Launch flows and return immediately |
| `wait()` | Wait for completion |
| `stop()` | Release resources |

[Mininet](mininet/env.py) runs kernel TCP flows and replays link changes.
[RayNet](raynet/env.py) passes the schedule to the simulator. The same
`episode_start` anchors worker measurements and scheduled changes.

## Add a backend

Copy the [_template](_template/env.py) directory, implement the five methods,
and export your class as `ENV_CLASS`. The template documents constructor
arguments and optional live link changes. Add scenarios and tests, then select
the new package through `environment.type`.

Keep flow identity consistent. In emulation, the flow's `cport` is the iperf3
client source port used by the listener. In simulation it is an identity label
used by the backend's attachment mechanism. Parallel emulation slots also need
isolated resources and ports. See [base.py](base.py) for the full contract.
