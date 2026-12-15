# Training configurations

The [paper_models](paper_models/) folder contains presets for the four selected
Olympus models. Their implementations are grouped in the [paper models](../../../olympus/algorithms/paper_models/README.md) folder.

| Model | Training preset | Implementation |
| --- | --- | --- |
| Continual reinforcement learning | [continual_sac.yaml](paper_models/continual_sac.yaml) | SAC with [continual deployment](../../deployment_crl/README.md) |
| DreamerV3 | [dreamer.yaml](paper_models/dreamer.yaml) | DreamerV3 |
| Orca recreation | [orca_recreation.yaml](paper_models/orca_recreation.yaml) | Olympus Orca |
| Astraea recreation | [astraea_recreation.yaml](paper_models/astraea_recreation.yaml) | Olympus MA-TD3 |

The SAC preset trains a starting policy. Use the separate
[continual service configuration](../deployment/continual/config.example.yaml)
to train on live transitions during deployment.

The uploaded IFIP 2026 benchmark registry identifies these snapshots.

| Controller | Checkpoint relative to the repository root |
| --- | --- |
| DreamerV3 | `olympus/models/reps/dreamer_v3_20260724-233950/checkpoints/dreamer_v3_1000_cwnd_model.pt` |
| Orca recreation | `olympus/models/reps/orca_20260720-213851/checkpoints/orca_400_cwnd_model.pt` |
| Astraea recreation | `olympus/models/reps/ma_td3_20260723-234929/checkpoints/ma_td3_450_cwnd_model.pt` |

The upload also includes `olympus/models/sac_crl/sac_crl.pt` with a resolved
continual-service configuration. That checkpoint records the `proteus` state
name, which this release does not provide. It cannot be loaded unchanged;
validate and migrate its metadata before use. The Figshare record is pending. Keep each
checkpoint with the resolved configuration from its run. Starting presets do
not replace resolved configurations.

The root `config.yaml` selects standard MA-Dreamer, retained as an optional
Olympus capability. The `other/` folder contains additional presets. The
uploaded IFIP comparison does not establish the full INFOCOM paper model list.
