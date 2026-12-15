# Paper models

This folder contains the four Olympus model implementations selected for the
paper. The names in parentheses are the values used by `runtime.algorithm`.

| Model | Package | Configuration |
| --- | --- | --- |
| Continual reinforcement learning (`sac`) | [sac](sac/) | [SAC pretraining](../../configs/training/paper_models/continual_sac.yaml) and [continual deployment](../../configs/deployment/continual/config.example.yaml) |
| DreamerV3 (`dreamer_v3`) | [dreamer_v3](dreamer_v3/) | [Training preset](../../configs/training/paper_models/dreamer.yaml) |
| Orca recreation (`orca`) | [orca](orca/) | [Training preset](../../configs/training/paper_models/orca_recreation.yaml) |
| Astraea recreation (`ma_td3`) | [ma_td3](ma_td3/) | [Training preset](../../configs/training/paper_models/astraea_recreation.yaml) |

The continual service collects live transitions and updates a SAC policy. Its
training preset initializes SAC before deployment. See the [continual deployment
guide](../../deployment_crl/README.md) for its state and replay handling.

The [training inventory](../../configs/training/README.md) lists the checkpoints
identified in the uploaded material. Trained weights are distributed separately;
the Figshare link is pending. The uploaded continual SAC checkpoint needs a
state-metadata migration as described in the training inventory. The standalone TensorFlow Astraea baseline is not
part of this folder.
