# Training configurations

The `paper/` folder contains the DreamerV3 and Orca presets corresponding to
the Olympus-trained controllers in the uploaded IFIP 2026 comparison. The
comparison also used the original Orca implementation as an external baseline.
Astraea is excluded from this grouping following the release instructions.

The upload identifies these snapshots in its benchmark registry.

| Controller | Checkpoint relative to the repository root |
| --- | --- |
| DreamerV3 | `olympus/models/reps/dreamer_v3_20260724-233950/checkpoints/dreamer_v3_1000_cwnd_model.pt` |
| Orca | `olympus/models/reps/orca_20260720-213851/checkpoints/orca_400_cwnd_model.pt` |

The upload contains both files and their resolved configurations. The files
are not included in the publication Git history. Their Figshare location is
pending. Install each checkpoint with its matching `telemetry/config.resolved.yaml`
from the same run. The presets in `paper/` are starting points for new training
runs and do not replace the original resolved configurations.

The root `config.yaml` selects standard MA-Dreamer. It is retained as an
optional Olympus capability at the user's request. The uploaded comparison does
not establish that it appears in the INFOCOM paper. The `other/` folder contains
additional training presets for the retained algorithms and backends.
