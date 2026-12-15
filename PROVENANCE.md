# Source and dependencies

This package combines the Olympus snapshot of 27 July 2026
(`6a633eaaba8b81b7a43b1686b89be043577e62ab`) with selected framework updates
from the development workspace on 15 December 2026. The initial commit of
this repository records the combined source. It includes the standard
MA-Dreamer learner, replay and training updates, prediction diagnostics,
additional Mininet scenarios, deployment improvements and a unified benchmark
runner. The training preset and benchmark registry are release configurations.

The uploaded Olympusv2 benchmark registry and figures identify DreamerV3 and
Orca as Olympus-trained controllers in an IFIP 2026 comparison. The upload
does not establish the INFOCOM paper model list. See the
[training inventory](olympus/configs/training/README.md).

The Figshare record will determine which trained controllers are available.
Only the code and experiment definitions are included here. The CPU tests
check execution and consistency. They do not reproduce paper measurements.

| Component | Source or attribution |
| --- | --- |
| TCP extension and kernel changes | [Linux 6.13.7 patch and modules](kernel/README.md). The patch includes the previously omitted DeepCC implementation from the matching test kernel, with Soheil Abbasloo’s Orca attribution intact. The modules retain their authorship and license declarations. |
| Astraea | [Kernel controller](kernel/tcp-astraea). The separate [Olympus MA-TD3 implementation](olympus/algorithms/paper_models/ma_td3) documents the algorithm reference. |
| Orca | [Olympus agent](olympus/algorithms/paper_models/orca). The original external baseline uses a separate installation. |
| OMNeT++ and RayNet | [.gitmodules](.gitmodules) identifies upstream repositories. Git records the two revisions. [The builder](olympus/environments/raynet/sim/build_all.sh) records INET and extension sources. |
| IFIP benchmark methodology | [Benchmark documentation](benchmarks/REFERENCE.md) identifies the prior study and implementation details. |

The source snapshot did not include a repository-wide license. This copy
preserves existing notices and adds no new license grant. Third-party code,
model weights and externally fetched dependencies have their own terms.
