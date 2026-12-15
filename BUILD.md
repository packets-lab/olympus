# Building Olympus

`./build.sh` is the only build entry point. This document explains what it
builds, the two prerequisites it cannot install for you (a patched kernel and
two Python interpreters), and how to read its output when something is missing.

```bash
./build.sh                    # every stage this machine needs
./build.sh --list             # stage table
./build.sh --help             # options and environment variables
./build.sh verify             # re-check an existing tree, build nothing
./build.sh native kernel      # only the named stages
./build.sh --with-sim         # also build the RayNet/OMNeT++ simulator
```

The script may be run as a normal user or under `sudo`. Only `apt-get` and
module signing use root; everything written into the repository is written as
the invoking user, so the tree never ends up root-owned.

## 1. The patched kernel (prerequisite)

Live learned TCP control needs a patched Linux kernel to read per-flow TCP
statistics and write the congestion window. CPU tests and RayNet simulation
can run without this patch. Use a dedicated, recoverable Linux test host.
[`kernel/patch/linux-6.13.7-sockopts-deepcc-mutant.patch`](kernel/patch)
targets [Google BBR v3, Linux 6.13.7](https://github.com/google/bbr/tree/90210de4b779d40496dee0b89081780eeddf2a60).
It needs the separate BBRv1 implementation in that tree. The patch adds the following features.

| Addition | Purpose |
| --- | --- |
| `deepcc_api` fields in `struct tcp_sock` | per-socket accumulators for unbiased RTT, throughput, sample counts, and lost bytes |
| `TCP_DEEPCC_ENABLE` (44) | turn the accumulators on for a socket; value `2` also enables DeepCC pacing |
| `TCP_DEEPCC_INFO` (46) | read the accumulated interval statistics — the observation source |
| `TCP_CWND` (43), `TCP_CWND_CLAMP` (42), `TCP_CWND_CAP` (45), `TCP_CWND_MIN` (47) | write the congestion window and its bounds from user space |
| `TCP_MUTANT_ARM` (48) | select a per-socket congestion-control arm for the `mutant` module |
| hooks in the in-tree CC modules | let `mutant` switch between kernel algorithms on a live socket |

Use a fresh directory alongside this repository. From this repository's root,
fetch the exact base commit and verify the patch before building.

```bash
patch_file="$PWD/kernel/patch/linux-6.13.7-sockopts-deepcc-mutant.patch"
mkdir ../olympus-linux && cd ../olympus-linux
git init
git fetch --depth 1 https://github.com/google/bbr.git 90210de4b779d40496dee0b89081780eeddf2a60
git checkout --detach FETCH_HEAD
git apply --check "$patch_file" && git apply "$patch_file"
test -s net/ipv4/tcp_deepcc.c
```

Start from a known working kernel configuration for this test host. Install
the kernel toolchain and build dependencies for your distribution. The
following settings enable traffic shaping and the controllers used by
`mutant`. Keep CUBIC and BBR1 built in if required by the host configuration.

```bash
cp /boot/config-"$(uname -r)" .config
scripts/config --enable TCP_CONG_ADVANCED --enable TCP_CONG_CUBIC \
  --enable TCP_CONG_BBR1 --enable NET_SCHED --enable INET_DIAG
for cc in BBR BIC WESTWOOD HTCP HSTCP HYBLA VEGAS VENO YEAH ILLINOIS CDG; do
    scripts/config --module "TCP_CONG_$cc"
done
scripts/config --module NET_SCH_NETEM --module NET_SCH_TBF --module INET_TCP_DIAG
make olddefconfig
make -j"$(nproc)"
```

After the build succeeds, review the boot configuration and retain a known
working kernel for recovery. On the test host, install the new kernel with
`sudo make modules_install install`, then reboot into it. Return to the
Olympus repository root before running the build stages below.

Verify afterwards — this is exactly what `./build.sh verify` reports as
`patched kernel headers`:

```bash
grep -q deepcc_api /lib/modules/"$(uname -r)"/build/include/linux/tcp.h && echo patched
```

The C extension compiles against a mainline kernel too (it defines the socket
option numbers itself), so a missing patch does **not** show up as a build
error. It shows up at run time as zeroed statistics and CWND writes that do
nothing. Check this first when agents look inert.

### Secure Boot

If Secure Boot is enabled, both the custom kernel and the out-of-tree modules
must be signed with an enrolled MOK. `build.sh` signs the modules when it finds
a key (default `~/.config/olympus/MOK.{key,crt}`, override with `SIGN_KEY` and
`SIGN_CERT`) and leaves them unsigned when it does not — unsigned modules are
fine on hosts with Secure Boot off, and fail at `insmod` otherwise.

## 2. Interpreters (prerequisite)

For the complete build, install the interpreters below with their venv and
development packages. For CPU tests only, use the [quickstart](README.md).
The benchmark figures use LaTeX through SciencePlots. On Debian or Ubuntu
install `texlive-latex-extra`, `texlive-fonts-recommended`, `cm-super` for TeX support. The CPU tests do not need TeX.

| Venv | Interpreter | Stack | Requirements |
| --- | --- | --- | --- |
| `venv_training` | python3.8 | PyTorch — all Olympus training, benchmarks, deployments | [`olympus/requirements.txt`](olympus/requirements.txt) |
| `astraea/venv_astraea` | python3.11 | TensorFlow — the released Astraea agent used as a baseline | [`requirements.txt`](requirements.txt) |

`build.sh` checks for both interpreters and stops with an explicit message if
one is absent; it never tries to install them, because python3.8 is not
packaged on current distributions and is normally a deadsnakes or pyenv build.
Point it elsewhere with `TRAINING_PYTHON_BIN` / `ASTRAEA_PYTHON_BIN`.

The `tcp_sockopt` extension is compiled separately into each venv, against that
venv's headers. `build.sh` wipes `build/` between the two so a stale object
tree from the other interpreter cannot be reinstalled with the wrong ABI.

## 3. What each stage does

### `system`

Checks both interpreters, then installs any missing apt packages:
`build-essential`, `ethtool`, `iperf3`, `mininet`. On a non-apt host it warns
and lists what to install by hand.

### `venvs`

Recreates `astraea/venv_astraea` and `venv_training` from scratch (pass
`--reuse-venvs` to keep the existing ones and only refresh packages), then
builds and installs `tcp_sockopt` into both.

### `native`

Three C binaries:

| Binary | Built from | Used by |
| --- | --- | --- |
| `olympus/oc_bridge` | `olympus/oc_bridge.c` (via `olympus/build_listener.sh`) | the orchestrator, once per flow — `paths.listener` in `olympus/configs/training/config.yaml` |
| `astraea_listener` | `astraea_listener.c` | the deployments and `kind: astraea` benchmark approaches |
| `oc_listener` | `oc_listener.c` | legacy option-critic entry points |

`oc_bridge` **must be compiled on the machine that runs it**. A binary built
against a different glibc fails to exec without a useful error; the episode
then runs with no agent attached while the learner waits on an empty buffer.

### `kernel`

Builds the out-of-tree congestion controls, in order — `mutant` links against
`tcp-astraea`'s exported symbols:

```text
kernel/tcp-astraea/tcp_astraea.ko    the Astraea kernel-side CC
kernel/mutant/mutant.ko              switches between kernel CCs per socket
```

Both answer to `make modules` (build only, no signing) so the script can drive
them uniformly. Load them with:

```bash
sudo bash kernel/ins_all.sh   # modprobe the in-tree CCs mutant references
sudo bash setup.sh            # insmod tcp_astraea.ko and mutant.ko
```

A missing kernel build tree or an unpatched one is a warning, not a failure:
the rest of the build still succeeds and `verify` reports the gap.

### `sim` (optional)

Use a Git clone for the simulator. The two submodule revisions are recorded
in the Git tree. Install Python 3.12 with venv support, CMake, Clang, Make,
Flex, Bison, Perl, pkg-config, and the development headers for Python, XML,
zlib and Boost. Run as your regular user. The extension setup may invoke
sudo for missing system packages.

```bash
./build.sh --with-sim sim
```

Fresh INET and extension checkouts use the revisions recorded in
`SAMPLE_REVISIONS` in the [simulator builder](olympus/environments/raynet/sim/build_all.sh).
Existing checkouts are reused. The builder applies the [RayNet patch](olympus/environments/raynet/sim/patches/raynet-local.patch)
before compiling the bindings. It selects C++17 and INET DropTailQueue,
removes unused satellite dependencies from the link step and corrects
a trailing character in DeepCC. This leaves a local diff in the submodule.


The build clones two submodules plus INET into
`olympus/environments/raynet/sim/`. It is skipped by default unless those
submodules are already checked out; force it with `--with-sim`, and skip it for
good with `--no-sim`. `olympus/environments/raynet/sim/build_all.sh` has its own
stages (`omnet`, `inet`, `ext`, `venv`, `raynet`) for re-running one piece.

### `verify`

Builds nothing. It checks each artifact the runtime resolves at run time and
prints `[ ok ]` / `[MISS]` per line, so it is also the fastest way to audit a
machine you did not build yourself.

## 4. Reading a failed verify

| Line | Cause | Fix |
| --- | --- | --- |
| `[MISS] tcp_sockopt in venv_*` | the extension did not compile — usually missing Python dev headers | install `python3.X-dev` for that interpreter, then `./build.sh venvs` |
| `[MISS] olympus/oc_bridge` | `native` stage never ran, or `cc` failed | `./build.sh native` |
| `[MISS] patched kernel headers` | running an unpatched kernel, or no headers for it | section 1; agents will read zeroed stats until fixed |
| `[MISS] tcp_astraea.ko` / `mutant.ko` | no kernel build tree, or the module failed to compile | install the headers for the running kernel or set `KDIR`, then `./build.sh kernel` |
| `[MISS] mininet` / `iperf3` | apt stage skipped or unavailable | `./build.sh system`, or install by hand |
| `[MISS] olympus imports (registry)` | a Python dependency is missing from `venv_training` | `./build.sh venvs` and read the pip output |
| `[skip] raynet simulator` | simulator not built — expected unless you use the `raynet` environment | `./build.sh --with-sim sim` |

## 5. The Astraea baseline by hand

The `astraea` venv also runs the released TensorFlow agent directly, outside
the Olympus orchestrator, through the standalone listener:

```bash
sudo -E env ASTRAEA_PYTHON="$(pwd)/astraea/venv_astraea/bin/python" \
  ./astraea_listener \
    --mode mininet --cc-name astraea \
    --script "$(pwd)/astraea_service.py" \
    --config "$(pwd)/astraea/astraea.json" \
    --model  "$(pwd)/astraea/models/py" \
    --scan-ms 10
```

Inside the benchmark harness the same agent is a `kind: astraea` approach and
the listener is started for you — see [benchmarks/README.md](benchmarks/README.md).

## 6. After building

[QUICKSTART.md](QUICKSTART.md) covers training and the benchmark suites. The
unit tests need none of the host prerequisites and are a good first smoke test:

```bash
./venv_training/bin/python -m unittest discover -s olympus/tests
```
