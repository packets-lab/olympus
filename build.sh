#!/usr/bin/env bash
# Olympus — single build entry point.
#
#   ./build.sh                 build everything this machine needs
#   ./build.sh --list          show the stages and what they produce
#   ./build.sh native verify   run only the named stages
#   ./build.sh --help          full option list
#
# Stages, in dependency order:
#
#   system   apt packages (mininet, iperf3, build tools) + interpreter check
#   venvs    astraea/venv_astraea (py3.11 + TensorFlow) and venv_training
#            (py3.8 + PyTorch), plus the tcp_sockopt C extension in both
#   native   olympus/oc_bridge, astraea_listener, oc_listener
#   kernel   kernel/tcp-astraea/tcp_astraea.ko and kernel/mutant/mutant.ko
#   sim      RayNet / OMNeT++ simulation backend (opt-in, ~1 h)
#   verify   no build; checks that every artifact above is present
#
# `sim` only runs when its submodules are already checked out, or when
# --with-sim is passed. Every other stage runs by default. Stages that need
# host state this machine may not have (kernel headers, module-signing keys)
# warn and continue rather than aborting the build; `verify` reports the gap
# at the end.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

ALL_STAGES=(system venvs native kernel sim verify)
DEFAULT_STAGES=(system venvs native kernel sim verify)

ASTRAEA_VENV="$ROOT/astraea/venv_astraea"
TRAINING_VENV="$ROOT/venv_training"
ASTRAEA_PYTHON="${ASTRAEA_PYTHON_BIN:-python3.11}"
TRAINING_PYTHON="${TRAINING_PYTHON_BIN:-python3.8}"

SIM_DIR="$ROOT/olympus/environments/raynet/sim"
SIM_BUILD_ALL="$SIM_DIR/build_all.sh"
# inet4.5 and the INET extensions are not submodules; build_all.sh clones them
# into omnetpp/samples/ itself.
SIM_SUBMODULES=(
    "$SIM_DIR/omnetpp"
    "$SIM_DIR/raynet"
)

KERNEL_MODULES=(
    "$ROOT/kernel/tcp-astraea"   # must build first: mutant links its symbols
    "$ROOT/kernel/mutant"
)

# Installed with apt when missing. Interpreters are checked, never installed —
# python3.8 is not packaged on current distros and is usually a deadsnakes or
# pyenv build, so guessing here would do more harm than a clear error.
APT_PACKAGES=(
    build-essential
    ethtool
    iperf3
    mininet
)

WITH_SIM=auto
REUSE_VENVS=0
ASSUME_YES=0
DRY_RUN=0
SELECTED=()

WARNINGS=()

log()  { printf '\n=== %s ===\n' "$*"; }
info() { printf '    %s\n' "$*"; }
warn() { printf '    WARNING: %s\n' "$*" >&2; WARNINGS+=("$*"); }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
    sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    cat <<'EOF'

Options:
  --list             print the stage table and exit
  --with-sim         build the RayNet simulation stack (initializes submodules)
  --no-sim           never build the RayNet simulation stack
  --reuse-venvs      keep existing virtualenvs, only refresh packages
  --yes, -y          answer yes to every prompt
  --dry-run          print the stages that would run, then exit
  --help, -h         this message

Environment:
  ASTRAEA_PYTHON_BIN   interpreter for the astraea venv   (default python3.11)
  TRAINING_PYTHON_BIN  interpreter for the training venv  (default python3.8)
  KDIR                 kernel build tree for the modules
                       (default /lib/modules/$(uname -r)/build)
  SIGN_KEY, SIGN_CERT  MOK key/cert used to sign kernel modules under
                       Secure Boot; skipped when absent
EOF
}

list_stages() {
    cat <<'EOF'
stage    builds                                        artifacts
------   -------------------------------------------   ---------------------------------
system   apt packages, interpreter check               mininet, iperf3, build-essential
venvs    both virtualenvs + tcp_sockopt extension      venv_training/, astraea/venv_astraea/
native   flow listeners / bridge                       olympus/oc_bridge, astraea_listener,
                                                       oc_listener
kernel   out-of-tree congestion-control modules        kernel/tcp-astraea/tcp_astraea.ko,
                                                       kernel/mutant/mutant.ko
sim      RayNet + OMNeT++ simulation backend           olympus/environments/raynet/sim/...
verify   nothing; checks every artifact above          -
EOF
}

while (($#)); do
    case "$1" in
        --list)        list_stages; exit 0 ;;
        --with-sim)    WITH_SIM=yes ;;
        --no-sim)      WITH_SIM=no ;;
        --reuse-venvs) REUSE_VENVS=1 ;;
        -y|--yes)      ASSUME_YES=1 ;;
        --dry-run)     DRY_RUN=1 ;;
        -h|--help)     usage; exit 0 ;;
        -*)            die "unknown option: $1 (try --help)" ;;
        *)
            found=0
            for stage in "${ALL_STAGES[@]}"; do
                [[ "$stage" == "$1" ]] && found=1 && break
            done
            ((found)) || die "unknown stage: $1 (one of: ${ALL_STAGES[*]})"
            SELECTED+=("$1")
            ;;
    esac
    shift
done

((${#SELECTED[@]})) || SELECTED=("${DEFAULT_STAGES[@]}")

wants() {
    local stage
    for stage in "${SELECTED[@]}"; do
        [[ "$stage" == "$1" ]] && return 0
    done
    return 1
}

# --- privilege handling ----------------------------------------------------
# The script may be launched with or without sudo. Anything that writes into
# the repo runs as the invoking (non-root) user so the tree does not end up
# root-owned; only apt runs as root.
INSTALL_USER="${SUDO_USER:-$(id -un)}"
INSTALL_HOME="$(getent passwd "$INSTALL_USER" | cut -d: -f6)"
[[ -n "$INSTALL_HOME" ]] || INSTALL_HOME="$HOME"

run_as_install_user() {
    if [[ "$(id -un)" == "$INSTALL_USER" ]]; then
        "$@"
    else
        sudo -H -u "$INSTALL_USER" env HOME="$INSTALL_HOME" "$@"
    fi
}

as_root() {
    if ((EUID == 0)); then
        "$@"
    else
        command -v sudo >/dev/null 2>&1 || die "sudo is required for: $*"
        sudo "$@"
    fi
}

ask_yes_no() {
    local prompt="$1" default="${2:-y}" suffix reply
    ((ASSUME_YES)) && return 0
    if [[ "$default" == "y" ]]; then suffix="[Y/n]"; else suffix="[y/N]"; fi
    if [[ ! -t 0 ]]; then
        [[ "$default" == "y" ]]
        return
    fi
    while true; do
        read -r -p "$prompt $suffix " reply
        reply="${reply:-$default}"
        case "$reply" in
            [Yy]|[Yy][Ee][Ss]) return 0 ;;
            [Nn]|[Nn][Oo])     return 1 ;;
            *) echo "Please answer yes or no." ;;
        esac
    done
}

# --- system ----------------------------------------------------------------

stage_system() {
    log "system packages"

    local interp
    for interp in "$ASTRAEA_PYTHON" "$TRAINING_PYTHON"; do
        command -v "$interp" >/dev/null 2>&1 || die \
"$interp not found. Install it (deadsnakes/pyenv) or point
       ASTRAEA_PYTHON_BIN / TRAINING_PYTHON_BIN at an existing interpreter."
    done
    info "astraea interpreter : $(command -v "$ASTRAEA_PYTHON") ($("$ASTRAEA_PYTHON" -V 2>&1))"
    info "training interpreter: $(command -v "$TRAINING_PYTHON") ($("$TRAINING_PYTHON" -V 2>&1))"

    if ! command -v apt-get >/dev/null 2>&1 || ! command -v dpkg-query >/dev/null 2>&1; then
        warn "no apt-get on this host; install manually: ${APT_PACKAGES[*]}"
        return 0
    fi

    local missing=() package
    for package in "${APT_PACKAGES[@]}"; do
        if ! dpkg-query -W -f='${Status}' "$package" 2>/dev/null | grep -q 'install ok installed'; then
            missing+=("$package")
        fi
    done

    if ((${#missing[@]} == 0)); then
        info "all present: ${APT_PACKAGES[*]}"
        return 0
    fi

    info "installing: ${missing[*]}"
    as_root apt-get update
    as_root apt-get install -y "${missing[@]}"
}

# --- venvs -----------------------------------------------------------------

clean_python_build_artifacts() {
    rm -rf "$ROOT/build" "$ROOT/tcp_sockopt.egg-info"
}

build_venv() {
    local venv="$1" interpreter="$2" requirements="$3" label="$4"
    shift 4

    if [[ -x "$venv/bin/python" ]] && ((REUSE_VENVS)); then
        info "reusing $venv"
    else
        if [[ -e "$venv" ]]; then
            rm -rf "$venv"
        fi
        run_as_install_user "$interpreter" -m venv "$venv"
    fi

    run_as_install_user "$venv/bin/pip" install --upgrade pip setuptools wheel
    run_as_install_user "$venv/bin/pip" install -r "$requirements"
    local extra
    for extra in "$@"; do
        run_as_install_user "$venv/bin/pip" install "$extra"
    done

    # Both stacks import tcp_sockopt, so it is compiled into each venv against
    # that venv's headers. Clean between builds: a stale build/ directory from
    # the other interpreter silently reinstalls the wrong ABI.
    info "building tcp_sockopt into $label"
    clean_python_build_artifacts
    run_as_install_user "$venv/bin/pip" install "$ROOT"
    clean_python_build_artifacts
}

stage_venvs() {
    log "astraea venv ($ASTRAEA_PYTHON + TensorFlow)"
    build_venv "$ASTRAEA_VENV" "$ASTRAEA_PYTHON" "$ROOT/requirements.txt" "astraea venv"

    log "training venv ($TRAINING_PYTHON + PyTorch)"
    build_venv "$TRAINING_VENV" "$TRAINING_PYTHON" "$ROOT/olympus/requirements.txt" \
        "training venv"
}

# --- native ----------------------------------------------------------------

stage_native() {
    log "native binaries"

    # The bridge the orchestrator launches per flow (paths.listener in
    # olympus/configs/training/config.yaml). It must be compiled on the machine that runs it:
    # a binary built against a different glibc fails exec silently and the
    # episodes then run agentless.
    run_as_install_user "$ROOT/olympus/build_listener.sh"

    # Standalone listener used by the deployments and by `kind: astraea`
    # benchmark approaches.
    run_as_install_user cc -O2 -Wall -Wextra -o "$ROOT/astraea_listener" \
        "$ROOT/astraea_listener.c"
    info "wrote $ROOT/astraea_listener"

    # Legacy option-critic listener, kept so older entry points still run.
    run_as_install_user cc -O2 -Wall -Wextra -pthread -o "$ROOT/oc_listener" \
        "$ROOT/oc_listener.c"
    info "wrote $ROOT/oc_listener"
}

# --- kernel ----------------------------------------------------------------

kernel_build_dir() {
    echo "${KDIR:-/lib/modules/$(uname -r)/build}"
}

running_kernel_is_patched() {
    local kdir header
    kdir="$(kernel_build_dir)"
    header="$kdir/include/linux/tcp.h"
    [[ -r "$header" ]] || return 2
    grep -q 'deepcc_api' "$header"
}

# Secure Boot hosts need each .ko signed with an enrolled MOK. Machines with
# Secure Boot off have no keys and need no signature, so a missing key is not
# an error.
sign_kernel_module() {
    local dir="$1" kdir="$2"
    local key="${SIGN_KEY:-$INSTALL_HOME/.config/olympus/MOK.key}"
    local cert="${SIGN_CERT:-$INSTALL_HOME/.config/olympus/MOK.crt}"
    local tool="$kdir/scripts/sign-file"
    local ko

    ko="$(find "$dir" -maxdepth 1 -name '*.ko' -print -quit)"
    [[ -n "$ko" ]] || return 0

    if [[ ! -e "$key" || ! -e "$cert" ]]; then
        info "unsigned: $(basename "$ko") (no MOK key at $key)"
        return 0
    fi
    if [[ ! -x "$tool" ]]; then
        warn "sign-file missing at $tool; $(basename "$ko") left unsigned"
        return 0
    fi

    # A MOK private key is normally mode 0600 root:root, so signing needs root
    # even though the rest of the build deliberately does not. sign-file
    # appends to the .ko in place and leaves its ownership alone.
    if [[ -r "$key" && -r "$cert" ]]; then
        run_as_install_user "$tool" sha256 "$key" "$cert" "$ko"
    else
        info "MOK key not readable as $INSTALL_USER; signing as root"
        as_root "$tool" sha256 "$key" "$cert" "$ko"
    fi
    info "signed: $(basename "$ko")"
}

stage_kernel() {
    log "kernel congestion-control modules"

    local kdir
    kdir="$(kernel_build_dir)"
    if [[ ! -d "$kdir" ]]; then
        warn "no kernel build tree at $kdir; skipping the .ko modules.
             Install the headers for the running kernel, or set KDIR."
        return 0
    fi

    if ! running_kernel_is_patched; then
        warn "the kernel tree at $kdir has no DeepCC fields (deepcc_api).
             tcp_sockopt and the Olympus agents need the patch under
             kernel/patch/ — see BUILD.md. Building the modules anyway."
    fi

    local dir
    for dir in "${KERNEL_MODULES[@]}"; do
        info "make -C $dir modules"
        if ! run_as_install_user make -C "$dir" KDIR="$kdir" modules; then
            warn "failed to build $(basename "$dir"); continuing"
            continue
        fi
        sign_kernel_module "$dir" "$kdir"
    done

    info "load them with: sudo bash kernel/ins_all.sh && sudo bash setup.sh"
}

# --- sim -------------------------------------------------------------------

sim_submodules_present() {
    local dir
    for dir in "${SIM_SUBMODULES[@]}"; do
        [[ -e "$dir/.git" ]] || return 1
    done
    return 0
}

sim_already_built() {
    find "$SIM_DIR/raynet/build" -name '*.so' 2>/dev/null | grep -q .
}

stage_sim() {
    log "RayNet simulation stack"

    if [[ "$WITH_SIM" == "no" ]]; then
        info "skipped (--no-sim)"
        return 0
    fi

    # An hour of work that is already done. A default run stays idempotent;
    # --with-sim forces the rebuild.
    if [[ "$WITH_SIM" != "yes" ]] && sim_already_built; then
        info "already built; pass --with-sim to rebuild"
        return 0
    fi

    if ! sim_submodules_present; then
        if [[ "$WITH_SIM" != "yes" ]] &&
           ! ask_yes_no "RayNet submodules are not checked out. Clone and build them (~1 h)?" "n"; then
            info "skipped; run './build.sh --with-sim sim' when you need the simulator"
            return 0
        fi
        local rel=() dir
        for dir in "${SIM_SUBMODULES[@]}"; do rel+=("${dir#"$ROOT"/}"); done
        run_as_install_user git submodule update --init --recursive -- "${rel[@]}"
    fi

    run_as_install_user "$SIM_BUILD_ALL"
}

# --- verify ----------------------------------------------------------------

check() {
    local label="$1"; shift
    if "$@" >/dev/null 2>&1; then
        printf '    [ ok ] %s\n' "$label"
    else
        printf '    [MISS] %s\n' "$label"
        WARNINGS+=("missing: $label")
    fi
}

stage_verify() {
    log "verify"

    check "venv_training python"            test -x "$TRAINING_VENV/bin/python"
    check "venv_astraea python"             test -x "$ASTRAEA_VENV/bin/python"
    check "tcp_sockopt in venv_training"    "$TRAINING_VENV/bin/python" -c 'import tcp_sockopt'
    check "tcp_sockopt in venv_astraea"     "$ASTRAEA_VENV/bin/python" -c 'import tcp_sockopt'
    check "olympus imports (registry)"      "$TRAINING_VENV/bin/python" -c \
        'from olympus.common import registry; registry.reward_module("sage")'
    check "olympus/oc_bridge"               test -x "$ROOT/olympus/oc_bridge"
    check "astraea_listener"                test -x "$ROOT/astraea_listener"
    check "oc_listener"                     test -x "$ROOT/oc_listener"
    check "mininet"                         command -v mn
    check "iperf3"                          command -v iperf3
    check "patched kernel headers"          running_kernel_is_patched
    check "tcp_astraea.ko"                  test -f "$ROOT/kernel/tcp-astraea/tcp_astraea.ko"
    check "mutant.ko"                       test -f "$ROOT/kernel/mutant/mutant.ko"

    if sim_submodules_present; then
        # build_all.sh's last step produces the omnetbind extension modules.
        check "raynet omnetbind .so" \
            bash -c "find '$SIM_DIR/raynet/build' -name '*.so' | grep -q ."
    else
        printf '    [skip] raynet simulator (submodules not checked out)\n'
    fi
}

# --- run -------------------------------------------------------------------

if ((DRY_RUN)); then
    echo "would run: ${SELECTED[*]}"
    exit 0
fi

for stage in "${ALL_STAGES[@]}"; do
    if wants "$stage"; then
        "stage_$stage"
    fi
done

log "done"
info "training venv: $TRAINING_VENV"
info "astraea venv : $ASTRAEA_VENV"
if ((${#WARNINGS[@]})); then
    printf '\n%d warning(s):\n' "${#WARNINGS[@]}"
    printf '  - %s\n' "${WARNINGS[@]}"
    printf '\nSee BUILD.md for what each of these blocks.\n'
else
    info "next: QUICKSTART.md"
fi
