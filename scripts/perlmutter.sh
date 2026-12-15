#!/usr/bin/env bash
#
# Launch the diffpipe container.
#
# Set options in the configuration block below, or export them before running.
# Non-empty DIFFPIPE_* options are passed to the container with `podman_hpc run -e`;
# empty/unset options are omitted so the container defaults apply.
#
# Input and output are bind-mounted at /input and /output in the container.
# If SCRATCH_DIR is set, it is mounted at /scratch and the container is told
# about it via DIFFPIPE_SCRATCH, so the entrypoint passes `--scratch /scratch`
# to `diffpipe run`.
#
# Usage:
#   ./run-diffpipe.sh                       # run the pipeline
#   ./run-diffpipe.sh --help                # show `diffpipe run` help
#   ./run-diffpipe.sh run /input /output    # explicit `diffpipe run` invocation
#
set -euo pipefail

# ---- Container settings -----------------------------------------------------

# Container image to run. Override with DIFFPIPE_IMAGE.
IMAGE="${DIFFPIPE_IMAGE:-docker.io/astropatty/diffpipe:latest}"

# Host directory mounted read-only at /input. Empty skips the mount.
INPUT_DIR="${DIFFPIPE_INPUT_DIR:-}"

# Host directory mounted read-write at /output. Empty skips the mount.
OUTPUT_DIR="${DIFFPIPE_OUTPUT_DIR:-}"

# Host directory mounted read-write at /scratch. Empty skips the mount and the
# automatic --scratch flag.
SCRATCH_DIR="${DIFFPIPE_SCRATCH_DIR:-}"

# Extra `podman_hpc run` arguments, e.g.
#   PODMAN_HPC_RUN_ARGS=(--user "$(id -u):$(id -g)" --network host)
PODMAN_HPC_RUN_ARGS=()

# ---- Pipeline options (forwarded to the container when non-empty) -----------

# true/false; false passes --no-in-memory (default: true, matching the CLI).
DIFFPIPE_IN_MEMORY="${DIFFPIPE_IN_MEMORY:-}"

# Memory budget in GB for in-memory slices (default: 75% of physical memory).
DIFFPIPE_MAX_MEMORY="${DIFFPIPE_MAX_MEMORY:-}"

# true/false; overwrite existing outputs (default: false).
DIFFPIPE_OVERWRITE="${DIFFPIPE_OVERWRITE:-}"

# true/false; resume an unfinished run (default: false).
DIFFPIPE_RESTART="${DIFFPIPE_RESTART:-}"

# Number of worker processes (default: inferred from the execution environment).
DIFFPIPE_N_PROCS="${DIFFPIPE_N_PROCS:-}"

# Spatial index depth, i.e. healpix nside = 2**depth (default: 10).
DIFFPIPE_INDEX_DEPTH="${DIFFPIPE_INDEX_DEPTH:-}"

# Underlying simulation the catalog was built on (default: LastJourney).
DIFFPIPE_SIMULATION="${DIFFPIPE_SIMULATION:-}"

# Names of the pipeline option variables above. Each one that is non-empty is
# forwarded to the container as an environment variable.
FORWARD_VARS=(
    DIFFPIPE_IN_MEMORY
    DIFFPIPE_MAX_MEMORY
    DIFFPIPE_OVERWRITE
    DIFFPIPE_RESTART
    DIFFPIPE_N_PROCS
    DIFFPIPE_INDEX_DEPTH
    DIFFPIPE_SIMULATION
)

# Argument vector for `podman_hpc run`, assembled below.
podman_hpc_args=(run --rm)

if [[ -n "$INPUT_DIR" ]]; then
    if [[ ! -d "$INPUT_DIR" ]]; then
        printf 'run-diffpipe: input directory does not exist: %s\n' "$INPUT_DIR" >&2
        exit 1
    fi
    podman_hpc_args+=(--volume "$INPUT_DIR:/input:ro")
fi

if [[ -n "$OUTPUT_DIR" ]]; then
    mkdir -p "$OUTPUT_DIR"
    podman_hpc_args+=(--volume "$OUTPUT_DIR:/output")
fi

if [[ -n "$SCRATCH_DIR" ]]; then
    mkdir -p "$SCRATCH_DIR"
    podman_hpc_args+=(--volume "$SCRATCH_DIR:/scratch")
    # The entrypoint turns this into `--scratch /scratch` for `diffpipe run`.
    # An explicit `run` invocation bypasses the entrypoint's env-driven options
    # and manages its own arguments.
    podman_hpc_args+=(--env "DIFFPIPE_SCRATCH=/scratch")
fi

for var in "${FORWARD_VARS[@]}"; do
    # Indirect expansion: current value of the variable named by $var.
    value="${!var:-}"
    if [[ -n "$value" ]]; then
        podman_hpc_args+=(--env "$var=$value")
    fi

done

# Bash 3.2 (still the default on macOS) errors on "${arr[@]}" for an empty
# array under `set -u`, so guard the expansion.
if (( ${#PODMAN_HPC_RUN_ARGS[@]} > 0 )); then
    podman_hpc_args+=("${PODMAN_HPC_RUN_ARGS[@]}")
fi

podman_hpc_args+=("$IMAGE")
podman_hpc_args+=("$@")

exec podman-hpc "${podman_hpc_args[@]}"
