#!/usr/bin/env bash
#
# Container entrypoint for diffpipe.
#
# Runs `diffpipe run`, with CLI options supplied through DIFFPIPE_* environment
# variables, then builds an opencosmo layout cache for the output catalog.
#
# Input is read from /input and output is written to /output. To use fast local
# scratch storage, mount it at /scratch and set DIFFPIPE_SCRATCH=/scratch (the
# launcher does both automatically when SCRATCH_DIR is set).
#
# Environment variables (all optional):
#
#   DIFFPIPE_IN_MEMORY          true/false; false passes --no-in-memory
#                               (default: true, matching the CLI)
#   DIFFPIPE_MAX_MEMORY         Memory budget in GB for in-memory slices
#   DIFFPIPE_OVERWRITE          true/false; overwrite existing outputs
#   DIFFPIPE_RESTART            true/false; resume an unfinished run
#   DIFFPIPE_N_PROCS            Number of worker processes
#   DIFFPIPE_INDEX_DEPTH        Spatial index depth (default: 10)
#   DIFFPIPE_SIMULATION         Simulation name (default: LastJourney)
#   DIFFPIPE_SCRATCH            Scratch directory inside the container; passes
#                               --scratch DIR (e.g. /scratch)
#
# Any arguments passed to the container are appended to `diffpipe run`, e.g.
#   docker run image --help
#   docker run image --scratch /scratch
#
# An explicit `run` argument bypasses the environment-driven invocation and is
# passed straight to `diffpipe`, e.g.
#   docker run image run /in /out -n 4
#
set -euo pipefail

is_true() {
    case "${1:-}" in
        1 | [tT][rR][uU][eE] | [yY][eE][sS] | [oO][nN]) return 0 ;;
        0 | [fF][aA][lL][sS][eE] | [nN][oO] | [oO][fF][fF] | "") return 1 ;;
        *)
            printf 'diffpipe-entrypoint: invalid boolean value: %s\n' "$1" >&2
            exit 2
            ;;
    esac
}

if [[ "${1:-}" == "run" ]]; then
    exec diffpipe "$@"
fi

INPUT_FOLDER=/input
OUTPUT_FOLDER=/output

args=(
    run
    "${INPUT_FOLDER}"
    "${OUTPUT_FOLDER}"
)

if [[ -n "${DIFFPIPE_IN_MEMORY:-}" ]]; then
    if is_true "$DIFFPIPE_IN_MEMORY"; then
        args+=(--in-memory)
    else
        args+=(--no-in-memory)
    fi
fi

if [[ -n "${DIFFPIPE_MAX_MEMORY:-}" ]]; then
    args+=(--max-memory "$DIFFPIPE_MAX_MEMORY")
fi

if is_true "${DIFFPIPE_OVERWRITE:-false}"; then
    args+=(--overwrite)
fi

if is_true "${DIFFPIPE_RESTART:-false}"; then
    args+=(--restart)
fi

if [[ -n "${DIFFPIPE_N_PROCS:-}" ]]; then
    args+=(--n-procs "$DIFFPIPE_N_PROCS")
fi

if [[ -n "${DIFFPIPE_INDEX_DEPTH:-}" ]]; then
    args+=(--index-depth "$DIFFPIPE_INDEX_DEPTH")
fi

if [[ -n "${DIFFPIPE_SIMULATION:-}" ]]; then
    args+=(--simulation "$DIFFPIPE_SIMULATION")
fi

if [[ -n "${DIFFPIPE_SCRATCH:-}" ]]; then
    args+=(--scratch "$DIFFPIPE_SCRATCH")
fi

args+=("$@")

diffpipe "${args[@]}"

# `--help` prints usage and exits successfully without producing output, so
# there is no layout cache to build.
if [[ " ${*:-} " != *" --help "* ]]; then
    opencosmo cache-layouts --relative "${OUTPUT_FOLDER}"
fi
