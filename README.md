# Diffpipe

Diffpipe converts raw data from a Diffsky synthetic galaxy catalog run into the OpenCosmo format. 

# Installation

```bash
pip install git+https://github.com/AstroPatty/diffpipe.git
```

# Usage

This tool exposes a single command line script, `diffpipe run`. See `diffpipe run --help` for usage details. It produces nice logs you can check, and should always fail with an easy-to-understand error.

# Container

The image entrypoint runs `diffpipe run` on startup, reading input from `/input` and writing output to `/output`. After a successful conversion it runs `opencosmo cache-layouts --relative /output`. It is configured with environment variables:

| Variable | `diffpipe run` option | Default |
| --- | --- | --- |
| `DIFFPIPE_IN_MEMORY` | `--in-memory` / `--no-in-memory` | `true` |
| `DIFFPIPE_MAX_MEMORY` | `--max-memory` (GB) | 75% of physical memory |
| `DIFFPIPE_OVERWRITE` | `--overwrite` | `false` |
| `DIFFPIPE_RESTART` | `--restart` | `false` |
| `DIFFPIPE_N_PROCS` | `--n-procs` | all CPUs |
| `DIFFPIPE_INDEX_DEPTH` | `--index-depth` | `10` |
| `DIFFPIPE_SIMULATION` | `--simulation` | `LastJourney` |
| `DIFFPIPE_SCRATCH` | `--scratch` | unset |

```bash
docker run --rm \
  -v /data/input:/input:ro \
  -v /data/output:/output \
  -e DIFFPIPE_N_PROCS=8 \
  -e DIFFPIPE_MAX_MEMORY=64 \
  -e DIFFPIPE_OVERWRITE=true \
  diffpipe
```

To use scratch storage, mount it at `/scratch` and set `DIFFPIPE_SCRATCH=/scratch`:

```bash
docker run --rm \
  -v /data/input:/input:ro \
  -v /data/output:/output \
  -v /data/scratch:/scratch \
  -e DIFFPIPE_SCRATCH=/scratch \
  diffpipe
```

Extra arguments are appended to `diffpipe run` (e.g. `docker run image --help`). Passing an explicit `run` command bypasses the environment-driven invocation, e.g. `docker run image run /input /output -n 4`.

## Launcher

`run-diffpipe.sh` wraps `docker run`. Set host directories and any pipeline options in its configuration block (or export them before running); only non-empty options are forwarded to the container:

```bash
DIFFPIPE_INPUT_DIR=/data/input \
DIFFPIPE_OUTPUT_DIR=/data/output \
DIFFPIPE_SCRATCH_DIR=/data/scratch \
DIFFPIPE_N_PROCS=8 \
DIFFPIPE_MAX_MEMORY=64 \
DIFFPIPE_OVERWRITE=true \
./run-diffpipe.sh
```

`DIFFPIPE_INPUT_DIR` and `DIFFPIPE_OUTPUT_DIR` are bind-mounted at `/input` and `/output`. `DIFFPIPE_SCRATCH_DIR` is optional: when set, it is mounted at `/scratch` and `DIFFPIPE_SCRATCH=/scratch` is passed to the container, so the entrypoint adds `--scratch /scratch` to `diffpipe run`; when unset, neither the mount nor the variable is added. `DIFFPIPE_IMAGE` selects the image (default `diffpipe:latest`). Extra `docker run` flags can be added to the `DOCKER_RUN_ARGS` array in the script; extra arguments to the launcher are passed through to the container.

# Implemented Checks

This package does extensive checking on the incoming data. Checks 1 and 2 only need file names, and are done before any work starts. Opening every file up front is slow on network file systems, so the remaining checks are done by each redshift slice once its files are open for conversion: the first slice to get there writes a schema (`.diffpipe-schema.json` in the output folder, removed when the run ends), and every slice's files are checked against it. A slice that fails stops the run before it writes any output. Currently implemented (in order of appearance):

1. If working with both cores and synthetic cores, ensure we have both types of files for every redshift slice
2. If working with both cores and synthetic cores, check each redshift slice and ensure we have both cores and synthetic cores for every pixel included in that slice.
3. Ensure that metadata is consistent across all files, ignoring elements that can be different in a normal run (e.g. "file-creation-date")
4. Ensure that all files have the same set of columns
5. For each column, ensure that shapes are consistent (identical beyond the 0th dimension) across all files
6. For each column, ensure that metdata (e.g. description and unit) is consistent across all files 
7. For each column, ensure that data types are consistent across all files. Data types do not need to have the same precision, but should have the same base type (e.g. float32 and float64 is allowed, float32 and int32 is not). Data in the output file is always promoted to the highest precision of all inputs.



