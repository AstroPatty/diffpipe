# syntax=docker/dockerfile:1

# ---- Build stage: resolve dependencies from uv.lock into a virtualenv ----
FROM python:3.14-slim-bookworm AS builder

# healpix ships only an sdist, so its C extension is compiled here (the compiler stays
# out of the runtime image)
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.13.15

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app

# Install third-party dependencies first so this layer is cached across code changes
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project

# Then install diffpipe itself (non-editable, so the venv is self-contained)
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable


# ---- Runtime stage ----
FROM python:3.14-slim-bookworm

# Run as an unprivileged user; override with `--user $(id -u):$(id -g)` so outputs on
# bind-mounted volumes are owned by the caller
RUN useradd --create-home --uid 1000 diffpipe

COPY --from=builder /opt/venv /opt/venv
COPY --chmod=0755 entrypoint.sh /usr/local/bin/diffpipe-entrypoint

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER diffpipe
WORKDIR /data

# Note: inside a container, the defaults for --n-procs (cpu_count) and --max-memory
# (75% of physical memory) see the host's totals, not limits set with --cpus/--memory.
# Set DIFFPIPE_N_PROCS and DIFFPIPE_MAX_MEMORY explicitly when running with resource
# limits.
#
# The entrypoint runs `diffpipe run`, configured by the DIFFPIPE_* environment
# variables documented in entrypoint.sh, then builds an opencosmo layout cache
# for the output. Arguments passed to `docker run` are appended to `diffpipe run`.
ENTRYPOINT ["/bin/bash", "/usr/local/bin/diffpipe-entrypoint"]
