# syntax=docker/dockerfile:1.7
ARG PY_IMAGE=python:3.12.7-slim@sha256:60d9996b6a8a3689d36db740b49f4327be3be09a21122bd02fb8895abb38b50d
FROM ${PY_IMAGE}

ENV PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NUMBA_CPU_NAME=generic \
    NUMBA_CACHE_DIR=/opt/numba_cache \
    NUMBA_THREADING_LAYER=workqueue \
    PYTHONPATH=/app/src

RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin yubi \
 && mkdir -p /app /opt/numba_cache /app/artifacts \
 && chown -R yubi:yubi /app /opt/numba_cache

WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir --only-binary=:all: --require-hashes -r requirements.txt -r requirements-dev.txt

COPY --chown=yubi:yubi . .
USER yubi

RUN python -c "from yubi_bond.config import EngineConfig; from yubi_bond.fast.warmup import warmup; warmup(EngineConfig())"

CMD ["bash", "scripts/run_all.sh"]
