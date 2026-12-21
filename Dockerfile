# Training only (main.py): no window, no PyTorch. Built and published by
# .github/workflows/training-image.yml; cluster/submit runs it as a Kubernetes Job.
FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:0.10.2 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/app/.venv UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-default-groups --no-install-project

COPY game.py fast_eval.py main.py cluster/train.sh ./
RUN /app/.venv/bin/python -m compileall -q game.py fast_eval.py main.py

# The root filesystem is read-only in the cluster: Numba keeps its compiled cache in /tmp.
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/tmp/numba
USER 1000:1000
ENTRYPOINT ["/app/train.sh"]
