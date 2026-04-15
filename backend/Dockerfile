# --- Stage 1: Builder ---
ARG PYTHON_VERSION=3.13
FROM --platform=$BUILDPLATFORM python:${PYTHON_VERSION}-slim AS builder

WORKDIR /app

RUN pip install uv

COPY pyproject.toml uv.lock* ./

RUN uv pip compile pyproject.toml -o requirements.txt --no-header


# --- Stage 2: Final image ---
ARG PYTHON_VERSION=3.13
FROM python:${PYTHON_VERSION}-slim

WORKDIR /app

COPY --from=builder /app/requirements.txt ./

RUN pip install --no-cache-dir -r requirements.txt

COPY ./app ./app
COPY ./scripts ./scripts
COPY ./models ./models
COPY ./data ./data

EXPOSE 8000

CMD ["uvicorn", "app.infrastructure.api.main:get_app", "--host", "0.0.0.0", "--port", "8000", "--factory"]
