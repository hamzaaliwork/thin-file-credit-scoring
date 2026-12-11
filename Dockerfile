FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip wheel --no-deps -w /wheels .

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=build /wheels /wheels
RUN pip install /wheels/*.whl && rm -rf /wheels
RUN useradd --create-home svc
USER svc
WORKDIR /home/svc
# models/ is produced by `thinfile train` and mounted at runtime
ENV THINFILE_MODEL_DIR=/models
EXPOSE 8530
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8530/healthz')"
CMD ["thinfile", "serve", "--port", "8530"]
