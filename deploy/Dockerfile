# gripstream on-prem server: catalog, team review, labels and recording status behind OIDC
# single sign-on. Build from the repository root:
#   docker build -f deploy/Dockerfile -t gripstream-server .
# Data lives on mounted volumes: /data (datasets, read and written: reviews, edits) and
# /state (session key, audit log). The config is mounted at /etc/gripstream/server.toml.
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY src ./src
RUN pip install ".[video,compress]" && rm -rf /build

RUN useradd --uid 10001 --create-home gripstream \
    && mkdir -p /data /state /etc/gripstream \
    && chown gripstream /data /state
USER gripstream
WORKDIR /home/gripstream

EXPOSE 8766
VOLUME ["/data", "/state"]
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8766/healthz', timeout=2)"
ENTRYPOINT ["gripstream", "serve", "--config", "/etc/gripstream/server.toml"]
