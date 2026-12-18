# ---------------------------------------------------------------------------
# Imagen E2E aislada (Playwright + Chromium headless) para validar el sitio
# desplegado en el emulador local de GitHub Pages (`compose.simulacion.yaml`).
#
# La imagen base de Microsoft provee los binarios de Chromium y sus bibliotecas
# de sistema; aquí instalamos la versión exacta de `playwright` en `/opt/pw-site`
# sin privilegios como `pwuser` (UID/GID 1000:1000).
# ---------------------------------------------------------------------------
FROM mcr.microsoft.com/playwright/python:v1.66.0-jammy@sha256:64f866e03363141f11cb346d1e09fa27e510412d6bed17d6e2be77c555f67edb

ARG PLAYWRIGHT_VERSION=1.62.0

ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONPATH="/opt/pw-site"

RUN mkdir -p /opt/pw-site /e2e \
 && chown -R 1000:1000 /opt/pw-site /e2e

USER 1000:1000

RUN pip install --no-cache-dir --target /opt/pw-site "playwright==${PLAYWRIGHT_VERSION}" \
 && python3 -O -c "import playwright; print('playwright OK')"

WORKDIR /e2e
