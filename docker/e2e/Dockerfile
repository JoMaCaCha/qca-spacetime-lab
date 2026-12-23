# ---------------------------------------------------------------------------
# Imagen E2E aislada (Playwright + Chromium headless) para validar el sitio
# desplegado en el emulador local de GitHub Pages (`compose.simulacion.yaml`).
#
# La imagen base de Microsoft provee los binarios de Chromium y sus bibliotecas
# de sistema; aquí instalamos la versión exacta de `playwright` en `/opt/pw-site`
# sin privilegios como `pwuser` (UID/GID 1000:1000).
# ---------------------------------------------------------------------------
FROM mcr.microsoft.com/playwright/python:v1.66.1-jammy@sha256:2e238ef186d3563a6caba07252617715a7e315fe152fe021d20fde3bccb66391

ARG PLAYWRIGHT_VERSION=1.62.0

ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONPATH="/opt/pw-site"

RUN mkdir -p /opt/pw-site /e2e \
 && chown -R 1000:1000 /opt/pw-site /e2e

USER 1000:1000

RUN pip install --no-cache-dir --target /opt/pw-site "playwright==${PLAYWRIGHT_VERSION}" \
 && python3 -O -c "import playwright; print('playwright OK')"

WORKDIR /e2e
