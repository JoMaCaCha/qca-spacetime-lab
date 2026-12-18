# ---------------------------------------------------------------------------
# Ejecutor Linux local para simular `.github/workflows/ci.yml` en Ubuntu 24.04
# (misma base que `runs-on: ubuntu-24.04` en GitHub Actions).
#
# Las versiones de Rust (principal y MSRV), Node.js, cargo-audit, cargo-nextest,
# wasm-pack y wasm-bindgen-cli se leen dinámicamente desde `rust-toolchain.toml`,
# `Cargo.toml`, `Cargo.lock` y `.github/workflows/ci.yml` en
# `scripts/apoyo/ejecutor.mjs`, evitando cualquier divergencia con CI.
#
# Corre sin privilegios como usuario `runner` (UID/GID 1000:1000), al igual
# que los runners gestionados por GitHub Actions.
# ---------------------------------------------------------------------------
FROM ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd

ARG NODE_MAJOR=22
ARG RUST_TOOLCHAIN=1.99.1
ARG RUST_MSRV=1.88
ARG CARGO_AUDIT_VERSION=0.22.1
ARG WASM_PACK_VERSION=0.15.2
ARG WASM_BINDGEN_VERSION=0.2.129
ARG PIP_AUDIT_VERSION=2.10.1

ENV DEBIAN_FRONTEND=noninteractive
ENV RUSTUP_HOME=/opt/rustup
ENV CARGO_HOME=/opt/cargo
ENV PATH="/home/runner/.local/bin:/opt/cargo/bin:/usr/local/node/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

# Paquetes base equivalentes al runner `ubuntu-24.04` (Python 3.12 nativo, toolchain C, git, tar, awk).
# hadolint ignore=DL3008
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash \
      build-essential \
      ca-certificates \
      coreutils \
      curl \
      findutils \
      gawk \
      git \
      gzip \
      pkg-config \
      python3 \
      python3-pip \
      python3-venv \
      python3-yaml \
      tar \
      xz-utils \
 && rm -rf /var/lib/apt/lists/*

# Renombrar el usuario nativo UID/GID 1000 (`ubuntu`) a `runner`, idéntico al usuario de GitHub Actions.
RUN usermod -l runner -d /home/runner -m ubuntu \
 && groupmod -n runner ubuntu \
 && mkdir -p /opt/rustup /opt/cargo /opt/pip-audit-venv /trabajo \
 && chown -R runner:runner /opt/rustup /opt/cargo /opt/pip-audit-venv /trabajo \
 && git config --system --add safe.directory /trabajo

# Node.js (línea mayor leída de `actions/setup-node` en ci.yml) verificado por SHA-256 oficial.
RUN tmpdir="$(mktemp -d)" \
 && trap 'rm -rf "$tmpdir"' EXIT \
 && curl -fsSL --retry 3 --retry-delay 2 "https://nodejs.org/dist/latest-v${NODE_MAJOR}.x/SHASUMS256.txt" -o "${tmpdir}/SHASUMS256.txt" \
 && tarball="$(awk '/linux-x64\.tar\.xz$/ { print $2; exit }' "${tmpdir}/SHASUMS256.txt")" \
 && test -n "$tarball" \
 && curl -fsSL --retry 3 --retry-delay 2 "https://nodejs.org/dist/latest-v${NODE_MAJOR}.x/${tarball}" -o "${tmpdir}/${tarball}" \
 && expected_sha="$(awk -v f="$tarball" '$2 == f { print $1; exit }' "${tmpdir}/SHASUMS256.txt")" \
 && test -n "$expected_sha" \
 && echo "${expected_sha}  ${tmpdir}/${tarball}" | sha256sum -c - \
 && mkdir -p /usr/local/node \
 && tar -xJf "${tmpdir}/${tarball}" -C /usr/local/node --strip-components=1 \
 && /usr/local/node/bin/node --version

# Herramientas precompiladas equivalentes a `taiki-e/install-action` en ci.yml (instaladas en /usr/local/bin).
ARG CARGO_NEXTEST_VERSION=0.9.152
RUN tmpdir="$(mktemp -d)" \
 && trap 'rm -rf "$tmpdir"' EXIT \
 && curl -fsSL --retry 3 --retry-delay 2 \
      "https://github.com/rustsec/rustsec/releases/download/cargo-audit%2Fv${CARGO_AUDIT_VERSION}/cargo-audit-x86_64-unknown-linux-musl-v${CARGO_AUDIT_VERSION}.tgz" \
      -o "${tmpdir}/cargo-audit.tgz" \
 && tar -xzf "${tmpdir}/cargo-audit.tgz" -C "$tmpdir" \
 && install -m 0755 "${tmpdir}/cargo-audit-x86_64-unknown-linux-musl-v${CARGO_AUDIT_VERSION}/cargo-audit" /usr/local/bin/cargo-audit \
 && curl -fsSL --retry 3 --retry-delay 2 \
      "https://github.com/nextest-rs/nextest/releases/download/cargo-nextest-${CARGO_NEXTEST_VERSION}/cargo-nextest-${CARGO_NEXTEST_VERSION}-x86_64-unknown-linux-musl.tar.gz" \
      -o "${tmpdir}/cargo-nextest.tar.gz" \
 && tar -xzf "${tmpdir}/cargo-nextest.tar.gz" -C "$tmpdir" \
 && install -m 0755 "${tmpdir}/cargo-nextest" /usr/local/bin/cargo-nextest \
 && curl -fsSL --retry 3 --retry-delay 2 \
      "https://github.com/rustwasm/wasm-pack/releases/download/v${WASM_PACK_VERSION}/wasm-pack-v${WASM_PACK_VERSION}-x86_64-unknown-linux-musl.tar.gz" \
      -o "${tmpdir}/wasm-pack.tar.gz" \
 && tar -xzf "${tmpdir}/wasm-pack.tar.gz" -C "$tmpdir" \
 && install -m 0755 "${tmpdir}/wasm-pack-v${WASM_PACK_VERSION}-x86_64-unknown-linux-musl/wasm-pack" /usr/local/bin/wasm-pack \
 && curl -fsSL --retry 3 --retry-delay 2 \
      "https://github.com/wasm-bindgen/wasm-bindgen/releases/download/${WASM_BINDGEN_VERSION}/wasm-bindgen-${WASM_BINDGEN_VERSION}-x86_64-unknown-linux-musl.tar.gz" \
      -o "${tmpdir}/wasm-bindgen.tar.gz" \
 && tar -xzf "${tmpdir}/wasm-bindgen.tar.gz" -C "$tmpdir" \
 && install -m 0755 "${tmpdir}/wasm-bindgen-${WASM_BINDGEN_VERSION}-x86_64-unknown-linux-musl/wasm-bindgen" /usr/local/bin/wasm-bindgen \
 && cargo-audit --version \
 && cargo-nextest nextest --version \
 && wasm-pack --version \
 && wasm-bindgen --version

# Entorno aislado para pip-audit (equivalente a `pypa/gh-action-pip-audit`).
# Usuario numérico UID/GID 1000:1000 (`runner`), conforme a Hadolint DL3066 / OCI.
USER 1000:1000
RUN python3 -m venv /opt/pip-audit-venv \
 && /opt/pip-audit-venv/bin/pip install --no-cache-dir "pip-audit==${PIP_AUDIT_VERSION}" \
 && /opt/pip-audit-venv/bin/pip-audit --version

# rustup + toolchains fijados (canal principal de `rust-toolchain.toml` + MSRV de `Cargo.toml`).
RUN curl -fsSL --retry 3 --retry-delay 2 https://sh.rustup.rs \
  | sh -s -- -y --profile minimal --no-modify-path --default-toolchain "${RUST_TOOLCHAIN}" \
 && rustup component add --toolchain "${RUST_TOOLCHAIN}" clippy \
 && rustup target add --toolchain "${RUST_TOOLCHAIN}" wasm32-unknown-unknown \
 && rustup toolchain install "${RUST_MSRV}" --profile minimal --target wasm32-unknown-unknown \
 && rustc --version \
 && RUSTUP_TOOLCHAIN="${RUST_MSRV}" rustc --version

WORKDIR /trabajo
