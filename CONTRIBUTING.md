# Contributing to QCA Spacetime Lab

Thank you for your interest in contributing to **QCA Spacetime Lab**! Independent numerical audits, physics questions, bug reports, documentation improvements, and code pull requests are all welcome.

## Ways to Contribute

- **Scientific & Numerical Audits:** Independently verify results in `scripts/` or `src/`, report sign/normalization/convergence discrepancies, or suggest stronger null controls.
- **Bug Reports:** Report browser/WebAssembly glitches, UI layout issues, or numerical edge cases using the Bug Report issue template.
- **Code & Performance Improvements:** Optimize Rust/WASM SIMD kernels, add automated unit tests, or improve accessibility and bilingual (`EN | ES`) UI coverage in `index.html`.
- **Documentation:** Clarify equations, references, or build instructions in `README.md`, `RESEARCH_SUMMARY.md`, or `ANALISIS.md`.

## Development & Verification Setup

### 1. Rust & Native Tests
```bash
# Fast targeted verification of research modules (Phases 18–20, ~20 s)
cargo test --release --locked --lib tests::phase18
cargo test --release --locked --lib tests::phase19
cargo test --release --locked --lib tests::phase20

# Full automated test suite (308 active Rust library tests + CLI + doc-tests)
cargo test --release --locked --lib
cargo test --release --locked --bin qsu_cli
cargo test --locked --doc
```

### 2. Independent Python / NumPy / SciPy Cross-Checks
```bash
pip install --require-hashes --no-deps -r requirements-ci.txt
python -O scripts/test_scripts.py
python -O scripts/verify_via_a_mlodinow_brun.py
python -O scripts/verify_via_b_causal_pt.py
python -O scripts/verify_via_c_schwinger_exact.py
```

### 3. WebAssembly SIMD Build & Local Preview
```bash
# `.cargo/config.toml` already configures `-C target-feature=+simd128` for wasm32-unknown-unknown
node scripts/build_wasm.mjs --require-wasm-opt
REQUIRE_WASM=1 node --test scripts/test_frontend.mjs
python -m http.server 8000
# Open http://localhost:8000/ in a SIMD-capable browser (Chrome 91+, Firefox 89+, Safari 16.4+, Edge 91+)
```

### 4. Local GitHub CI & Pages Deployment Simulation (Docker)
Reproduces `.github/workflows/ci.yml` verbatim inside an unprivileged `ubuntu:24.04` Docker runner (`docker/ejecutor`), validates workflow/Dockerfile security (`actionlint`, `zizmor`, `hadolint`, `docker compose config`), runs the build-once + 4-shard `cargo-nextest` (`[profile.ci-test]`) Rust pipeline in parallel, packages `_site` with `tar --dereference`, serves the extracted artifact under `/qca-spacetime-lab/` via hardened `nginxinc/nginx-unprivileged` (`compose.simulacion.yaml`), and verifies live WASM SIMD128 + Web Worker execution in headless Chromium:
```bash
node scripts/simular_despliegue.mjs             # complete GitHub CI + Pages deployment simulation
node scripts/simular_despliegue.mjs --rapido    # fast Rust suite (Phases 18–26, 1 shard) + full Python/WASM/Pages/E2E
node scripts/ci_local.mjs                       # CI jobs only (or pass job names: rust-tests, msrv-check, ...)
node scripts/simular_despliegue.mjs --mantener  # leave http://localhost:8080/qca-spacetime-lab/ running
node scripts/simular_despliegue.mjs bajar       # stop and remove ephemeral simulation resources
```

### 5. Optional Local `pre-push` Gate
To automatically run affected local checks before `git push` to `main` (aborting on any error or warning while keeping GitHub Actions as the authoritative public CI gate):
```bash
node scripts/instalar_hooks.mjs                 # sets core.hooksPath=.githooks (default: QCA_PREPUSH_MODO=completo)
node scripts/pre_push.mjs --dry-run             # preview planned checks without executing
QCA_PREPUSH_MODO=rapido git push origin main    # fast local gate (Phases 18–26)
QCA_PREPUSH_MODO=docker git push origin main    # full Docker GitHub Pages simulation before pushing
node scripts/instalar_hooks.mjs --desinstalar   # disable local hook
```

## Pull Request Guidelines

1. Fork the repository and create a descriptive branch from `main`.
2. Keep changes focused and well-tested:
   - Run `cargo test --release` (or the relevant phase test modules) and confirm zero regressions.
   - If touching Python scripts or physics equations, re-run the corresponding `scripts/verify_*.py` script.
   - If modifying `index.html`, verify both **EN** and **ES** UI modes locally over HTTP.
3. Document any physical assumptions, tolerances, and explicit limitations clearly—scientific honesty and reproducibility take priority over cosmetic claims.
4. Follow our [Code of Conduct](CODE_OF_CONDUCT.md).
