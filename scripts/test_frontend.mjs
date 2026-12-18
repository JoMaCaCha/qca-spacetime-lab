#!/usr/bin/env node
/**
 * Automated Node.js unit & WASM SIMD128 runtime test suite for QCA Spacetime Lab.
 * Runs with built-in `node:test` and `node:assert/strict` (zero npm dependencies).
 *
 * Modular suites live in `scripts/tests/*.test.mjs`; importing them here preserves
 * `node --test scripts/test_frontend.mjs` as a single entrypoint while also allowing
 * targeted runs such as `node --test scripts/tests/04_audit_waves_2026.test.mjs`.
 */

import './tests/01_core_ui_i18n.test.mjs';
import './tests/02_audit_rounds_2_to_4.test.mjs';
import './tests/03_audit_olas_2025_2026.test.mjs';
import './tests/04_audit_waves_2026.test.mjs';
import './tests/05_simulacion_docker.test.mjs';
