// Modular frontend test suite (04_audit_waves_2026.test.mjs)

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

import {
  ROOT,
  WASM_PATH,
  REQUIRE_WASM,
  SKIP_WASM,
  hasWasmOrFail,
  ensureWasmInit,
  createMockCanvas2D,
  createMockDocument,
  withRestoredGlobals,
  withRestoredState,
} from '../test_helpers.mjs';
import { fmt, peakFreq, quadFit, linFit } from '../../js/utils.js';
import { readF32View, readF64View, readF64Slice } from '../../js/wasm-mem.js';
import { ALLOWED_TASKS, executeAllowedTask } from '../../js/worker-tasks.js';
import { createWorkerClient } from '../../js/worker-client.js';
import { getLang, setLangState } from '../../js/i18n.js';
import { drawPlot } from '../../js/plots.js';

test('Audit 2026 Wave 2 (P1): TWD advisory dt>0.5 continuation and setBusy higgsUI reset', async (t) => {
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevImageData = globalThis.ImageData;
  const { doc: mockDoc, getEl } = createMockDocument({ autoCreate: true });
  globalThis.document = mockDoc;
  globalThis.window = { devicePixelRatio: 1, location: { search: '' } };
  globalThis.ImageData = class MockImageData {
    constructor(data, width, height) { this.data = data; this.width = width; this.height = height; }
  };

  const stateMod = await import('../../js/state.js');
  const twdMod = await import('../../js/phases/twd-skyrme-floquet.js');
  const uniMod = await import('../../js/universe.js');
  const prevS = { ...stateMod.S };
  try {
    // 1. HIGH-13a: twdConfigure() with dt=0.65 (warning message, ok=true) MUST continue to inject packet & update S.twdCfg
    getEl('s-twm').value = '0.15';
    getEl('s-twdt').value = '0.65';
    getEl('s-twq').value = '0';
    getEl('twd-dyn').checked = false;
    let injectedCalls = 0;
    stateMod.S.W = 8; stateMod.S.H = 8; stateMod.S.D = 8;
    stateMod.S.twdCfg = null;
    stateMod.S.dirty = false;
    stateMod.S.u = {
      set_scenario_twd: () => true,
      take_message: () => 'dt > 0,5: aviso informativo',
      inject_twd_packet: () => { injectedCalls += 1; },
    };
    twdMod.twdConfigure();
    assert.equal(injectedCalls, 1, 'HIGH-13a: advisory dt>0.5 warning with ok=true must still inject TWD packet');
    assert.ok(stateMod.S.twdCfg && Math.abs(stateMod.S.twdCfg.dt - 0.65) < 1e-6, 'HIGH-13a: S.twdCfg must update on ok=true');

    // Conversely, when set_scenario_twd returns false (hard error, e.g., 2D grid), twdConfigure() must stop before injecting
    injectedCalls = 0;
    stateMod.S.twdCfg = null;
    stateMod.S.u = {
      set_scenario_twd: () => false,
      take_message: () => 'El motor sin dobladores necesita una malla 3D con lados pares (§2.25).',
      inject_twd_packet: () => { injectedCalls += 1; },
    };
    twdMod.twdConfigure();
    assert.equal(injectedCalls, 0, 'HIGH-13a: hard error (ok=false) must abort before injecting TWD packet');
    assert.equal(stateMod.S.twdCfg, null, 'HIGH-13a: S.twdCfg must stay unchanged on ok=false');

    // 2. HIGH-13b: setBusy(false) after transitioning from Higgs (scenario 0) to Dirac (scenario 2) must re-enable #s-q
    stateMod.S.crashed = false;
    stateMod.S.scenario = 0;
    stateMod.S.u = {
      gauge_group: () => 1,
      higgs_mode: () => 2,
    };
    uniMod.higgsUI(2);
    assert.equal(getEl('s-q').disabled, true, 'precondition: Higgs mode disables #s-q');
    uniMod.setBusy(true, 'lab');
    stateMod.S.scenario = 2; // Experiment switched to Dirac
    uniMod.setBusy(false, 'lab');
    assert.equal(
      getEl('s-q').disabled,
      false,
      'HIGH-13b: setBusy(false) in non-0 scenario must call higgsUI(0) and re-enable #s-q',
    );
  } finally {
    Object.assign(stateMod.S, prevS);
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    globalThis.ImageData = prevImageData;
  }

  // 3. Real WASM check for set_scenario_twd boolean contract
  if (hasWasmOrFail(t)) {
    const { mod: wasmExports } = await ensureWasmInit();
    const { QuantumSpacetimeUniverse } = wasmExports;
    const u2d = new QuantumSpacetimeUniverse(8, 8, 1, 0.5, 0.0, 1.0);
    const u3d = new QuantumSpacetimeUniverse(6, 6, 6, 0.5, 0.0, 1.0);
    try {
      assert.equal(u2d.set_scenario_twd(0.1, 1.0, 0.3, 0.0, false), false, 'WASM set_scenario_twd(2D) must return false');
      assert.equal(u3d.set_scenario_twd(0.1, 1.0, 0.65, 0.0, false), true, 'WASM set_scenario_twd(3D, dt=0.65) must return true');
      assert.ok(u3d.take_message().includes('dt > 0,5'), 'WASM set_scenario_twd(3D, dt=0.65) must emit advisory warning');
    } finally {
      u2d.free();
      u3d.free();
    }
  }
});

test('Audit 2026 Wave 3 (P2): build_wasm allowlist, worker-client stateless freeFn, UI sync & JS numerics', async () => {
  // 1. MED-02: strict wasm-opt flag allowlist rejects dangerous binaryen flags while accepting valid ones
  const { validateWasmOptFlags } = await import('../build_wasm.mjs');
  assert.deepEqual(
    validateWasmOptFlags(['-Os', '--enable-simd', '--shrink-level=2', '--strip-debug']),
    ['-Os', '--enable-simd', '--shrink-level=2', '--strip-debug'],
  );
  for (const badFlag of [
    '--output-source-map=evil.map',
    '--input-source-map=in.map',
    '--emit-js-wrapper=pwn.js',
    '-ism=in.map',
    '-ifoo',
    '-ffoo',
    '-oout.wasm',
    '--unknown-flag',
  ]) {
    assert.throws(
      () => validateWasmOptFlags(['-Os', badFlag]),
      /Disallowed wasm-opt flag/i,
      `MED-02: flag ${badFlag} must be rejected by strict allowlist`,
    );
  }

  // 2. MED-14: createWorkerClient main-thread fallback passes freeExports without allocating plLab,
  //    rejects cleanly when wasm is uninitialized, and tracks hasLiveBuffers on keepBuffers dispatch
  const { createWorkerClient } = await import('../../js/worker-client.js');
  {
    let plLabCalls = 0;
    let resetCalls = 0;
    let freeCalledArgs = null;
    const clientNoWorker = createWorkerClient({
      WorkerCtor: null,
      getWasm: () => ({ memory: new WebAssembly.Memory({ initial: 1 }) }),
      getWasmExports: () => ({
        batch_discover_envelope_equation: (...a) => {
          freeCalledArgs = a;
          return new Float64Array([1.25, 2.5]);
        },
      }),
      getPlLab: () => {
        plLabCalls += 1;
        return {};
      },
      resetPlLabBuffers: () => { resetCalls += 1; },
      isCancelled: () => false,
      getCancelMessage: () => 'cancelled',
    });
    const out = await clientNoWorker.runInWorker('discover_envelope_equation', [0.5, 0.08, 0.5, 0]);
    assert.deepEqual(Array.from(out), [1.25, 2.5]);
    assert.deepEqual(freeCalledArgs, [0.5, 0.08, 0.5, 0]);
    assert.equal(plLabCalls, 0, 'MED-14: stateless freeFn fallback must NOT allocate plLab');
    assert.equal(resetCalls, 0, 'MED-14: stateless freeFn fallback must NOT call resetPlLabBuffers');

    const uninitClient = createWorkerClient({
      WorkerCtor: null,
      getWasm: () => null,
      getPlLab: () => ({}),
      resetPlLabBuffers: () => {},
      isCancelled: () => false,
      getCancelMessage: () => 'cancelled',
    });
    await assert.rejects(
      uninitClient.runInWorker('pair_rate_decay_window', [0.1]),
      /WebAssembly runtime is not initialized/,
    );
  }

  // 3. MED-18: resonantShells NaN on empty shells, peakFreq strict finiteness/bounds, sinFitDrift centering
  const { sinFitDrift, peakFreq } = await import('../../js/utils.js');
  const { resonantShells } = await import('../../js/pair-lab.js');
  assert.ok(Number.isNaN(peakFreq([1, 2, 3], 0, Number.POSITIVE_INFINITY)), 'MED-18: peakFreq must reject Infinity upper bound');
  assert.ok(Number.isNaN(peakFreq([1, Number.NaN, 2], 0, 1)), 'MED-18: peakFreq must reject NaN samples');
  assert.ok(Number.isNaN(peakFreq([1, 2, 3], 2, 1)), 'MED-18: peakFreq must reject inverted [lo, hi]');

  // sinFitDrift with large t0 = 1e6 must avoid catastrophic normal-equation cancellation
  const t0 = 1e6;
  const wTrue = 0.25;
  const ampTrue = 1.5;
  const driftTrue = 0.002;
  const ts = [];
  const ys = [];
  for (let i = 0; i < 80; i++) {
    const dt = i * 0.5;
    ts.push(t0 + dt);
    ys.push(10.0 + driftTrue * dt + ampTrue * Math.cos(wTrue * dt - 0.3));
  }
  const fit = sinFitDrift(ts, ys, 0.15, 0.35);
  assert.ok(Math.abs(fit.w - wTrue) < 1e-3, `MED-18: sinFitDrift w error with t0=1e6: ${fit.w}`);
  assert.ok(Math.abs(fit.amp - ampTrue) < 1e-4, `MED-18: sinFitDrift amp error with t0=1e6: ${fit.amp}`);
  assert.ok(Math.abs(fit.drift - driftTrue) < 1e-5, `MED-18: sinFitDrift drift error with t0=1e6: ${fit.drift}`);

  // resonantShells on empty shell array returns { mu: NaN, k2: NaN }, and preserves negative exponents
  const rsEmpty = resonantShells({ floquet_exponent: () => Number.NaN }, []);
  assert.ok(Number.isNaN(rsEmpty.w.mu) && Number.isNaN(rsEmpty.z.mu), 'MED-18: empty resonantShells must return NaN');
  const rsNeg = resonantShells({ floquet_exponent: () => -0.25 }, [{ k2: 0.1 }]);
  assert.equal(rsNeg.w.mu, -0.25, 'MED-18: resonantShells must preserve finite negative Floquet exponents');
  assert.equal(rsNeg.w.k2, 0.1);

  // 4. MED-17: HUD 3D breather warning gated to scenario 0, slider defaultMin/Max restore, stepSimulation relaxLeft
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevImageData = globalThis.ImageData;
  const { doc: mockDoc, getEl } = createMockDocument({ autoCreate: true });
  globalThis.document = mockDoc;
  globalThis.window = { devicePixelRatio: 1, location: { search: '' } };
  globalThis.ImageData = class MockImageData {
    constructor(data, width, height) { this.data = data; this.width = width; this.height = height; }
  };
  const stateMod = await import('../../js/state.js');
  const hudMod = await import('../../js/hud.js');
  const uniMod = await import('../../js/universe.js');
  const renderMod = await import('../../js/render.js');
  const prevS = { ...stateMod.S };
  try {
    // 4a. 3D breather warning must NOT appear in Dirac 3D (scenario 2)
    stateMod.S.crashed = false;
    stateMod.S.scenario = 2;
    stateMod.S.dim = 3;
    stateMod.S.W = 8; stateMod.S.H = 8; stateMod.S.D = 8;
    stateMod.S.u = {
      gauge_group: () => 1, higgs_mode: () => 0, width: () => 8, height: () => 8, depth: () => 8,
      dim: () => 3, channels: () => 4, scenario: () => 2, time_step: () => 5, mass: () => 0.1,
      g: () => 0.5, e_max: () => 1.0, capacity: () => 0, total_norm: () => 1, max_density: () => 0.1,
      capacity_activity: () => 0, effective_mass: () => 0.1, ipr: () => 1, em_mode: () => 0,
      gravity_mode: () => 0, expansion_stopped: () => false, spinor_norm: () => 1,
      spinor_chirality: () => 0, dirac_band_population: () => 0.5,
      dirac_order_fixed: () => false, spinor_spin: () => 0, part_centroid: () => 4,
      take_message: () => '',
    };
    hudMod.updateHUD();
    const warnText = getEl('warnings').textContent || '';
    assert.ok(!warnText.includes('respirador') && !warnText.includes('breather'), `MED-17: 3D breather warning leaked into scenario 2: ${warnText}`);

    // 4b. syncControlsFromUniverse preserves & restores dataset.defaultMin / defaultMax
    const sM = getEl('s-m');
    sM.min = '0';
    sM.max = '1.5';
    delete sM.dataset.defaultMin;
    delete sM.dataset.defaultMax;
    let curMass = 3.0;
    stateMod.S.u.mass = () => curMass;
    uniMod.syncControlsFromUniverse();
    assert.equal(sM.max, '3', 'slider temporarily expands max for value=3');
    assert.equal(sM.dataset.defaultMax, '1.5', 'slider snapshots defaultMax');
    curMass = 0.5;
    uniMod.syncControlsFromUniverse();
    assert.equal(sM.max, '1.5', 'MED-17: slider restores defaultMax when value returns inside range');

    // 4c. stepSimulation decrements relaxLeft and calls set_relaxation(0) at 0
    let relaxOffCalled = 0;
    let stepped = 0;
    stateMod.S.scenario = 0;
    stateMod.S.relaxLeft = 2;
    stateMod.S.u = {
      step: () => { stepped += 1; },
      step_n: (k) => { stepped += k; },
      set_relaxation: (on) => { if (!on) relaxOffCalled += 1; },
    };
    renderMod.stepSimulation(1);
    assert.equal(stepped, 1);
    assert.equal(stateMod.S.relaxLeft, 1);
    assert.equal(relaxOffCalled, 0);
    renderMod.stepSimulation(1);
    assert.equal(stepped, 2);
    assert.equal(stateMod.S.relaxLeft, 0);
    assert.equal(relaxOffCalled, 1, 'MED-17: stepSimulation must disable relaxation when relaxLeft reaches 0');
  } finally {
    Object.assign(stateMod.S, prevS);
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    globalThis.ImageData = prevImageData;
  }
});

test('Audit 2026 Wave 4 (P3): WASM_MSG_EN 100% parity, lockUiAfterCrash, resetUiCaches, slider steps & WASM budget', async (t) => {
  // 1. LOW-01: automated parity between EVERY Rust set_message / init_msg / check_mode_budget literal and translateWasmMessage('en')
  const { translateWasmMessage } = await import('../../js/i18n.js');
  const prevLang = getLang();
  setLangState('en');
  try {
    const srcRoot = path.join(ROOT, 'src');
    const rsFiles = [];
    const walkRs = (dir) => {
      for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, ent.name);
        if (ent.isDirectory()) {
          if (ent.name !== 'tests' && ent.name !== 'bin') walkRs(full);
        } else if (ent.isFile() && ent.name.endsWith('.rs')) {
          rsFiles.push(full);
        }
      }
    };
    walkRs(srcRoot);
    const missingStatic = [];
    const missingBudget = [];
    for (const filePath of rsFiles) {
      const txt = fs.readFileSync(filePath, 'utf8');
      for (const m of txt.matchAll(/(?:set_message\s*\(\s*|init_msg\s*=\s*|self\.message\s*=\s*)"([^"]+)"/g)) {
        const msg = m[1];
        const trMsg = translateWasmMessage(msg);
        if (trMsg === msg) {
          missingStatic.push(`${path.relative(ROOT, filePath)}: ${msg}`);
        }
      }
      for (const m of txt.matchAll(/check_mode_budget\s*\([^;]*?"([^"]+)"\s*\)/g)) {
        const rawLabel = m[1];
        const label = rawLabel.replace(/\{[a-z_]+\}/g, '3');
        const sample = `Malla demasiado grande para ${label} (excede el presupuesto de memoria de 512 MiB).`;
        const trMsg = translateWasmMessage(sample);
        const keepSameLabel = /^SU\(\d+\)$/.test(label);
        if (trMsg === sample || (!keepSameLabel && trMsg.includes(label))) {
          missingBudget.push(`${path.relative(ROOT, filePath)}: ${rawLabel}`);
        }
      }
    }
    assert.deepEqual(missingStatic, [], `LOW-01: untranslated Rust static set_message strings:\n${missingStatic.join('\n')}`);
    assert.deepEqual(missingBudget, [], `LOW-01: untranslated check_mode_budget labels:\n${missingBudget.join('\n')}`);
    // Dynamic supersonic notices must handle negative flow velocity v < 0 as well
    assert.equal(
      translateWasmMessage('La región central no es supersónica: v = -0.3587 y c_s = 0.4100.'),
      'Central region is not supersonic: v = -0.3587 and c_s = 0.4100.',
    );
    assert.equal(
      translateWasmMessage('Malla demasiado grande para SU(3) (excede el presupuesto de memoria de 512 MiB).'),
      'Grid too large for SU(3) (exceeds the 512 MiB memory budget).',
    );
  } finally {
    setLangState(prevLang);
  }

  // 2. LOW-06: HTML slider step alignment on #s-kz, #s-phi, #s-ctheta
  const indexHtml = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  for (const id of ['s-kz', 's-phi', 's-ctheta']) {
    const tagMatch = new RegExp(`<input[^>]*id="${id}"[^>]*>`).exec(indexHtml);
    assert.ok(tagMatch, `index.html missing #${id}`);
    const tag = tagMatch[0];
    const min = Number(/min="([^"]+)"/.exec(tag)?.[1]);
    const max = Number(/max="([^"]+)"/.exec(tag)?.[1]);
    const step = Number(/step="([^"]+)"/.exec(tag)?.[1]);
    const val = Number(/value="([^"]+)"/.exec(tag)?.[1]);
    const stepsVal = (val - min) / step;
    const stepsMax = (max - min) / step;
    assert.ok(
      Math.abs(stepsVal - Math.round(stepsVal)) < 1e-6 && Math.abs(stepsMax - Math.round(stepsMax)) < 1e-6,
      `LOW-06: #${id} value/max not aligned to step (min=${min}, max=${max}, step=${step}, value=${val})`,
    );
  }

  // 3. LOW-06 & LOW-07: lockUiAfterCrash disables #btn-jump-research/#exp-search, resetUiCaches clears all HUD caches
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const { doc: mockDoc, getEl } = createMockDocument({ autoCreate: true });
  globalThis.document = mockDoc;
  globalThis.window = { devicePixelRatio: 1, location: { search: '' } };
  const stateMod = await import('../../js/state.js');
  const prevS = { ...stateMod.S };
  try {
    stateMod.S.adjHiggsKey = 'stale';
    stateMod.S.diracBandPopStep = 42;
    stateMod.S.skyB = 1.0;
    stateMod.S.bandPop = 0.9;
    stateMod.S.lastHudText = 'old hud';
    stateMod.resetUiCaches();
    assert.equal(stateMod.S.adjHiggsKey, '');
    assert.equal(stateMod.S.diracBandPopStep, -1);
    assert.equal(stateMod.S.skyB, undefined);
    assert.equal(stateMod.S.bandPop, undefined);
    assert.equal(stateMod.S.lastHudText, '');

    const jumpBtn = getEl('btn-jump-research');
    const searchInput = getEl('exp-search');
    jumpBtn.disabled = false;
    searchInput.disabled = false;
    stateMod.haltWithFatalError(new Error('wave4 synthetic crash'));
    assert.equal(jumpBtn.disabled, true, 'LOW-06: lockUiAfterCrash must disable #btn-jump-research');
    assert.equal(searchInput.disabled, true, 'LOW-06: lockUiAfterCrash must disable #exp-search');
  } finally {
    Object.assign(stateMod.S, prevS);
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
  }

  // 4. LOW-07: WASM size budget constant exported and respected by built binary
  const { MAX_WASM_BUDGET_BYTES } = await import('../build_wasm.mjs');
  assert.ok(Number.isInteger(MAX_WASM_BUDGET_BYTES) && MAX_WASM_BUDGET_BYTES > 0);
  if (hasWasmOrFail(t)) {
    const wasmSize = fs.statSync(WASM_PATH).size;
    assert.ok(
      wasmSize <= MAX_WASM_BUDGET_BYTES,
      `WASM binary (${wasmSize} B) exceeds MAX_WASM_BUDGET_BYTES (${MAX_WASM_BUDGET_BYTES} B)`,
    );
  }
});

test('Audit Ola 1 (H-11): ci.yml msrv-check overrides rust-toolchain.toml and checks wasm32', () => {
  const ciSrc = fs.readFileSync(path.join(ROOT, '.github', 'workflows', 'ci.yml'), 'utf8');
  assert.ok(ciSrc.includes('msrv: ${{ steps.filter.outputs.msrv }}'), 'detect-changes must expose msrv output');
  assert.ok(
    ciSrc.includes("needs.detect-changes.outputs.msrv == 'true'"),
    'msrv-check must trigger when Cargo.toml/Cargo.lock/toolchain/ci.yml change',
  );
  assert.ok(
    ciSrc.includes('echo "RUSTUP_TOOLCHAIN=${MSRV}" >> "$GITHUB_ENV"'),
    'msrv-check must export RUSTUP_TOOLCHAIN to override rust-toolchain.toml',
  );
  assert.ok(
    ciSrc.includes('rustc --version') && ciSrc.includes('Expected rustc ${MSRV}.x'),
    'msrv-check must verify the active rustc version matches declared Cargo.toml MSRV',
  );
  assert.ok(
    ciSrc.includes('cargo check --target wasm32-unknown-unknown --locked --lib'),
    'msrv-check must also verify wasm32-unknown-unknown target against MSRV',
  );
});

test('Audit Ola 2 (M-01 & M-02): build_wasm atomic staging + budget & ci.yml yee4/push-Pages', () => {
  const bwSrc = fs.readFileSync(path.join(ROOT, 'scripts', 'build_wasm.mjs'), 'utf8');
  assert.ok(bwSrc.includes("'.gitignore'"), 'M-01: PKG_OUTPUT_FILES must include .gitignore');
  assert.ok(bwSrc.includes("'.pkg-stage-'"), 'M-01: build_wasm.mjs must stage wasm-pack output outside pkg/');
  assert.ok(bwSrc.includes("'--out-dir', stageDir"), 'M-01: build_wasm.mjs must pass --out-dir stageDir to wasm-pack');
  const idxReadFlags = bwSrc.indexOf('const wasmOptFlags = readWasmOptFlags()');
  const idxWasmPack = bwSrc.indexOf("runStep('wasm-pack'");
  assert.ok(
    idxReadFlags > 0 && idxWasmPack > idxReadFlags,
    'M-01: build_wasm.mjs must validate Cargo.toml wasm-opt flags BEFORE invoking wasm-pack',
  );
  assert.ok(
    bwSrc.includes('(canOptimize || requireWasmOpt) && wasmBytes.length > MAX_WASM_BUDGET_BYTES'),
    'M-01: build_wasm.mjs must enforce MAX_WASM_BUDGET_BYTES whenever wasm-opt ran',
  );

  const ciSrc = fs.readFileSync(path.join(ROOT, '.github', 'workflows', 'ci.yml'), 'utf8');
  assert.ok(
    ciSrc.includes('datos_investigacion/via_a_coupled_yee4\\.json$'),
    'M-02: ci.yml RUST filter must include datos_investigacion/via_a_coupled_yee4.json',
  );
  assert.ok(
    ciSrc.includes('if [ "$EVENT_NAME" = "push" ] && { [ "$RUST" = "true" ] || [ "$PYTHON" = "true" ]; }; then'),
    'M-02: ci.yml must force PAGES=true on push to main when RUST or PYTHON runs',
  );
});

test('Audit Ola 3 (M-17..M-22): setGravUI defaultMax, Worker hasLiveBuffers, #dirac-colour, lab-ui cleanup, Hawking OOM & test isolation', async (t) => {
  const stateMod = await import('../../js/state.js');
  const univMod = await import('../../js/universe.js');
  const { createWorkerClient } = await import('../../js/worker-client.js');

  // 1. M-17 & M-20: setGravUI preserves dataset.defaultMax when raising sl.max, guards NaN, and syncControlsFromUniverse syncs #chk-exp
  const slGrav = { id: 's-gamma-g', min: '0', max: '5e-6', value: '1e-6', dataset: {}, textContent: '' };
  const outGrav = { id: 'o-gamma-g', textContent: '' };
  const modeGrav = { id: 'grav-mode', value: '0' };
  const chkExp = { id: 'chk-exp', checked: false };
  const customDiag = { id: 'diag', customMarker: 'M22_OK', width: 200, height: 100 };
  const { doc } = createMockDocument({
    autoCreate: true,
    elements: {
      's-gamma-g': slGrav,
      'o-gamma-g': outGrav,
      'grav-mode': modeGrav,
      'chk-exp': chkExp,
      diag: customDiag,
    },
  });

  // M-22a: createMockDocument honors opts.elements
  assert.equal(doc.getElementById('diag'), customDiag, 'M-22: createMockDocument must seed opts.elements');

  await withRestoredGlobals({ document: doc }, async () => {
    await withRestoredState(stateMod, () => {
      univMod.setGravUI(1, 6e-4);
      assert.equal(slGrav.dataset.defaultMax, '5e-6', 'M-17: setGravUI must save original max in dataset.defaultMax');
      assert.equal(Number(slGrav.max), 6e-4, 'M-17: setGravUI must raise sl.max when gamma > defaultMax');
      assert.equal(modeGrav.value, '1');
      assert.doesNotThrow(() => univMod.setGravUI(1, Number.NaN), 'M-17: setGravUI must guard non-finite gamma');

      // syncControlsFromUniverse restores defaultMax when gamma drops back and syncs #chk-exp
      stateMod.S.u = {
        width: () => 16,
        height: () => 16,
        depth: () => 1,
        dim: () => 2,
        channels: () => 4,
        scenario: () => 0,
        mass: () => 0.5,
        g: () => 0.0,
        e_max: () => 1.0,
        alpha: () => 0.5,
        neighbor_coupling: () => 0.5,
        capacity: () => 0.0,
        gravity_mode: () => 1,
        gravity_gamma: () => 1e-6,
        expansion_active: () => true,
        em_mode: () => 0,
        em_q: () => 0.0,
        em_kappa: () => 0.25,
        field_substeps: () => 1,
        gauge_group: () => 1,
        higgs_mode: () => 0,
        set_render_mode() {},
      };
      stateMod.S.scenario = 0;
      univMod.syncControlsFromUniverse();
      assert.equal(slGrav.max, '5e-6', 'M-17: syncControlsFromUniverse must restore saved defaultMax');
      assert.equal(chkExp.checked, true, 'M-20: syncControlsFromUniverse must sync #chk-exp from expansion_active()');
    });
  });

  // 2. M-18: Worker stateless freeFn preserves hasLiveBuffers AND queued keepBuffers keeps Worker alive
  {
    let terminated = 0;
    let deferredStepMsg = null;
    class M18Worker {
      constructor() {
        this.handlers = [];
      }
      postMessage(msg) {
        if (msg.type === 'init') return;
        this.handlers.push(msg);
        if (msg.method === 'string_breaking_start') {
          queueMicrotask(() => this.onmessage?.({ data: { id: msg.id, ok: true, result: new Float64Array([32, 0, 0, 0]) } }));
        } else if (msg.method === 'study2_3d_qca_triple_classification') {
          // Stateless freeFn task (must NOT clear hasLiveBuffers)
          queueMicrotask(() => this.onmessage?.({ data: { id: msg.id, ok: true, result: new Float64Array([1, 2]), preservedBuffers: true } }));
        } else if (msg.method === 'string_breaking_step') {
          // Hold until released so a concurrent reset completes first
          deferredStepMsg = { worker: this, id: msg.id };
        } else if (msg.method === 'reset_lab_buffers') {
          queueMicrotask(() => this.onmessage?.({ data: { id: msg.id, ok: true, result: null, preservedBuffers: false } }));
        }
      }
      terminate() {
        terminated += 1;
      }
    }
    const client = createWorkerClient({
      WorkerCtor: M18Worker,
      idleTerminateMs: 25,
      getWasm: () => null,
      getPlLab: () => null,
      resetPlLabBuffers: () => {},
      isCancelled: () => false,
      isBusy: () => false,
      getCancelMessage: () => 'cancelled',
      onCancel: () => {},
      onFatal: () => {},
    });
    try {
      await client.runInWorker('string_breaking_start', [32, 0.1, 0.3, 0.4, 10]);
      await client.runInWorker('study2_3d_qca_triple_classification', [12]);
      await new Promise((r) => setTimeout(r, 60));
      assert.equal(terminated, 0, 'M-18: stateless freeFn task must NOT clear hasLiveBuffers and trigger idle termination');

      // Concurrent queued keepBuffers task while a non-keepBuffers task completes first
      const pStep = client.runInWorker('string_breaking_step', [2]);
      await client.runInWorker('reset_lab_buffers', []);
      deferredStepMsg.worker.onmessage?.({ data: { id: deferredStepMsg.id, ok: true, result: { out: new Float64Array(5), profiles: new Float64Array(64) } } });
      await pStep;
      await new Promise((r) => setTimeout(r, 60));
      assert.equal(terminated, 0, 'M-18: queued keepBuffers task must preserve hasLiveBuffers');

      await client.runInWorker('reset_lab_buffers', []);
      await new Promise((r) => setTimeout(r, 60));
      assert.equal(terminated, 1, 'M-18: explicit reset_lab_buffers must clear hasLiveBuffers and allow idle termination');
    } finally {
      client.dispose();
    }
  }

  // 3. M-19, M-20 & M-21: static/behavioral guards across controls.js, lab-ui.js, wilson-skyrme-analog.js
  const controlsSrc = fs.readFileSync(path.join(ROOT, 'js', 'controls.js'), 'utf8');
  assert.ok(
    controlsSrc.includes('if (actual === n)') && controlsSrc.includes("$('fl-n').value = '0'"),
    'M-19: #dirac-colour must guard EM/flavour reset with actual === n and reset #fl-n to 0',
  );
  assert.ok(
    controlsSrc.includes('const hawkingMsg = takeTranslatedWasmMessage(u)') && controlsSrc.includes('!(mapN > 0)'),
    'M-21: #btn-an-hawk must check takeTranslatedWasmMessage(u) and hawking_map_size() > 0 before committing lobe',
  );

  const labUiSrc = fs.readFileSync(path.join(ROOT, 'js', 'lab-ui.js'), 'utf8');
  assert.ok(
    labUiSrc.includes('S.u.set_current_oscillation(0)') && labUiSrc.includes('S.u.set_harmonic_potential(0, 0, 0, 0)'),
    'M-20: lab-ui.js finally cleanup must clear current oscillation and harmonic potential',
  );

  const wsaSrc = fs.readFileSync(path.join(ROOT, 'js', 'experiments', 'wilson-skyrme-analog.js'), 'utf8');
  assert.ok(
    !wsaSrc.includes("scenarioUniverse(S.dim === 3 ? S.grid : '3d-24', 8)") && !wsaSrc.includes('scenarioUniverse(S.grid, 9)'),
    'M-20: Exps 98-100 must use explicit grids instead of inheriting S.grid',
  );
  assert.ok(
    wsaSrc.includes('const hawkingMsg = typeof u.take_message') && wsaSrc.includes('if (hawkingMsg || !(n > 0))'),
    'M-21: hawkingMap() must throw on OOM/empty map after hawking_advance',
  );

  // 4. M-22: hasWasmOrFail throws when requireWasm=true and file is missing, and returns false when optional
  const missingPath = path.join(ROOT, 'pkg', '__nonexistent_wasm_guard_test__.wasm');
  assert.throws(
    () => hasWasmOrFail(null, { requireWasm: true, wasmPath: missingPath }),
    /Missing required WASM artifact/,
    'M-22: hasWasmOrFail must throw when requireWasm=true and artifact is absent',
  );
  let skippedMsg = null;
  const optRes = hasWasmOrFail({ skip(msg) { skippedMsg = msg; } }, { requireWasm: false, wasmPath: missingPath });
  assert.equal(optRes, false, 'M-22: hasWasmOrFail must return false when optional artifact is missing');
  assert.ok(typeof skippedMsg === 'string' && skippedMsg.includes('WASM artifact unavailable'));

  // 5. Real WASM check for M-09 (Skyrme early stop) & M-20 (expansion_active export)
  if (hasWasmOrFail(t)) {
    const { mod } = await ensureWasmInit();
    const u = new mod.QuantumSpacetimeUniverse(16, 16, 1, 0.5, 0.0, 1.0);
    try {
      assert.equal(typeof u.expansion_active, 'function', 'M-20: WASM must export expansion_active()');
      assert.equal(u.expansion_active(), false);
      u.set_gravity(1, 1e-4);
      u.set_expansion(true, 4.0);
      assert.equal(u.expansion_active(), true);
      u.set_expansion(false, 4.0);
      assert.equal(u.expansion_active(), false);

      u.set_scenario(8);
      u.skyrme_init(1, 1.0, 2.0);
      const ran = u.step_n(2000);
      assert.ok(ran > 0 && ran < 2000, `M-09 WASM: Skyrme step_n(2000) should stop early on convergence (ran=${ran})`);
    } finally {
      u.free();
    }
  }
});

test('Audit Ola 4 (P3): modular test suites, goldenSection/sinFit centering, shared WASM readers, UI/build.rs edge cases', async () => {
  const { sinFit, sinFitDrift, peakFreq, unpackUnruhModes } = await import('../../js/utils.js');
  const { createExperimentHelpers, readVortexLinePoints } = await import('../../js/experiments/helpers.js');
  const stateMod = await import('../../js/state.js');
  const pairLab = await import('../../js/pair-lab.js');
  const labUi = await import('../../js/lab-ui.js');

  // 1. 4.1.8e: sinFit centered in t & y recovers exact frequency/amplitude even at DC=1e6 + 1-eval golden section
  const wTrue = 0.29;
  const ampTrue = 0.35;
  const ts = Array.from({ length: 120 }, (_, i) => 1e6 + i);
  const ys = ts.map((t, i) => 1e6 + ampTrue * Math.cos(wTrue * i + 0.4));
  const sf = sinFit(ts, ys, 0.1, 0.5);
  assert.ok(Math.abs(sf.w - wTrue) < 1e-4, `sinFit centered w mismatch: ${sf.w} vs ${wTrue}`);
  assert.ok(Math.abs(sf.amp - ampTrue) < 1e-3, `sinFit centered amp mismatch: ${sf.amp} vs ${ampTrue}`);
  const ysDrift = ts.map((t, i) => 1e5 + 0.002 * i + ampTrue * Math.cos(wTrue * i + 0.2));
  const sfd = sinFitDrift(ts, ysDrift, 0.1, 0.5);
  assert.ok(Math.abs(sfd.w - wTrue) < 1e-4 && Math.abs(sfd.drift - 0.002) < 1e-4);
  const pf = peakFreq(ys, 0.1, 0.5);
  assert.ok(Math.abs(pf - wTrue) < 2e-3, `peakFreq goldenSection mismatch: ${pf} vs ${wTrue}`);

  // 2. 4.2.1d: Shared WASM view readers in experiments/helpers.js and unpackUnruhModes
  const uModes = unpackUnruhModes([0.62, 1 / (Math.exp(0.62) + 1), -0.62, 1 / (Math.exp(-0.62) + 1)], 10);
  assert.equal(uModes.length, 2);
  assert.ok(Math.abs(uModes[0].T - 1.0) < 1e-12 && Math.abs(uModes[1].T - 1.0) < 1e-12);
  assert.deepEqual(unpackUnruhModes([], 10), []);

  const f64Data = new Float64Array([1.2, 99, 0.6, 99, 0.2, 99]);
  const zData = new Float64Array([0.205, 0.691, 0.104, 1.99]);
  const f32Data = new Float32Array([1, 2, 3, 4, 5, 6]);
  const helpers = createExperimentHelpers({
    Universe: null,
    f32view: (_ptr, len) => f32Data.subarray(0, len),
    f64view: (ptr, len) => (ptr === 100 ? f64Data.subarray(0, len) : zData.subarray(0, len)),
    yieldFrame: async () => {},
  });
  const prof = helpers.readRadialProfile({
    compute_radial_profile: () => 5,
    radial_profile_len: () => 6,
    radial_profile_ptr: () => 100,
  }, 4, 4, 4);
  assert.deepEqual(prof, [[0, 1.2], [1, 0.6], [2, 0.2]]);
  const zb = helpers.readZBranching({
    z_branching_ptr: () => 200,
    z_branching_len: () => 4,
  }, 0.2312);
  assert.deepEqual(zb, [0.205, 0.691, 0.104, 1.99]);
  const vpts = readVortexLinePoints({
    vortex_line_points_ptr: () => 8,
    vortex_line_points_len: () => 6,
  }, (_ptr, len) => f32Data.subarray(0, len));
  assert.deepEqual(Array.from(vpts), [1, 2, 3, 4, 5, 6]);
  assert.notEqual(vpts.buffer, f32Data.buffer, 'readVortexLinePoints must return a detached copy');

  // 3. 4.1.8a & 4.1.8c: phase9Diag guards Infinity and applyLang re-translates #exp-st-${id}
  const diagEl = {
    width: 300,
    height: 120,
    getContext: () => createMockCanvas2D(),
  };
  const expCard = {
    id: 'exp-1',
    querySelector: () => null,
    querySelectorAll: () => [],
  };
  const expSt = {
    id: 'exp-st-1',
    textContent: 'listo',
    dataset: { statusKey: 'exp_done' },
  };
  const { doc } = createMockDocument({
    autoCreate: true,
    elements: { diag: diagEl, 'exp-1': expCard, 'exp-st-1': expSt },
  });
  const prevLang = getLang();
  try {
    await withRestoredGlobals({ document: doc, window: { devicePixelRatio: 1 } }, async () => {
      await withRestoredState(stateMod, () => {
        stateMod.refreshCanvasBindings();
        stateMod.S.diagSeries = { kind: 'emb', title: 'test', t: [0, 1, 2], y: [1e-3, Infinity, 1e-2] };
        assert.equal(pairLab.phase9Diag(0, 0, 140, 100), true, 'phase9Diag must ignore Infinity without failing');

        const prevExpLen = labUi.EXP.length;
        try {
          if (!labUi.EXP.some((e) => e.id === 1)) {
            labUi.addExperiment({ id: 1, title: 'T', desc: 'D', async run() { return { id: 1, rows: [] }; } });
          }
          stateMod.S.activeExpId = null;
          labUi.applyLang('en');
          assert.equal(expSt.textContent, 'done', '4.1.8c: applyLang(en) must re-translate #exp-st-1');
          labUi.applyLang('es');
          assert.equal(expSt.textContent, 'terminado', '4.1.8c: applyLang(es) must re-translate #exp-st-1');
        } finally {
          labUi.EXP.length = prevExpLen;
        }
      });
    });
  } finally {
    setLangState(prevLang);
    stateMod.refreshCanvasBindings();
  }

  // 4. 4.1.7, 4.1.8 & 4.2.2: build.rs UTF-8/reftable, controls/yang-mills/higgs-walls/analog guards & modular test files
  const buildRs = fs.readFileSync(path.join(ROOT, 'build.rs'), 'utf8');
  assert.ok(buildRs.includes('p.to_str()') && buildRs.includes('reftable'), '4.1.7: build.rs must guard UTF-8 paths and watch reftable');
  const controlsSrc = fs.readFileSync(path.join(ROOT, 'js', 'controls.js'), 'utf8');
  assert.ok(controlsSrc.includes('if (!(q > 0))') && controlsSrc.includes('S.lastWarnKey = \'\''), '4.1.8c: #btn-efield q>0 and #color-mode paused warnings');
  const ymSrc = fs.readFileSync(path.join(ROOT, 'js', 'experiments', 'yang-mills.js'), 'utf8');
  assert.ok(ymSrc.includes('withAuxAsync(auxColour(128, 4, 1, c.n)'), '4.1.8b: Exp 32 must yield asynchronously');
  const entrySrc = fs.readFileSync(path.join(ROOT, 'scripts', 'test_frontend.mjs'), 'utf8');
  assert.ok(
    entrySrc.includes('./tests/01_core_ui_i18n.test.mjs') && entrySrc.includes('./tests/04_audit_waves_2026.test.mjs'),
    '4.2.2: test_frontend.mjs must import modular suites from scripts/tests/',
  );
  const ciSrc = fs.readFileSync(path.join(ROOT, '.github', 'workflows', 'ci.yml'), 'utf8');
  assert.ok(ciSrc.includes('scripts/tests/*.test.mjs'), '4.2.2: ci.yml must syntax-check scripts/tests/*.test.mjs');
});

test('Audit Ola 1 (2026-12): Worker cancel/pre-boot, Analog applyScenario(10), CSS ar-1-2, pointer window fallback & CI', async (t) => {
  const { createWorkerClient } = await import('../../js/worker-client.js');
  const { ALLOWED_TASKS, executeAllowedTask } = await import('../../js/worker-tasks.js');
  const stateMod = await import('../../js/state.js');
  const phasesMod = await import('../../js/phases.js');
  const pointerMod = await import('../../js/controls-pointer.js');

  // 1. BUG-11.1: orphaned cancelled background task with preservedBuffers:false must clear hasLiveBuffers;
  //    pre-boot fatal+bootError:true must transparently fall back to main thread;
  //    parametric_resonance and vortex_radial_bdg expose stateless freeFn.
  assert.equal(ALLOWED_TASKS.parametric_resonance.freeFn, 'batch_parametric_resonance');
  assert.equal(ALLOWED_TASKS.vortex_radial_bdg.freeFn, 'batch_vortex_radial_bdg');
  {
    const freeRes = executeAllowedTask(
      null,
      { buffer: new ArrayBuffer(16) },
      'vortex_radial_bdg',
      [2, 9.5, 2],
      {},
      { batch_vortex_radial_bdg: () => new Float64Array([3.17, 0.041]) },
    );
    assert.deepEqual(Array.from(freeRes.out), [3.17, 0.041]);
  }
  {
    let terminated = 0;
    let releaseOrphan = null;
    class OrphanBgWorker {
      constructor() {
        this.onmessage = null;
        this.onerror = null;
        this.onmessageerror = null;
      }
      postMessage(msg) {
        if (msg.type === 'init') return;
        if (msg.method === 'string_breaking_start') {
          queueMicrotask(() => this.onmessage?.({ data: { id: msg.id, ok: true, result: new Float64Array([1]), preservedBuffers: false } }));
        } else if (msg.method === 'sea_inertness') {
          releaseOrphan = () => this.onmessage?.({ data: { id: msg.id, ok: true, result: 0, preservedBuffers: false } });
        }
      }
      terminate() { terminated++; }
    }
    const client = createWorkerClient({
      getWasm: () => ({ memory: { buffer: new ArrayBuffer(64) } }),
      getPlLab: () => ({}),
      resetPlLabBuffers: () => {},
      isCancelled: () => false,
      isBusy: () => false,
      WorkerCtor: OrphanBgWorker,
      idleTerminateMs: 15,
    });
    try {
      // Queue background stateful job before string_breaking_start sets hasLiveBuffers
      const bgP = client.runInWorker('sea_inertness', [0.1], { background: true });
      const fgP = client.runInWorker('string_breaking_start', []);
      // Cancel background job while foreground job is pending -> takes non-terminating branch
      client.cancelBackgroundWork();
      await assert.rejects(bgP, /Cancelled/);
      await fgP;
      // Now orphan completes with preservedBuffers:false (meaning labU.reset_lab_buffers ran)
      releaseOrphan();
      await new Promise((r) => setTimeout(r, 40));
      assert.equal(terminated, 1, 'BUG-11.1: orphaned background completion with preservedBuffers:false must clear hasLiveBuffers and permit idle termination');
    } finally {
      client.dispose();
    }
  }
  {
    let mainCalls = 0;
    class PreBootTrapWorker {
      constructor() {
        this.onmessage = null;
        this.onerror = null;
        this.onmessageerror = null;
      }
      postMessage(msg) {
        if (msg.type === 'init') return;
        queueMicrotask(() => this.onmessage?.({
          data: { id: msg.id, ok: false, fatal: true, bootError: true, error: 'WASM boot trap' },
        }));
      }
      terminate() {}
    }
    const client = createWorkerClient({
      getWasm: () => ({ memory: { buffer: new ArrayBuffer(64) } }),
      getPlLab: () => ({
        pair_rate_decay_window: () => { mainCalls++; return 42; },
      }),
      resetPlLabBuffers: () => {},
      isCancelled: () => false,
      isBusy: () => false,
      WorkerCtor: PreBootTrapWorker,
    });
    try {
      const val = await client.runInWorker('pair_rate_decay_window', [0.1]);
      assert.equal(val, 42);
      assert.equal(mainCalls, 1, 'W-2: pre-boot fatal+bootError:true must fall back transparently to main thread');
    } finally {
      client.dispose();
    }
  }

  // 2. BUG-11.2: applyScenario(10) must preserve Analog Gravity S.spf (50) and o-g label
  {
    const { doc, getEl } = createMockDocument({ autoCreate: true });
    getEl('an-setup').value = '0';
    getEl('s-spf').value = '4';
    getEl('o-spf').textContent = '4';
    getEl('s-m').value = '0.5';
    getEl('o-m').textContent = '0.500';
    getEl('s-g').value = '0.1';
    getEl('o-g').textContent = '0.100';
    getEl('grid').options = [{ value: '2d-512', dataset: {} }];
    getEl('grid').value = '2d-512';
    const mockU = {
      width: () => 512,
      height: () => 512,
      depth: () => 1,
      dim: () => 2,
      channels: () => 4,
      scenario: () => 10,
      gauge_group: () => 1,
      higgs_mode: () => 0,
      em_mode: () => 0,
      mass: () => 1.4,
      g: () => -0.00303,
      e_max: () => 1.0,
      alpha: () => 0,
      capacity: () => 0,
      gravity_mode: () => 0,
      expansion_active: () => false,
      gravity_gamma: () => 0,
      set_scenario_bare: () => {},
      set_scenario: () => {},
      set_render_mode: () => {},
      set_em: () => {},
      set_field_substeps: () => {},
      set_higgs: () => {},
      set_analog_setup: () => {},
      strip_info: () => new Float64Array([512, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.4]),
      take_message: () => '',
    };
    await withRestoredGlobals({ document: doc, window: { devicePixelRatio: 1 } }, async () => {
      await withRestoredState(stateMod, () => {
        stateMod.S.u = mockU;
        stateMod.S.grid = '2d-512';
        stateMod.S.dim = 2;
        stateMod.S.W = 512;
        stateMod.S.H = 512;
        stateMod.S.D = 1;
        stateMod.S.labRunning = true; // skip background probe timer
        const ok = phasesMod.applyScenario(10, true);
        assert.equal(ok, true);
        assert.equal(stateMod.S.spf, 50, 'BUG-11.2: applyScenario(10) must preserve S.spf = 50 for setup 0');
        assert.equal(getEl('o-spf').textContent, '50');
        assert.match(getEl('o-g').textContent, /perfil g\(x\)|g\(x\) profile/, 'BUG-11.2: o-g must show profile label');
      });
    });
  }

  // 3. BUG-11.4: window pointerup fallback clears stuck drag when setPointerCapture throws, and Inspect deselects on empty click
  {
    const winListeners = new Map();
    const mockWin = {
      devicePixelRatio: 1,
      addEventListener(type, fn) {
        if (!winListeners.has(type)) winListeners.set(type, new Set());
        winListeners.get(type).add(fn);
      },
      removeEventListener(type, fn) {
        winListeners.get(type)?.delete(fn);
      },
      dispatch(type, ev) {
        for (const fn of Array.from(winListeners.get(type) || [])) fn(ev);
      },
    };
    const { doc, getEl } = createMockDocument({ autoCreate: true });
    const viewEl = getEl('view');
    viewEl.getBoundingClientRect = () => ({ left: 0, top: 0, width: 128, height: 128 });
    viewEl.setPointerCapture = () => { throw new Error('capture unsupported'); };
    viewEl.hasPointerCapture = () => false;
    await withRestoredGlobals({ document: doc, window: mockWin }, async () => {
      await withRestoredState(stateMod, () => {
        stateMod.refreshCanvasBindings();
        stateMod.S.u = {
          soliton_at: () => -1,
          gauge_group: () => 1,
          higgs_mode: () => 0,
        };
        stateMod.S.W = 128;
        stateMod.S.H = 128;
        stateMod.S.D = 1;
        stateMod.S.dim = 2;
        stateMod.S.scenario = 0;
        stateMod.S.tool = 'inject';
        pointerMod.bindPointerAndResizeControls(() => {});
        viewEl.dispatchEvent({ type: 'pointerdown', button: 0, pointerId: 7, clientX: 64, clientY: 64, shiftKey: false, altKey: false });
        assert.equal(stateMod.S.pointerId, 7);
        assert.ok(stateMod.S.pointer !== null);
        // Release pointer on window (simulating release outside #view after capture failure)
        mockWin.dispatch('pointerup', { pointerId: 7 });
        assert.equal(stateMod.S.pointerId, null, 'BUG-11.4: window pointerup must release stuck pointerId');
        assert.equal(stateMod.S.pointer, null, 'BUG-11.4: window pointerup must clear stuck S.pointer');

        // Inspect deselect on empty space
        stateMod.S.tool = 'inspect';
        stateMod.S.solCount = 1;
        stateMod.S.inspectId = 42;
        viewEl.dispatchEvent({ type: 'pointerdown', button: 0, pointerId: 8, clientX: 10, clientY: 10, shiftKey: false, altKey: false });
        assert.equal(stateMod.S.inspectId, null, 'BUG-11.4: clicking empty space in Inspect mode must clear S.inspectId');
      });
    });
    stateMod.refreshCanvasBindings();
  }

  // 4. BUG-11.3 & SEC-05: CSS .ar-1-2 definite width & CI SIGPIPE/MSRV/Pages hardening
  const cssSrc = fs.readFileSync(path.join(ROOT, 'styles', 'main.css'), 'utf8');
  assert.match(cssSrc, /#canvas-wrap\.ar-1-2\s*\{[^}]*width:\s*min\(/, 'BUG-11.3: .ar-1-2 must declare a definite width so it never collapses to 0x0');
  assert.match(cssSrc, /#canvas-wrap\.ar-7-4\s*\{[^}]*max-height:\s*76vh/, 'BUG-11.3: wide aspect classes must expand past 76vh width cap');
  const ciSrc = fs.readFileSync(path.join(ROOT, '.github', 'workflows', 'ci.yml'), 'utf8');
  assert.ok(!ciSrc.includes('| grep -Eq'), 'SEC-05: ci.yml must avoid printf | grep -Eq SIGPIPE hazard under pipefail');
  assert.ok(ciSrc.includes('cargo check --locked --all-targets'), 'SEC-05: msrv-check must check --all-targets');
  assert.ok(ciSrc.includes('needs: [ detect-changes, rust-tests, msrv-check, python-independent-verification, wasm-build-and-pages ]'), 'SEC-05: deploy-pages must depend on msrv-check');
  assert.ok(ciSrc.includes("needs.detect-changes.outputs.full_rust == 'true'"), 'SEC-05: workflow_dispatch Pages deploy must require full_rust');

  // 5. WASM runtime check for new stateless batch exports
  await t.test('WASM stateless batch_parametric_resonance & batch_vortex_radial_bdg', async (st) => {
    if (!hasWasmOrFail(st)) return;
    const { mod: pkgMod } = await ensureWasmInit();
    const pr = Array.from(pkgMod.batch_parametric_resonance(1.4, -0.01, 0.5, 1, 256, 0));
    assert.equal(pr.length, 5);
    assert.ok(pr.every(Number.isFinite));
    const bdg = Array.from(pkgMod.batch_vortex_radial_bdg(2, 9.5, 2));
    assert.equal(bdg.length, 2);
    assert.ok(Math.abs(bdg[0] - 3.17) < 0.05 && bdg[1] > 0.03);
  });
});

test('Audit Ola 2 (2026-12): build_wasm quote-aware TOML/finally/atomic swap & ARCH-01 hasWasmOrFail(t) coverage', async () => {
  const { parseTomlWasmOptFlags } = await import('../build_wasm.mjs');

  // 1. Quote-aware TOML parser handles multi-line arrays, comments, and escapes, and rejects malformed/bracket-smuggled flags
  const okToml = `
    [package.metadata.wasm-pack.profile.release]
    wasm-opt = [
      "-Os", # size opt
      '--enable-simd',
      "--enable-bulk-memory",
    ]
  `;
  assert.deepEqual(parseTomlWasmOptFlags(okToml), ['-Os', '--enable-simd', '--enable-bulk-memory']);

  const badBracketSmuggle = `
    [package.metadata.wasm-pack.profile.release]
    wasm-opt = ["-Os", "--bad]flag"]
  `;
  assert.throws(() => parseTomlWasmOptFlags(badBracketSmuggle), /Disallowed wasm-opt flag/);

  const badTrailing = `
    [package.metadata.wasm-pack.profile.release]
    wasm-opt = ["-Os"] garbage
  `;
  assert.throws(() => parseTomlWasmOptFlags(badTrailing), /Unexpected trailing tokens/);

  const badUnquoted = `
    [package.metadata.wasm-pack.profile.release]
    wasm-opt = [-Os]
  `;
  assert.throws(() => parseTomlWasmOptFlags(badUnquoted), /Expected quoted string/);

  const badEmpty = `
    [package.metadata.wasm-pack.profile.release]
    wasm-opt = ["-Os", ""]
  `;
  assert.throws(() => parseTomlWasmOptFlags(badEmpty), /Invalid wasm-opt flag/);

  // 2. build_wasm.mjs avoids process.exit() inside catch, swaps pkg/ directory atomically, and checks realpathSync
  const bwSrc = fs.readFileSync(path.join(ROOT, 'scripts', 'build_wasm.mjs'), 'utf8');
  assert.ok(!/catch\s*\([^)]*\)\s*\{[^}]*process\.exit\(/.test(bwSrc), 'BUG-12: build_wasm.mjs catch must set process.exitCode so finally cleans stageDir');
  assert.ok(bwSrc.includes('backupDir'), 'BUG-12: build_wasm.mjs must swap pkg/ atomically at directory level');
  assert.ok(bwSrc.includes('realpathSync'), 'BUG-12: build_wasm.mjs must resolve symlinks with realpathSync for direct CLI detection');

  // 3. ARCH-01: Zero argument-less calls to hasWasmOrFail remain in scripts/tests/*.mjs
  const testDir = path.join(ROOT, 'scripts', 'tests');
  const bareCallRe = /\bhasWasmOrFail\(\s*\)/;
  for (const name of fs.readdirSync(testDir)) {
    if (!name.endsWith('.mjs')) continue;
    const lines = fs.readFileSync(path.join(testDir, name), 'utf8').split(/\r?\n/);
    for (let idx = 0; idx < lines.length; idx++) {
      const code = lines[idx].replace(/\/\/.*$/, '');
      if (bareCallRe.test(code)) {
        assert.fail(`ARCH-01: bare hasWasmOrFail call at scripts/tests/${name}:${idx + 1} (must pass test context t)`);
      }
    }
  }
});

test('Audit Ola 3 (2026-12): PERF-01..03 60fps UI throttling, static AnalogBatch idle, & Singleton peakFreq', async () => {
  // 1. PERF-06 (JS): peakFreq with Singleton trigonometric recurrence accurately recovers tiny & mid frequencies
  for (const [wTrue, N, dc] of [[0.025, 2048, 250.0], [1.234, 512, -42.5]]) {
    const ys = Array.from({ length: N }, (_, n) => dc + 1.5 * Math.cos(wTrue * n + 0.4));
    const est = peakFreq(ys, Math.max(0.002, wTrue * 0.5), wTrue * 1.5);
    assert.ok(Math.abs(est - wTrue) < 1e-4, `PERF-06 peakFreq(w=${wTrue}) drifted: got ${est}`);
  }

  const { doc: mockDoc, getEl } = createMockDocument({ autoCreate: true });
  await withRestoredGlobals({
    document: mockDoc,
    window: { devicePixelRatio: 1, location: { search: '' } },
    ImageData: class MockImageData {
      constructor(data, width, height) { this.data = data; this.width = width; this.height = height; }
    },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
  }, async () => {
    const stateMod = await import('../../js/state.js');
    const hudMod = await import('../../js/hud.js');
    const uniMod = await import('../../js/universe.js');
    const renderMod = await import('../../js/render.js');
    const controlsMod = await import('../../js/controls.js');

    stateMod.refreshCanvasBindings();
    await withRestoredState(stateMod, async () => {
      // 2. PERF-01: updateHUD() does not defeat refreshAnalysis() 60-frame throttle for 2D FFT dirac_band_population
      let stepNow = 10;
      let bandPopCalls = 0;
      const uHud = {
        time_step: () => stepNow,
        total_norm: () => 1.0,
        max_density: () => 0.25,
        ipr: () => 1.5,
        em_mode: () => 1,
        em_q: () => 0.5,
        em_kappa: () => 0.25,
        field_substeps: () => 1,
        gauss_residual: () => 0,
        em_e_rms: () => 0,
        em_energy: () => 0,
        center_of_mass: () => 4,
        dirac_spin: () => 0,
        higgs_mode: () => 0,
        gauge_group: () => 1,
        gravity_mode: () => 0,
        capacity: () => 0,
        capacity_activity: () => 0,
        capacity_last_iterations: () => 0,
        e_max: () => 1,
        g: () => 0.1,
        effective_mass: () => 0.5,
        mass: () => 0.5,
        alpha: () => 0.5,
        dirac_band_population: () => { bandPopCalls++; return 0.72; },
        analyze_solitons: () => 0,
        compute_power_spectrum() {},
        spectrum_len: () => 0,
        soliton_count: () => 0,
      };
      Object.assign(stateMod.S, {
        u: uHud, W: 8, H: 8, D: 1, dim: 2, nc: 2, scenario: 2,
        diracBandPop: NaN, diracBandPopStep: -1,
        an: null, crashed: false, busy: false, labRunning: false, plBusy: false,
      });
      hudMod.updateHUD();
      assert.equal(bandPopCalls, 1, 'PERF-01: initial updateHUD populates diracBandPop once');
      stepNow = 20;
      hudMod.updateHUD();
      stepNow = 30;
      hudMod.updateHUD();
      assert.equal(bandPopCalls, 1, 'PERF-01: advancing time_step must NOT re-trigger 2D FFT inside updateHUD');
      hudMod.refreshAnalysis(true);
      assert.equal(bandPopCalls, 2, 'PERF-01: explicit refreshAnalysis(true) refreshes dirac_band_population');

      // 3. PERF-02: trusted slider input on applyCap/applyEM/applyYukawa/applyGravity preserves markLiveDirty (diagDirty=false)
      //    and emDefaults() batches into a single set_em call.
      let setEmCalls = 0;
      const uCtrl = {
        set_capacity() {},
        set_em() { setEmCalls++; },
        set_field_substeps() {},
        set_yukawa() {},
        set_gravity() {},
        gauge_group: () => 1,
        em_mode: () => 1,
        higgs_mode: () => 0,
        gravity_mode: () => 0,
        set_gauge_group() {},
        field_substeps: () => 4,
        em_q: () => 0.4,
        em_kappa: () => 0.25,
        take_message: () => '',
      };
      Object.assign(stateMod.S, {
        u: uCtrl, W: 16, H: 16, D: 1, dim: 2, nc: 4, scenario: 0,
        diagDirty: false, diagPending: false, spectrumDirty: false, spectrumPending: false, dirty: false,
      });
      getEl('s-cap').value = '0.2';
      getEl('s-emax').value = '1.0';
      getEl('s-q').value = '0.5';
      getEl('s-cgam').value = '1.0';
      getEl('s-subs').value = '4';
      getEl('em-mode').value = '1';
      getEl('s-yy').value = '0.4';
      getEl('s-yv').value = '1.0';
      getEl('s-ymh').value = '0.35';
      getEl('y-mode').value = '2';
      getEl('g-mode').value = '1';
      getEl('s-gamma-g').value = '-3';

      for (const [id, fn] of [
        ['s-cap-t', (v, live) => uniMod.applyCap(live)],
        ['s-q-t', (v, live) => uniMod.applyEM(live)],
        ['s-yy-t', (v, live) => uniMod.applyYukawa(live)],
        ['s-gg-t', (v, live) => uniMod.applyGravity(live)],
      ]) {
        const el = getEl(id);
        el.value = '0.5';
        controlsMod.bindSlider(id, fn, 2, true);
        stateMod.S.diagDirty = false;
        stateMod.S.diagPending = false;
        el.dispatchEvent({ type: 'input', isTrusted: true });
        assert.equal(stateMod.S.diagDirty, false, `PERF-02: trusted drag on ${id} must NOT force sync diagDirty`);
        assert.equal(stateMod.S.diagPending, true, `PERF-02: trusted drag on ${id} must mark diagPending`);
        el.dispatchEvent({ type: 'change', isTrusted: true });
        assert.equal(stateMod.S.diagDirty, true, `PERF-02: change release on ${id} must flush diagDirty`);
      }

      setEmCalls = 0;
      uniMod.emDefaults();
      assert.equal(setEmCalls, 1, 'PERF-02: emDefaults() must batch slider updates into a single set_em() call');

      // 4. PERF-03: static AnalogBatch stays idle at 0 FPS when unpaused, and paused single markLiveDirty flushes in 2 frames
      Object.assign(stateMod.S, {
        scenario: 10, an: { setup: 1 }, paused: false, dirty: false, overlayDirty: false,
        diagDirty: false, spectrumDirty: false, diagPending: false, spectrumPending: false,
        pointer: null, autoSpec: null, crashed: false,
      });
      assert.equal(renderMod.shouldKeepLoopRunning(), false, 'PERF-03: static AnalogBatch setup=1 must stay idle (0 FPS) even when unpaused');
      stateMod.S.an = { setup: 4 };
      assert.equal(renderMod.shouldKeepLoopRunning(), false, 'PERF-03: static AnalogBatch setup=4 must stay idle (0 FPS) even when unpaused');
      stateMod.S.an = { setup: 0 };
      assert.equal(renderMod.shouldKeepLoopRunning(), true, 'PERF-03: dynamic AnalogStrip setup=0 still runs when unpaused');

      // Paused single markLiveDirty() flushes immediately on frame 2 without spinning 29 idle frames
      const fakeMem = new ArrayBuffer(1024);
      stateMod.setWasm({ memory: { buffer: fakeMem } });
      let specFlushCalls = 0;
      const uFlush = {
        ...uHud,
        em_mode: () => 0,
        render_rgba() {},
        get_image_ptr: () => 16,
        get_image_len: () => 16,
        width: () => 2,
        height: () => 2,
        depth: () => 1,
        compute_power_spectrum() { specFlushCalls++; },
      };
      Object.assign(stateMod.S, {
        u: uFlush, W: 2, H: 2, D: 1, dim: 2, nc: 4, scenario: 0, an: null,
        paused: true, pointer: null, frame: 0, lastDiagStep: 0, lastSpectrumStep: 0, lastAnalysedStep: 0,
        dirty: false, overlayDirty: false, diagDirty: false, spectrumDirty: false,
        diagPending: false, spectrumPending: false,
        memBuf: null, imageData: null, imgPtr: 0, imgW: 0, imgH: 0,
      });
      getEl('pop-table').querySelector = (sel) => getEl(`pop-${sel}`);
      stateMod.markLiveDirty();
      renderMod.frame(1000); // frame 1: repaints image, keeps diagPending/spectrumPending true
      assert.equal(stateMod.S.crashed, false);
      assert.equal(stateMod.S.dirty, false);
      assert.equal(stateMod.S.diagPending, true);
      assert.equal(renderMod.shouldKeepLoopRunning(), true, 'PERF-03: loop stays awake for 1 more frame to flush pending');
      renderMod.frame(1016); // frame 2: idle paused frame -> immediately flushes pending
      assert.equal(stateMod.S.crashed, false);
      assert.equal(stateMod.S.diagPending, false, 'PERF-03: paused idle frame 2 must flush diagPending immediately');
      assert.equal(stateMod.S.spectrumPending, false, 'PERF-03: paused idle frame 2 must flush spectrumPending immediately');
      assert.equal(specFlushCalls, 1, 'PERF-03: paused idle frame 2 runs spectrum once and stops');
      assert.equal(renderMod.shouldKeepLoopRunning(), false, 'PERF-03: loop must stop cleanly after frame 2 (no 29-frame spin)');
    });
    stateMod.refreshCanvasBindings();
  });
});

test('Audit Ola 4 (2026-12): a11y landmarks/scope/bounds, bindPreBootUI idempotency, atomic ensureViews, lockUiAfterCrash, clearSolitons, deterministic Exps 53/85 & research-batch feature', async () => {
  // 1. HTML/CSS a11y: <section id="lab"> inside <main>, #lab grid-column: 1 / -1, all number inputs have min & max
  const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  const mainOpen = html.indexOf('<main>');
  const mainClose = html.indexOf('</main>');
  const labOpen = html.indexOf('<section id="lab"');
  const labClose = html.indexOf('</section>', labOpen);
  assert.ok(mainOpen >= 0 && labOpen > mainOpen && labClose < mainClose, 'Ola 4 a11y: <section id="lab"> must live inside <main>');

  const numInputs = html.match(/<input\b[^>]*type="number"[^>]*>/g) || [];
  assert.ok(numInputs.length >= 10);
  for (const tag of numInputs) {
    assert.ok(tag.includes('min=') && tag.includes('max='), `Ola 4 a11y: number input missing min/max: ${tag}`);
  }

  const css = fs.readFileSync(path.join(ROOT, 'styles', 'main.css'), 'utf8');
  assert.match(css, /#lab\s*\{[^}]*grid-column:\s*1\s*\/\s*-1/, 'Ola 4 a11y: #lab inside grid <main> must span 1 / -1');

  // 2. Rust modularization & Cargo feature gate presence
  const cargoToml = fs.readFileSync(path.join(ROOT, 'Cargo.toml'), 'utf8');
  assert.ok(cargoToml.includes('default = ["research-batch"]'), 'Ola 4 ARCH-02: Cargo.toml must declare default research-batch feature');
  assert.ok(cargoToml.includes('required-features = ["research-batch"]'), 'Ola 4 ARCH-02: qsu_cli must require research-batch');
  for (const sub of ['mod.rs', 'vacuum.rs', 'wigner.rs', 'reverse_physics.rs']) {
    assert.ok(fs.existsSync(path.join(ROOT, 'src', 'open_quantum', sub)), `Ola 4 ARCH-02: missing src/open_quantum/${sub}`);
  }

  // 3. Zero Math.random() in Exps 53 and 85 & deterministic uniformRng
  const exp53Src = fs.readFileSync(path.join(ROOT, 'js', 'experiments', 'dirac3d-weyl-light.js'), 'utf8');
  const exp85Src = fs.readFileSync(path.join(ROOT, 'js', 'experiments', 'sm-pairs.js'), 'utf8');
  assert.ok(!exp53Src.includes('Math.random('), 'Ola 4: Exp 53 must use deterministic uniformRng');
  assert.ok(!exp85Src.includes('Math.random('), 'Ola 4: Exp 85 must use deterministic seed');
  const utilsMod = await import('../../js/utils.js');
  const r1 = utilsMod.uniformRng(53);
  const r2 = utilsMod.uniformRng(53);
  assert.deepEqual([r1(), r1(), r1()], [r2(), r2(), r2()], 'Ola 4: uniformRng(seed) must be strictly deterministic');

  // 4. Behavioral UI tests: bindPreBootUI idempotency, scope="col", atomic ensureViews, lockUiAfterCrash, clearSolitons, takeTranslatedWasmMessage
  const { doc: mockDoc, getEl } = createMockDocument({ autoCreate: true });
  const filterBtn = mockDoc.createElement('button');
  filterBtn.className = 'filter-btn';
  filterBtn.dataset.filter = 'all';
  const popSortBtn = mockDoc.createElement('button');
  const langBtn = mockDoc.createElement('button');
  langBtn.dataset.lang = 'en';
  const prevQsa = mockDoc.querySelectorAll;
  mockDoc.querySelectorAll = (sel) => {
    if (sel === '#exp-toolbar .filter-btn') return [filterBtn];
    if (sel === '#pop-table thead button') return [popSortBtn];
    if (sel === '#lang-seg button') return [langBtn];
    return prevQsa.call(mockDoc, sel);
  };

  await withRestoredGlobals({
    document: mockDoc,
    window: { devicePixelRatio: 1, location: { search: '' }, matchMedia: () => ({ matches: false }) },
    ImageData: class MockImageData {
      constructor(data, width, height) {
        if (width === 999) throw new Error('Simulated ImageData failure');
        this.data = data;
        this.width = width;
        this.height = height;
      }
    },
  }, async () => {
    const stateMod = await import('../../js/state.js');
    const controlsMod = await import('../../js/controls.js');
    const hudMod = await import('../../js/hud.js');
    const labUiMod = await import('../../js/lab-ui.js');
    const i18nMod = await import('../../js/i18n.js');

    const prevLang = i18nMod.getLang();
    await withRestoredState(stateMod, async () => {
      // 4a. bindPreBootUI idempotency on same document: calling twice must not double-append experiment cards or listeners
      const expsEl = getEl('exps');
      expsEl.children = [];
      controlsMod.bindPreBootUI();
      const firstCount = expsEl.children.length;
      assert.equal(firstCount, 143, 'Ola 4: first bindPreBootUI registers 143 experiment cards');
      controlsMod.bindPreBootUI();
      assert.equal(expsEl.children.length, firstCount, 'Ola 4: second bindPreBootUI on same document must be a no-op');

      // 4b. scope="col" on dynamic <th> in updatePopulation() and renderResult()
      const popThead = getEl('pop-thead');
      const popTbody = getEl('pop-tbody');
      getEl('pop-table').querySelector = (s) => (s === 'thead' ? popThead : popTbody);
      hudMod.updatePopulation(true);
      const popThs = popThead.children[0]?.children || [];
      assert.ok(popThs.length > 0 && popThs.every((th) => th.scope === 'col'), 'Ola 4 a11y: pop-table <th> must set scope="col"');

      const resBox = mockDoc.createElement('div');
      labUiMod.renderResult(resBox, { rows: [{ label: 'x', pred: '1', meas: '1', ok: true }] });
      const resThs = resBox.children[0]?.children[0]?.children[0]?.children || [];
      assert.equal(resThs.length, 4);
      assert.ok(resThs.every((th) => th.scope === 'col'), 'Ola 4 a11y: experiment result <th> must set scope="col"');

      // 4c. ensureViews() atomic commit: error in ImageData leaves S.memBuf/S.imgPtr/S.imgW untouched
      const bufA = new ArrayBuffer(1024);
      const bufB = new ArrayBuffer(1024 * 1024 * 8);
      stateMod.setWasm({ memory: { buffer: bufB } });
      Object.assign(stateMod.S, {
        u: { get_image_ptr: () => 16, get_image_len: () => 999 * 2 * 4 },
        W: 999, H: 2, memBuf: bufA, imgPtr: 0, imgW: 4, imgH: 4, imageData: null,
      });
      assert.throws(() => stateMod.ensureViews(), /Simulated ImageData failure/);
      assert.equal(stateMod.S.memBuf, bufA, 'Ola 4: failed ensureViews must not poison S.memBuf');
      assert.equal(stateMod.S.imgW, 4, 'Ola 4: failed ensureViews must not poison S.imgW');

      // 4d. clearSolitons() & takeTranslatedWasmMessage()
      stateMod.S.sol = [{ id: 1 }];
      stateMod.S.solCount = 1;
      const v0 = stateMod.S.solVersion;
      stateMod.clearSolitons();
      assert.equal(stateMod.S.sol.length, 0);
      assert.equal(stateMod.S.solCount, 0);
      assert.equal(stateMod.S.solVersion, v0 + 1);
      stateMod.clearSolitons();
      assert.equal(stateMod.S.solVersion, v0 + 1, 'Ola 4: clearSolitons on empty list must not bump solVersion');

      i18nMod.setLangState('en');
      const translated = stateMod.takeTranslatedWasmMessage({
        take_message: () => 'El escenario del modelo estándar es 3D.',
      });
      assert.match(translated, /Standard Model scenario requires 3D/i, 'Ola 4: takeTranslatedWasmMessage translates to EN');

      // 4e. lockUiAfterCrash disables filter buttons, pop sort buttons, cancel buttons, and #view pointer events
      filterBtn.disabled = false;
      popSortBtn.disabled = false;
      getEl('btn-exp-cancel').disabled = false;
      const viewEl = getEl('view');
      viewEl.style = {};
      stateMod.haltWithFatalError(new Error('Simulated fatal'));
      assert.equal(filterBtn.disabled, true, 'Ola 4: lockUiAfterCrash must disable filter buttons');
      assert.equal(popSortBtn.disabled, true, 'Ola 4: lockUiAfterCrash must disable population sort buttons');
      assert.equal(getEl('btn-exp-cancel').disabled, true, 'Ola 4: lockUiAfterCrash must disable cancel buttons');
      assert.equal(viewEl.style.pointerEvents, 'none', 'Ola 4: lockUiAfterCrash must disable #view pointer events');
    });
    i18nMod.setLangState(prevLang);
  });
});
