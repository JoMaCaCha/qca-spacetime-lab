// Modular frontend test suite (03_audit_olas_2025_2026.test.mjs)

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

test('Ola 1 P0/P1 WASM regressions: Pair Lab string_breaking keepBuffers, Exp 82 SM 128x128x4, Exp 101 2D/3D, Exp 104 Rd<=28 & copy_em_from', async (t) => {
  const { ALLOWED_TASKS } = await import('../../js/worker-tasks.js');
  const { createWorkerClient } = await import('../../js/worker-client.js');

  // 1. Stateful string_breaking tasks preserve buffers until string_breaking_pairs / reset_lab_buffers
  assert.equal(ALLOWED_TASKS.string_breaking_start.keepBuffers, true);
  assert.equal(ALLOWED_TASKS.string_breaking_step.keepBuffers, true);
  assert.ok(!ALLOWED_TASKS.string_breaking_pairs.keepBuffers);
  assert.equal(ALLOWED_TASKS.reset_lab_buffers.mode, 'void');

  if (!hasWasmOrFail(t)) return;
  const { mod, wasm } = await ensureWasmInit();

  // 1b. End-to-end string_breaking session via worker-client main-thread fallback (exercises finally reset logic)
  const prevWorker = globalThis.Worker;
  globalThis.Worker = undefined;
  const labU = new mod.QuantumSpacetimeUniverse(8, 8, 1, 0.5, 0.0, 1);
  let resetCalls = 0;
  try {
    const client = createWorkerClient({
      getWasm: () => wasm,
      getPlLab: () => labU,
      resetPlLabBuffers: () => {
        resetCalls++;
        labU.reset_lab_buffers();
      },
      isBusy: () => false,
      isCancelled: () => false,
      getCancelMessage: () => 'cancelled',
      onFatal: (err) => { throw err; },
    });
    const info = await client.runInWorker('string_breaking_start', [32, 0.3, 0.5, 0.4, 12]);
    assert.ok(info instanceof Float64Array && info[0] === 32);
    assert.equal(resetCalls, 0, 'string_breaking_start must not wipe ring buffers');
    const s1 = await client.runInWorker('string_breaking_step', [4]);
    assert.equal(resetCalls, 0, 'string_breaking_step must preserve ring buffers');
    assert.equal(s1.out.length, 5);
    assert.equal(s1.profiles.length, 64);
    assert.ok(Math.abs(s1.out[0]) > 0.05, `Expected non-zero inner E, got ${s1.out[0]}`);
    assert.ok(s1.profiles.some((v) => Math.abs(v) > 0.05), 'Expected non-zero E(x)/n(x) profile');
    const s2 = await client.runInWorker('string_breaking_step', [12]);
    assert.equal(s2.out.length, 5);
    assert.equal(s2.profiles.length, 64);
    assert.ok(Number.isFinite(s2.out[4]) && s2.out[4] > 0);
    const pairs = await client.runInWorker('string_breaking_pairs', []);
    assert.equal(resetCalls, 1, 'string_breaking_pairs must release buffers once done');
    assert.ok(pairs instanceof Float64Array && pairs.length === 2 && Number.isFinite(pairs[0]));
  } finally {
    globalThis.Worker = prevWorker;
    labU.free();
  }

  // 2. Exp 82: 128x128x4 (65,536 cells) Standard Model succeeds in WASM; 48^3 (> 65,536) stays safely capped
  {
    const u82 = new mod.QuantumSpacetimeUniverse(128, 128, 4, 0.5, 0.0, 1);
    try {
      u82.set_scenario(6);
      assert.equal(u82.scenario(), 6, `Expected scenario 6 on 128x128x4, msg=${u82.take_message()}`);
      u82.set_scenario_sm(1, true, false, 0.6, 0.4, 0.8);
      assert.equal(u82.take_message(), '');
      u82.set_yukawa_sm(0, 0, 0);
      u82.set_sm_bosons_dynamic(false);
      u82.inject_sm_packet(1, 20, 64, 2, 12, 0.3, 0, 0, 0);
      assert.ok(u82.species_norm(1) > 0.99, `Expected unit e_L packet norm, got ${u82.species_norm(1)}`);
    } finally {
      u82.free();
    }
    const uBig = new mod.QuantumSpacetimeUniverse(48, 48, 48, 0.5, 0.0, 1);
    try {
      uBig.set_scenario(6);
      assert.equal(uBig.scenario(), 0, '48^3 (> 65,536) must stay capped in WASM');
      assert.ok(uBig.take_message().length > 0, 'Rejected SM transition must set a diagnostic message');
    } finally {
      uBig.free();
    }
    // 2b. scenarioUniverse({ strict: true }) must throw instead of silently returning scenario 0
    const stateMod = await import('../../js/state.js');
    const univMod = await import('../../js/universe.js');
    const { doc } = createMockDocument();
    await withRestoredGlobals({ document: doc }, async () => {
      await withRestoredState(stateMod, async () => {
        try {
          assert.throws(
            () => univMod.scenarioUniverse('3d-48', 6, { strict: true }),
            /65[ ,]536|escenario 6|scenario 6/i,
          );
        } finally {
          if (stateMod.S.u && typeof stateMod.S.u.free === 'function') {
            try { stateMod.S.u.free(); } catch (_) { /* ignore */ }
          }
        }
      });
    });
  }

  // 3. Exp 101 & Exp 104: parametric_resonance (2D/3D) and vortex_radial_bdg (R/xi = 19.3, 24.1) in WASM
  {
    const uAn = new mod.QuantumSpacetimeUniverse(16, 1, 1, 0.5, 0.0, 1);
    try {
      const pr2d = Array.from(uAn.parametric_resonance(1.4, -0.01, 0.5, 2, 1024, 0));
      assert.ok(Math.abs(pr2d[4] - 0.012) < 0.003, `Exp 101 2D m=1.4 failed in WASM: ${pr2d[4]}`);
      const pr3d = Array.from(uAn.parametric_resonance(1.4, -0.01, 0.5, 3, 96, 0));
      assert.ok(Math.abs(pr3d[4] - 0.041) < 0.01, `Exp 101 3D m=1.4 failed in WASM: ${pr3d[4]}`);

      const bdg19 = Array.from(new Float64Array(wasm.memory.buffer, uAn.vortex_radial_bdg(2, 19.3, 2), uAn.vortex_radial_bdg_len()));
      assert.ok(Math.abs(bdg19[1] - 0.017) < 0.005, `Exp 104 R/xi=19.3 failed in WASM: ${bdg19[1]}`);
      const bdg24 = Array.from(new Float64Array(wasm.memory.buffer, uAn.vortex_radial_bdg(2, 24.1, 2), uAn.vortex_radial_bdg_len()));
      assert.ok(bdg24[1] < 0.005, `Exp 104 R/xi=24.1 failed in WASM: ${bdg24[1]}`);
    } finally {
      uAn.free();
    }
  }

  // 4. P0-4: copy_em_from after scenario switch (static EM -> Dirac 2D & dynamic EM -> bare SM) must not trap
  {
    const a = new mod.QuantumSpacetimeUniverse(16, 16, 1, 0.5, 0.0, 1);
    const b = new mod.QuantumSpacetimeUniverse(16, 16, 1, 0.5, 0.0, 1);
    try {
      a.set_em(1, 0.2, 0.25);
      a.set_scenario(2);
      b.copy_em_from(a);
    } finally {
      a.free();
      b.free();
    }
    const c = new mod.QuantumSpacetimeUniverse(8, 8, 8, 0.5, 0.0, 1);
    const d = new mod.QuantumSpacetimeUniverse(8, 8, 8, 0.5, 0.0, 1);
    try {
      c.set_em(2, 0.2, 0.25);
      c.set_scenario_bare(6);
      d.copy_em_from(c);
    } finally {
      c.free();
      d.free();
    }
  }
});

test('Ola 2 P1 regressions: UI state/crash guards, non-cubic 3D guards, capacity_pass DoS cap, gaussian_open & bosons message hygiene', async (t) => {
  const stateMod = await import('../../js/state.js');
  const controlsSrc = fs.readFileSync(path.join(ROOT, 'js', 'controls.js'), 'utf8');
  const hudSrc = fs.readFileSync(path.join(ROOT, 'js', 'hud.js'), 'utf8');

  // 1. P1-8: bindBusyButton nests try/finally around onFinally & setBusy(false); non-cubic 3D guards use volume/per-axis centers
  assert.ok(controlsSrc.includes('if (onFinally) onFinally(state);') && controlsSrc.includes('setBusy(false);'));
  assert.ok(controlsSrc.includes('S.W * S.H * S.D > 48 ** 3'), 'gauge-group must check 3D volume, not S.W');
  assert.ok(controlsSrc.includes('S.W * S.H * S.D > 32 ** 3'), 'dirac-colour must check 3D volume, not S.W');
  assert.ok(controlsSrc.includes('S.W * S.H * S.D > 24 ** 3'), 'btn-sm-apply must check 3D volume, not S.W');
  assert.ok(controlsSrc.includes('S.u.seed_thooft_polyakov(S.W / 2 - 0.5, S.H / 2 - 0.5, S.D / 2 - 0.5)'));
  assert.ok(hudSrc.includes('Math.min(S.W, S.H, S.D)') && hudSrc.includes('u.monopole_flux(cx, cy, cz, R)'));

  // 2. P1-8: showToast and cancelActiveWork do not overwrite fatal crash state
  const { doc } = createMockDocument({ autoCreate: true });
  await withRestoredGlobals({ document: doc }, async () => {
    await withRestoredState(stateMod, () => {
      stateMod.S.crashed = true;
      stateMod.S.toast = null;
      stateMod.showToast('Spurious toast', 'w-info');
      assert.equal(stateMod.S.toast, null, 'showToast must suppress toasts after fatal crash');
      stateMod.cancelActiveWork();
      assert.equal(stateMod.S.toast, null, 'cancelActiveWork must not show cancel toast after fatal crash');
    });
  });

  if (!hasWasmOrFail(t)) return;
  const { mod, wasm } = await ensureWasmInit();

  // 3. P1-8: applyScenario rejection (e.g. Vortex 2D on 3D grid) keeps S.scenario & #scenario synchronized with S.u.scenario()
  {
    const univMod = await import('../../js/universe.js');
    const phasesMod = await import('../../js/phases.js');
    const { doc: d2 } = createMockDocument({ autoCreate: true });
    await withRestoredGlobals({ document: d2 }, async () => {
      await withRestoredState(stateMod, () => {
        try {
          univMod.createUniverse('3d-16');
          assert.equal(stateMod.S.scenario, 0);
          const ok = phasesMod.applyScenario(1, true);
          assert.equal(ok, false);
          assert.equal(stateMod.S.scenario, 0);
          assert.equal(d2.getElementById('scenario').value, '0');
        } finally {
          if (stateMod.S.u && typeof stateMod.S.u.free === 'function') {
            try { stateMod.S.u.free(); } catch (_) { /* ignore */ }
          }
        }
      });
    });
  }

  // 4. P1-8: set_uniform_colour_b clears stale Rust self.message before running
  {
    const u = new mod.QuantumSpacetimeUniverse(8, 8, 8, 0.5, 0.0, 1);
    try {
      u.set_scenario(1); // rejected in 3D -> sets self.message
      u.set_uniform_colour_b(1, 1e-6);
      assert.equal(u.take_message(), '', 'set_uniform_colour_b must clear stale messages before succeeding');
    } finally {
      u.free();
    }
  }

  // 5. P1-3: capacity_pass DoS in WASM is bounded (<= 8001 iters/step and early cutoff in step_n)
  {
    const u = new mod.QuantumSpacetimeUniverse(64, 64, 1, 0.5, 0.0, 1);
    try {
      u.set_capacity(1e-10);
      u.inject_wavepacket(32, 32, 0, 2, 1e-7, 0, 0, 0, 0);
      const done = u.step_n(1000);
      assert.ok(done < 1000, `step_n must cut off early on saturated capacity_pass in WASM: done=${done}`);
      assert.ok(u.capacity_last_iterations() <= 8001, `capacity_pass exceeded WASM cap: ${u.capacity_last_iterations()}`);
    } finally {
      u.free();
    }
  }

  // 6. P1-5: gaussian_open exact unitary evolution (omega=1000) & closed-form same-purity in WASM
  {
    const u = new mod.QuantumSpacetimeUniverse(8, 8, 1, 0.5, 0.0, 1);
    try {
      const ptr = u.gaussian_desqueezing_run(1000, 0.5, 0, 0, 0, 1, 100);
      const out = Array.from(new Float64Array(wasm.memory.buffer, ptr, u.gaussian_desqueezing_len()));
      assert.ok(Math.abs(out[0] - 1) < 1e-10, `gaussian_desqueezing omega=1000 purity broke in WASM: ${out[0]}`);
      assert.ok(Math.abs(out[3] - 0.5) < 1e-10, `gaussian_desqueezing omega=1000 nu_minus broke in WASM: ${out[3]}`);
      const cmp = Array.from(u.gaussian_same_purity_comparison(1.5, 0.4, 0.2, 0.1, 10.0));
      assert.ok(cmp.every(Number.isFinite), `gaussian_same_purity_comparison non-finite in WASM: ${cmp}`);
      assert.ok(Math.abs(cmp[0] - cmp[4]) < 1e-12, `purities diverged in WASM: ${cmp[0]} vs ${cmp[4]}`);
    } finally {
      u.free();
    }
  }
});

test('Ola 3 P1/P2 CI, build_wasm, ResizeObserver & drawDiag/WASM perf regressions', async (t) => {
  // 1. P1-10: ci.yml filters, quotePath=false, HEAD validation & LaTeX table parity check
  const ciSrc = fs.readFileSync(path.join(ROOT, '.github', 'workflows', 'ci.yml'), 'utf8');
  assert.ok(ciSrc.includes('core.quotePath=false'), 'ci.yml must disable Git path quoting in diff');
  assert.ok(ciSrc.includes('$HEAD^{commit}'), 'ci.yml must validate HEAD commit alongside BASE');
  assert.ok(ciSrc.includes('datos_investigacion/checkpoints/'), 'ci.yml RUST filter must include checkpoints/');
  assert.ok(ciSrc.includes('figuras_publicacion\\/'), 'ci.yml PYTHON filter must include figuras_publicacion/');
  assert.ok(ciSrc.includes('SECURITY\\.md'), 'ci.yml PAGES filter must include SECURITY.md');
  assert.ok(ciSrc.includes('git diff --exit-code figuras_publicacion/tablas_latex.tex'), 'ci.yml must verify LaTeX tables stay synchronized');

  // 2. P1-10: build_wasm.mjs version pin, pre-wasm-pack symlink check & WebAssembly.validate
  const buildSrc = fs.readFileSync(path.join(ROOT, 'scripts', 'build_wasm.mjs'), 'utf8');
  assert.ok(buildSrc.includes('MIN_WASM_OPT_VERSION = 117'), 'build_wasm.mjs must enforce wasm-opt >= 117');
  assert.ok(buildSrc.includes('WebAssembly.validate(wasmBytes)'), 'build_wasm.mjs must validate generated WASM binary');
  const idxSymlink = buildSrc.indexOf('assertNotSymlink(path.dirname(PKG_WASM))');
  const idxWasmPack = buildSrc.indexOf("runStep('wasm-pack'");
  assert.ok(idxSymlink > 0 && idxWasmPack > idxSymlink, 'build_wasm.mjs must check symlinks BEFORE running wasm-pack');

  // 3. §4.1: drawHistogram uses ResizeObserver cache to avoid repeated getBoundingClientRect() reflows
  const { drawHistogram } = await import('../../js/plots.js');
  let roCallback = null;
  const observedTargets = [];
  class MockResizeObserver {
    constructor(cb) { roCallback = cb; }
    observe(el) { observedTargets.push(el); }
    unobserve() {}
    disconnect() {}
  }
  await withRestoredGlobals({ ResizeObserver: MockResizeObserver }, () => {
    let rectCalls = 0;
    const fakeCanvas = {
      width: 0,
      height: 0,
      getBoundingClientRect() { rectCalls++; return { width: 220, height: 80 }; },
      getContext() {
        return {
          clearRect() {},
          fillRect() {},
          fillText() {},
          set font(_) {},
          set fillStyle(_) {},
        };
      },
    };
    const sols = [{ N: 5 }, { N: 12 }, { N: 19 }];
    drawHistogram(fakeCanvas, sols);
    assert.equal(rectCalls, 1, 'initial drawHistogram may measure once before ResizeObserver fires');
    assert.equal(observedTargets.length, 1, 'drawHistogram must observe canvas with ResizeObserver');
    drawHistogram(fakeCanvas, sols);
    drawHistogram(fakeCanvas, sols);
    assert.equal(rectCalls, 1, 'subsequent drawHistogram calls must reuse cached ResizeObserver rect without reflow');
    roCallback([{ target: fakeCanvas, contentRect: { width: 300, height: 100 } }]);
    drawHistogram(fakeCanvas, sols);
    assert.equal(rectCalls, 1, 'ResizeObserver update must refresh canvas dimensions without calling getBoundingClientRect');
    assert.equal(fakeCanvas.width, 300);
    assert.equal(fakeCanvas.height, 100);
  });

  // 4. §4.2: drawDiag skips compute_power_spectrum() in Scenarios 2-9 (non-Grover)
  const stateMod = await import('../../js/state.js');
  const renderMod = await import('../../js/render.js');
  const diagEl = {
    width: 400,
    height: 160,
    getContext() {
      return {
        clearRect() {}, strokeRect() {}, fillText() {}, beginPath() {}, moveTo() {}, lineTo() {},
        stroke() {}, setLineDash() {}, save() {}, restore() {}, rect() {}, clip() {},
        measureText: () => ({ width: 20 }),
        set font(_) {}, set fillStyle(_) {}, set strokeStyle(_) {}, set lineWidth(_) {},
      };
    },
  };
  const { doc } = createMockDocument({
    autoCreate: true,
    elements: { diag: diagEl },
  });
  try {
    await withRestoredGlobals({ document: doc }, async () => {
      await withRestoredState(stateMod, () => {
        let fftCalls = 0;
        stateMod.refreshCanvasBindings();
        stateMod.S.u = {
          time_step: () => 5,
          compute_power_spectrum: () => { fftCalls++; },
          spectrum_len: () => 0,
          spectrum_ptr: () => 0,
          spectrum_dk: () => 0.1,
          total_norm: () => 1,
          g: () => 0,
          e_max: () => 1,
          effective_mass: () => 1,
        };
        stateMod.S.hist = [];
        stateMod.S.an = null;
        stateMod.S.diagSeries = null;
        stateMod.S.autoSpec = null;
        stateMod.S.spectrumDirty = true;
        stateMod.S.lastSpectrumStep = -1;
        for (const sc of [2, 3, 4, 5, 6, 7, 8, 9]) {
          stateMod.S.scenario = sc;
          renderMod.drawDiag();
        }
        assert.equal(fftCalls, 0, 'drawDiag must skip compute_power_spectrum in scenarios 2..9');
        stateMod.S.scenario = 0;
        renderMod.drawDiag();
        assert.equal(fftCalls, 1, 'drawDiag must still run compute_power_spectrum in scenario 0');
      });
    });
  } finally {
    stateMod.refreshCanvasBindings();
  }

  // 5. §4.5/§4.6/§4.9 WASM smoke check: total_momentum 1D FFT, Dirac nc=2 colour & Skyrme batched step_n
  if (!hasWasmOrFail(t)) return;
  const { mod } = await ensureWasmInit();
  {
    const u = new mod.QuantumSpacetimeUniverse(32, 32, 1, 0.5, 0.0, 1);
    try {
      u.inject_energy_blob(16, 16, 0, 4.0, 4.0);
      const kx = Math.PI / 4;
      u.boost_field(kx, 0, 0);
      const p0 = u.total_momentum(0);
      const expected = kx * u.total_norm();
      assert.ok(Math.abs(p0 - expected) < 1e-3, `WASM total_momentum 1D mismatch: ${p0} vs ${expected}`);

      u.set_scenario(2);
      u.set_dirac_colour(3);
      assert.equal(u.gauge_group(), 3);
      assert.equal(u.step_n(2), 2);

      u.set_scenario(8);
      u.skyrme_init(1, 0.5, 2.5);
      const e0 = u.skyrme_energy();
      assert.equal(u.step_n(3), 3);
      assert.ok(Number.isFinite(u.skyrme_energy()) && u.skyrme_energy() <= e0 + 1e-9);
    } finally {
      u.free();
    }
  }
});

test('Ola 4 P3 architecture, JS dedup, test_helpers isolation & stateless WASM batch exports', async (t) => {
  // 1. P3-3: js/controls.js has only a single #lab > details toggle listener
  const controlsSrc = fs.readFileSync(path.join(ROOT, 'js', 'controls.js'), 'utf8');
  const toggleMatches = controlsSrc.match(/addEventListener\('toggle'/g) || [];
  assert.equal(toggleMatches.length, 1, `expected 1 consolidated toggle listener in controls.js, found ${toggleMatches.length}`);

  // 2. P3-3: colourOptions preserves user selection across repeated calls when valid
  const univMod = await import('../../js/universe.js');
  const stateMod = await import('../../js/state.js');
  const { doc } = createMockDocument({ autoCreate: true });
  const sel = doc.getElementById('inj-colour');
  await withRestoredGlobals({ document: doc }, () => {
    univMod.colourOptions(3);
    assert.equal(sel.children.length, 3);
    sel.value = '2';
    univMod.colourOptions(3);
    assert.equal(sel.value, '2', 'colourOptions(3) must not reset selected colour when group is unchanged');
    univMod.colourOptions(2);
    assert.equal(sel.children.length, 2);
    assert.equal(sel.value, '0', 'colourOptions(2) must clamp out-of-range previous value to 0');
  });

  // 3. P3-4: withRestoredState deeply isolates Array/Map/plain-object mutations on S
  const prevHistLen = stateMod.S.hist.length;
  stateMod.S.diagSeries = { kind: 'hosc', t: [1, 2], w: [0.1, 0.2] };
  try {
    await withRestoredState(stateMod, () => {
      stateMod.S.hist.push({ t: 999, ipr: 1, n: 0 });
      stateMod.S.diagSeries.t.push(3);
      stateMod.S.extraScratchKey = 'leaked';
    });
    assert.equal(stateMod.S.hist.length, prevHistLen, 'withRestoredState must isolate S.hist mutations');
    assert.deepEqual(stateMod.S.diagSeries.t, [1, 2], 'withRestoredState must isolate nested S.diagSeries.t mutations');
    assert.equal(Object.prototype.hasOwnProperty.call(stateMod.S, 'extraScratchKey'), false, 'withRestoredState must remove added keys');
  } finally {
    stateMod.S.diagSeries = null;
  }

  // 4. P3-1: Free stateless WASM batch functions exist and execute without constructing QuantumSpacetimeUniverse
  if (!hasWasmOrFail(t)) return;
  const { mod } = await ensureWasmInit();
  const freeExports = [
    'batch_discover_envelope_equation',
    'batch_envelope_eft_complexity',
    'batch_study1_two_species_lorentz_phases',
    'batch_study2_3d_qca_triple_classification',
    'batch_study3_causal_set_matter_backreaction',
    'batch_via_a_realspace_n4_qca',
    'batch_via_a_chiral_kaplan_sen_n4',
    'batch_via_a_coupled_yee4_3d',
    'batch_via_b_causal_pt_scaling',
    'batch_via_b_adaptive_fss',
    'batch_via_b_wl_and_matter_sweep',
    'batch_via_b_multichain_rhat',
    'batch_via_c_schwinger2f_lorentz',
    'batch_via_c_continuum_and_scaling',
    'batch_via_c_tdvp_and_bkt_diagram',
    'batch_schwinger_theta_vacuum_study',
  ];
  for (const name of freeExports) {
    assert.equal(typeof mod[name], 'function', `free stateless WASM export missing: ${name}`);
  }
  const st2 = Array.from(mod.batch_study2_3d_qca_triple_classification(12));
  assert.ok(st2.length >= 49 && st2.every(Number.isFinite), `free batch_study2 returned invalid output: len=${st2.length}`);
});

test('Audit Wave 1 (P0): build_wasm PATH precedence/flag allowlist & WASM cap_last_iters reset', async (t) => {
  const { selectBestWasmOptCandidate, validateWasmOptFlags } = await import('../build_wasm.mjs');

  // 1. M-2: Valid PATH binary (e.g. SHA-256-verified Binaryen v117) beats higher-version cached binary
  const best1 = selectBestWasmOptCandidate([
    { cand: '/cache/wasm-opt-v125/bin/wasm-opt', ver: 125, mtimeMs: 9999, fromPath: false },
    { cand: 'wasm-opt', ver: 117, mtimeMs: 1, fromPath: true },
  ]);
  assert.equal(best1.fromPath, true, 'valid PATH wasm-opt must take precedence over cached binary');
  assert.equal(best1.ver, 117);

  // Too-old PATH binary (< 117) still yields to valid >= 117 cached binary
  const best2 = selectBestWasmOptCandidate([
    { cand: 'wasm-opt', ver: 116, mtimeMs: Number.MAX_SAFE_INTEGER, fromPath: true },
    { cand: '/cache/wasm-opt-v117/bin/wasm-opt', ver: 117, mtimeMs: 100, fromPath: false },
  ]);
  assert.equal(best2.fromPath, false);
  assert.equal(best2.ver, 117);

  // 2. M-2: validateWasmOptFlags accepts valid Binaryen flags (-Os, -Oz, -O3, --enable-*) and rejects I/O or shell tokens
  const validFlags = ['-Os', '-Oz', '-O3', '--enable-simd', '--enable-bulk-memory', '--enable-nontrapping-float-to-int'];
  assert.deepEqual(validateWasmOptFlags(validFlags), validFlags);
  for (const bad of [
    [],
    ['-o'],
    ['-oevil.wasm'],
    ['-o=evil.wasm'],
    ['--output'],
    ['--output=evil.wasm'],
    ['--input'],
    ['positional.wasm'],
    ['-Os; rm -rf /'],
    ['--enable-simd\n-o'],
  ]) {
    assert.throws(() => validateWasmOptFlags(bad), `expected validateWasmOptFlags to reject ${JSON.stringify(bad)}`);
  }

  // 3. A-4: WASM step_n is never permanently throttled by stale cap_last_iters after clear/set_capacity(0)/scenario switch
  if (!hasWasmOrFail(t)) return;
  const { mod } = await ensureWasmInit();
  const u = new mod.QuantumSpacetimeUniverse(16, 16, 1, 0.5, 0.0, 1.0);
  try {
    u.set_capacity(0.05);
    u.inject_wavepacket(8, 8, 0, 1.5, 50.0, 0, 0, 0, 0);
    u.step_n(2);
    u.clear();
    assert.equal(u.capacity_last_iterations(), 0, 'clear() must reset capacity_last_iterations to 0');
    u.set_capacity(0.0);
    assert.equal(u.capacity_last_iterations(), 0, 'set_capacity(0) must reset capacity_last_iterations to 0');
    u.set_scenario(2);
    assert.equal(u.step_n(8), 8, 'Dirac 2D step_n(8) must execute all 8 steps after Grover capacity activity');
    assert.equal(u.capacity_last_iterations(), 0);
  } finally {
    u.free();
  }
});

test('Audit Wave 2 (P1): Higgs/EM sync (A-10), Worker keepBuffers (A-11), hasOwn (A-12), ResizeObserver & syncControls (M-14)', async (t) => {
  // 1. A-12: Zero Object.hasOwn calls across js/ and hasOwn handles null / prototype keys safely
  const jsFiles = [];
  const walkJs = (dir) => {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walkJs(full);
      else if (ent.name.endsWith('.js')) jsFiles.push(full);
    }
  };
  walkJs(path.join(ROOT, 'js'));
  for (const f of jsFiles) {
    const src = fs.readFileSync(f, 'utf8');
    assert.ok(!src.includes('Object.hasOwn('), `Object.hasOwn( found in ${path.relative(ROOT, f)} — use hasOwn from utils.js`);
  }
  const { hasOwn } = await import('../../js/utils.js');
  assert.equal(hasOwn({ a: 1 }, 'a'), true);
  assert.equal(hasOwn({ a: 1 }, 'toString'), false);
  assert.equal(hasOwn(null, 'a'), false);
  assert.equal(hasOwn(undefined, 'a'), false);

  // 2. A-11: Worker idle timer is suppressed while keepBuffers:true is live and background probes are rejected
  const { createWorkerClient } = await import('../../js/worker-client.js');
  let terminated = 0;
  class KeepBuffersMockWorker {
    constructor() {
      this.onmessage = null;
      this.onerror = null;
      this.onmessageerror = null;
    }
    postMessage(msg) {
      if (msg && msg.type === 'init') return;
      queueMicrotask(() => {
        if (this.onmessage) this.onmessage({ data: { id: msg.id, ok: true, result: [1, 2, 3] } });
      });
    }
    terminate() { terminated += 1; }
  }
  const client = createWorkerClient({
    getWasm: () => ({ memory: { buffer: new ArrayBuffer(64) } }),
    getWasmModule: () => null,
    getPlLab: () => ({}),
    resetPlLabBuffers: () => {},
    isCancelled: () => false,
    isBusy: () => false,
    getCancelMessage: () => 'Cancelled',
    WorkerCtor: KeepBuffersMockWorker,
    idleTerminateMs: 25,
  });
  try {
    await client.runInWorker('string_breaking_start', [16, 0.3, 0.5, 0.4, 8]);
    await new Promise((r) => setTimeout(r, 60));
    assert.equal(terminated, 0, 'A-11: idle timer must NOT terminate Worker while string_breaking buffers are live');
    await assert.rejects(
      () => client.runInWorker('sea_inertness', [], { background: true }),
      /Cancelled/,
      'A-11: background probe must be rejected while keepBuffers session is live',
    );
    await client.runInWorker('reset_lab_buffers', []);
    await new Promise((r) => setTimeout(r, 60));
    assert.equal(terminated, 1, 'A-11: idle timer must re-arm and terminate Worker after reset_lab_buffers');
  } finally {
    client.dispose();
  }

  // 3. M-14: ResizeObserver 0x0 collapse clears HIST_RECT_CACHE so canvas recovers on reopen
  const plotsMod = await import('../../js/plots.js');
  let roCb = null;
  const prevRO = globalThis.ResizeObserver;
  const prevWin = globalThis.window;
  try {
    globalThis.window = { devicePixelRatio: 1 };
    globalThis.ResizeObserver = class MockRO {
      constructor(cb) { roCb = cb; }
      observe() {}
      disconnect() {}
    };
    let rect = { width: 200, height: 100 };
    let drawOps = 0;
    const mockCtx = {
      fillStyle: '', strokeStyle: '', lineWidth: 1, font: '', textAlign: '', textBaseline: '',
      fillRect() { drawOps += 1; },
      strokeRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, fillText() {},
      clearRect() {}, save() {}, restore() {}, setLineDash() {},
    };
    const mockCanvas = {
      width: 0, height: 0,
      getBoundingClientRect: () => rect,
      getContext: () => mockCtx,
    };
    const mockSol = [{ N: 10 }, { N: 20 }, { N: 30 }];
    plotsMod.drawHistogram(mockCanvas, mockSol);
    assert.ok(drawOps > 0 && mockCanvas.width === 200);
    // Simulate <details> collapse -> ResizeObserver reports 0x0
    rect = { width: 0, height: 0 };
    roCb([{ target: mockCanvas, contentRect: { width: 0, height: 0 } }]);
    // Simulate reopen BEFORE next ResizeObserver notification
    rect = { width: 240, height: 120 };
    drawOps = 0;
    plotsMod.drawHistogram(mockCanvas, mockSol);
    assert.ok(drawOps > 0 && mockCanvas.width === 240, `M-14: expected canvas width 240 after reopen, got ${mockCanvas.width}`);
  } finally {
    globalThis.ResizeObserver = prevRO;
    globalThis.window = prevWin;
  }

  // 4. A-10 & M-14: applyHiggs(2) syncs & locks #s-q, applyEM preserves higgs.gp, and syncControlsFromUniverse syncs sliders
  const { doc: domDoc, elements: domEls, makeEl } = createMockDocument({
    autoCreate: false,
    elementOpts: {
      onDispatch: (_ev, el) => {
        throw new Error(`syncControlsFromUniverse/applyHiggs must not emit synthetic events on #${el.id}`);
      },
    },
  });
  for (const id of [
    'hud', 'warnings', 'fatal-banner', 'fatal-msg', 'scenario', 'grid', 'gauge-group', 'dirac-colour',
    'higgs-mode', 'em-mode', 'sun-tools', 'row-inj-colour', 'inj-colour', 's-cap', 'o-cap',
    's-q', 'o-q', 's-subs', 'o-subs', 's-cgam', 'o-cgam', 's-hv', 's-hl', 's-hq', 's-hg', 's-hgp',
    'row-hq', 'row-hg', 'row-hgp', 'btn-higgs-apply', 'btn-hflux', 'btn-mpair', 'btn-hedgehog', 'ew-boson-tools',
    'p-vortex', 'p-dirac', 'p-dirac3d', 'p-weyl', 'row-kz', 'p-nord', 'p-light', 'p-kaplan', 'p-sm',
    'p-flavour', 'p-twd', 'p-sky', 'p-flq', 'p-analog', 'p-em', 'p-grav', 'p-higgs', 'p-walls',
    'dirac-colour-tools', 'row-group', 's-m', 'o-m', 's-g', 'o-g', 's-emax', 'o-emax', 's-alpha', 'o-alpha',
    'grav-mode', 's-gamma-g', 'o-gamma-g', 'weyl-warn', 'weyl-var', 'chk-compact', 'chk-exp',
    'color-mode', 'seed', 'btn-exp-cancel', 'aside-busy-bar', 'btn-pl-stop',
  ]) {
    makeEl(id);
  }
  domEls.get('s-hv').value = '1';
  domEls.get('s-hl').value = '0.0056';
  domEls.get('s-hg').value = '0.3';
  domEls.get('s-hgp').value = '0.18';
  domEls.get('s-q').value = '0.004';
  domEls.get('s-q').max = '0.01';
  domEls.get('s-subs').value = '1';
  domEls.get('s-cgam').value = '0.5';
  domEls.get('s-gamma-g').max = '5e-6';

  const prevDoc2 = globalThis.document;
  const prevWin2 = globalThis.window;
  const stateMod = await import('../../js/state.js');
  const univMod = await import('../../js/universe.js');
  const prevS2 = { ...stateMod.S };
  try {
    globalThis.document = domDoc;
    globalThis.window = { devicePixelRatio: 1 };

    if (hasWasmOrFail(t)) {
      const { mod, wasm } = await ensureWasmInit();
      const u = new mod.QuantumSpacetimeUniverse(16, 16, 1, 0.5, 0.1, 1.0);
      try {
        stateMod.S.u = u;
        stateMod.S.W = 16; stateMod.S.H = 16; stateMod.S.D = 1; stateMod.S.dim = 2; stateMod.S.nc = 4;
        stateMod.S.scenario = 0; stateMod.S.busy = false; stateMod.S.crashed = false;

        // A-10: applyHiggs(2) must sync #s-q to g'/2 = 0.09, disable #s-q, and subsequent applyEM must not collapse higgs.gp
        univMod.applyHiggs(2);
        assert.equal(u.higgs_mode(), 2);
        assert.equal(domEls.get('s-q').disabled, true, 'A-10: #s-q must be disabled under Higgs mode 2');
        assert.ok(Math.abs(Number(domEls.get('s-q').value) - 0.09) < 1e-6, `A-10: #s-q should sync to 0.09, got ${domEls.get('s-q').value}`);
        domEls.get('s-subs').value = '2';
        domEls.get('s-cgam').value = '0.6';
        univMod.applyEM();
        assert.ok(Math.abs(u.higgs_gp() - 0.18) < 1e-6, `A-10: applyEM() collapsed higgs.gp to ${u.higgs_gp()}`);

        // Leaving Higgs (mode 0) must re-enable #s-q and restore Matter range
        univMod.applyHiggs(0);
        assert.equal(u.higgs_mode(), 0);
        assert.equal(domEls.get('s-q').disabled, false, 'A-10: #s-q must re-enable after leaving Higgs');
        assert.ok(u.em_q() <= 0.01, `A-10: Matter em_q should reset <= 0.01, got ${u.em_q()}`);

        // M-14: syncControlsFromUniverse syncs mass, g, e_max, alpha, capacity, em_mode, em_kappa, grav-mode, grav-gamma
        u.set_mass(0.321);
        u.set_g(0.25);
        u.set_e_max(2.0);
        u.set_neighbor_coupling(0.75);
        u.set_capacity(30.0);
        u.set_em(1, 0.006, 0.36);
        u.set_gravity(1, 2.5e-6);
        univMod.syncControlsFromUniverse();
        assert.ok(Math.abs(Number(domEls.get('s-m').value) - 0.321) < 1e-3);
        assert.ok(Math.abs(Number(domEls.get('s-g').value) - 0.25) < 1e-3);
        assert.ok(Math.abs(Number(domEls.get('s-emax').value) - 2.0) < 1e-3);
        assert.ok(Math.abs(Number(domEls.get('s-alpha').value) - 0.75) < 1e-2);
        assert.equal(domEls.get('o-cap').textContent, '15');
        assert.equal(domEls.get('em-mode').value, '1');
        assert.ok(Math.abs(Number(domEls.get('s-cgam').value) - 0.6) < 1e-3);
        assert.equal(domEls.get('grav-mode').value, '1');
        assert.equal(domEls.get('o-gamma-g').textContent, '2.5e-6');

        // A-8 WASM runtime check: omega=0, lambda=1, t=12 yields finite exact invariants [purity, r_eff, r_free, nu_m, nu_t, log_neg, n_pts]
        const gPtr = u.gaussian_desqueezing_run(0.0, 1.0, 0.0, 0.0, 0.0, 12.0, 200);
        const gLen = u.gaussian_desqueezing_len();
        assert.ok(gPtr > 0 && gLen >= 7, `A-8 WASM unexpected ptr=${gPtr}, len=${gLen}`);
        const gHead = Array.from(new Float64Array(wasm.memory.buffer, gPtr, 7));
        assert.ok(gHead.every(Number.isFinite), `A-8 WASM check failed: ${gHead}`);
        assert.ok(Math.abs(gHead[0] - 1.0) < 1e-10 && Math.abs(gHead[1] - 12.0) < 1e-9 && Math.abs(gHead[2] - 12.0) < 1e-9);
        assert.ok(Math.abs(gHead[5] - (24.0 / Math.LN2)) < 1e-8);
      } finally {
        u.free();
      }
    }
  } finally {
    Object.assign(stateMod.S, prevS2);
    globalThis.document = prevDoc2;
    globalThis.window = prevWin2;
  }
});

test('Audit Wave 3 (P2): HUD memoization (A-13), free batch_* routing & vortex ptr/len (M-12), startup/DOM/Exp88 (M-15)', async (t) => {
  // 1. M-12: worker-tasks routes all 18 stateless batch_* tasks to freeExports without touching Universe `u`
  const { ALLOWED_TASKS, executeAllowedTask } = await import('../../js/worker-tasks.js');
  const freeSpecs = Object.entries(ALLOWED_TASKS).filter(([, spec]) => Boolean(spec.freeFn));
  assert.equal(freeSpecs.length, 18, `Expected 18 stateless freeFn tasks, found ${freeSpecs.length}`);
  const fakeMem = { buffer: new ArrayBuffer(64) };
  let freeCalled = 0;
  const freeOut = executeAllowedTask(
    null,
    fakeMem,
    'study2_3d_qca_triple_classification',
    [12],
    {},
    {
      batch_study2_3d_qca_triple_classification: (n) => {
        freeCalled += 1;
        return new Float64Array([n, 1, 2]);
      },
    },
  );
  assert.equal(freeCalled, 1, 'M-12: executeAllowedTask must invoke freeExports[freeFn] without Universe `u`');
  assert.deepEqual(Array.from(freeOut.out), [12, 1, 2]);

  // 2. M-15: compileSharedWasmModule skips resp.clone() when server sends Content-Type: application/wasm
  const { compileSharedWasmModule } = await import('../../js/app.js');
  const prevFetch = globalThis.fetch;
  const prevCompileStreaming = WebAssembly.compileStreaming;
  let cloneCalls = 0;
  const fakeMod = { __streamingDirect: true };
  try {
    globalThis.fetch = async () => ({
      ok: true,
      headers: { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/wasm' : null) },
      clone() { cloneCalls += 1; return this; },
      arrayBuffer: async () => new ArrayBuffer(8),
    });
    WebAssembly.compileStreaming = async () => fakeMod;
    const out = await compileSharedWasmModule();
    assert.equal(out, fakeMod);
    assert.equal(cloneCalls, 0, 'M-15: compileSharedWasmModule must not clone response when MIME is application/wasm');
  } finally {
    globalThis.fetch = prevFetch;
    WebAssembly.compileStreaming = prevCompileStreaming;
  }

  // 3. M-15: sm-pairs.js Exp 88 uses runInWorker('string_breaking_*') and no hardcoded f64view(..., 5)
  const smPairsSrc = fs.readFileSync(path.join(ROOT, 'js', 'experiments', 'sm-pairs.js'), 'utf8');
  assert.ok(smPairsSrc.includes("runInWorker('string_breaking_start'"), 'M-15: Exp 88 must run string_breaking_start in Worker');
  assert.ok(smPairsSrc.includes("runInWorker('string_breaking_step'"), 'M-15: Exp 88 must run string_breaking_step in Worker');
  assert.ok(!smPairsSrc.includes('f64view(u.string_breaking_step'), 'M-15: Exp 88 must not use hardcoded f64view on main thread');

  // 4. A-13 & M-15: HUD memoizes dirac_band_population & adjoint Higgs, and refreshAnalysis skips solVersion bump when 0 solitons
  const { doc, elements, makeEl } = createMockDocument({ autoCreate: true });
  for (const id of ['hud', 'warnings', 'chk-compact', 'chk-exp', 's-hg', 'exps', 'exp-count']) makeEl(id);
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const stateMod = await import('../../js/state.js');
  const hudMod = await import('../../js/hud.js');
  const labUi = await import('../../js/lab-ui.js');
  const prevS = { ...stateMod.S };
  try {
    globalThis.document = doc;
    globalThis.window = { devicePixelRatio: 1 };

    // 4a. M-15: zero-soliton refreshAnalysis must not bump S.solVersion
    const mockSolU = {
      time_step: () => 5,
      higgs_mode: () => 0,
      analyze_solitons: () => 0,
      soliton_stats_ptr: () => 0,
      ipr: () => 1.0,
    };
    stateMod.S.u = mockSolU;
    stateMod.S.scenario = 0;
    stateMod.S.solCount = 0;
    stateMod.S.sol = [];
    stateMod.S.solVersion = 42;
    stateMod.S.lastAnalysedStep = 4;
    hudMod.refreshAnalysis(false);
    assert.equal(stateMod.S.solVersion, 42, 'M-15: S.solVersion must stay unchanged when solitons remain 0');

    // 4b. A-13: Dirac 2D updateHUD does not call dirac_band_population() repeatedly on same step
    let bpCalls = 0;
    let sphCalls = 0;
    let fluxCalls = 0;
    const mockDiracU = {
      time_step: () => 10,
      mass: () => 0.1, g: () => 0, e_max: () => 1, capacity: () => 0,
      higgs_mode: () => 0, total_norm: () => 1, max_density: () => 0.2,
      capacity_activity: () => 0, effective_mass: () => 0.1, ipr: () => 1,
      center_of_mass: () => 8, dirac_spin: () => 0,
      em_mode: () => 1, gauss_residual: () => 0, em_e_rms: () => 0,
      em_q: () => 0.5, em_kappa: () => 0.25, field_substeps: () => 1,
      em_energy: () => 0, gauge_group: () => 1, gravity_mode: () => 0,
      dirac_band_population: () => { bpCalls += 1; return 0.99; },
    };
    stateMod.S.u = mockDiracU;
    stateMod.S.scenario = 2; stateMod.S.dim = 2; stateMod.S.W = 16; stateMod.S.H = 16; stateMod.S.D = 1;
    stateMod.S.diracBandPop = NaN; stateMod.S.diracBandPopStep = -1;
    stateMod.S.lastHudText = '';
    hudMod.updateHUD();
    hudMod.updateHUD();
    hudMod.updateHUD();
    assert.equal(bpCalls, 1, `A-13: updateHUD must memoize dirac_band_population (got ${bpCalls} calls)`);

    // 4c. A-13: Adjoint Higgs (hm === 3) memoizes higgs_energy_in_sphere & monopole_flux per step
    const mockAdjU = {
      time_step: () => 12,
      mass: () => 0.5, g: () => 0.1, e_max: () => 1, capacity: () => 0,
      higgs_mode: () => 3, higgs_masses: () => [0.5, 0.2, 1.0, 0.2],
      higgs_gauss_residuals: () => [0, 0], higgs_energy: () => 10, higgs_g: () => 0.5,
      higgs_energy_in_sphere: () => { sphCalls += 1; return 8.0; },
      monopole_flux: () => { fluxCalls += 1; return 1.0; },
      compact_magnetic_energy: () => false,
      em_mode: () => 2, em_kappa: () => 0.25, em_q: () => 0, em_e_rms: () => 0, em_energy: () => 0,
      gauss_residual: () => 0, gauge_group: () => 2, ipr: () => 1,
      field_substeps: () => 2, gravity_mode: () => 0,
    };
    stateMod.S.u = mockAdjU;
    stateMod.S.scenario = 0; stateMod.S.dim = 3; stateMod.S.W = 16; stateMod.S.H = 16; stateMod.S.D = 16;
    stateMod.S.adjHiggsKey = '';
    hudMod.updateHUD();
    hudMod.updateHUD();
    assert.equal(sphCalls, 1, `A-13: higgs_energy_in_sphere must be memoized per step (got ${sphCalls})`);
    assert.equal(fluxCalls, 1, `A-13: monopole_flux must be memoized per step (got ${fluxCalls})`);

    // 4d. M-15: renderExperiments uses event delegation on #exps (no per-button click listeners)
    labUi.renderExperiments();
    assert.equal(elements.get('exps').dataset.expDelegated, '1', 'M-15: #exps must attach delegated click handler');

    // 4e. M-12: WASM exposes vortex_line_points_ptr/len matching vortex_line_points()
    if (hasWasmOrFail(t)) {
      const { mod, wasm } = await ensureWasmInit();
      const u = new mod.QuantumSpacetimeUniverse(16, 16, 16, 0.5, -0.03, 1.0);
      try {
        u.set_scenario(10);
        u.set_analog_setup(3);
        u.vortex_line_distance();
        const vec = u.vortex_line_points();
        const len = u.vortex_line_points_len();
        const ptr = u.vortex_line_points_ptr();
        assert.equal(vec.length, len, 'M-12 WASM: vortex_line_points_len must match Vec length');
        if (len > 0) {
          const view = new Float32Array(wasm.memory.buffer, ptr, len);
          assert.deepEqual(Array.from(view.slice(0, 12)), Array.from(vec.slice(0, 12)));
        }
      } finally {
        u.free();
      }
    }
  } finally {
    Object.assign(stateMod.S, prevS);
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
  }
});

test('Audit Wave 4 (P3): rAF spectrumPending/paused flush, idempotent binders, a11y/i18n, analog 3D & higgsVortices dedup (B-7, B-11)', async () => {
  const indexHtml = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  const i18nMod = await import('../../js/i18n.js');
  const renderMod = await import('../../js/render.js');
  const stateMod = await import('../../js/state.js');
  const analogMod = await import('../../js/phases/analog.js');
  const controlsSrc = fs.readFileSync(path.join(ROOT, 'js/controls.js'), 'utf8');
  const phasesSrc = fs.readFileSync(path.join(ROOT, 'js/phases.js'), 'utf8');
  const pointerSrc = fs.readFileSync(path.join(ROOT, 'js/controls-pointer.js'), 'utf8');
  const higgsWallsSrc = fs.readFileSync(path.join(ROOT, 'js/experiments/higgs-walls.js'), 'utf8');
  const labUiSrc = fs.readFileSync(path.join(ROOT, 'js/lab-ui.js'), 'utf8');

  // 1. B-7 a11y & i18n: #light-exp-model has data-i18n-aria and lbl_exp says cosmological expansion
  assert.match(indexHtml, /id="light-exp-model"[^>]*data-i18n-aria="aria_light_exp_model"/, 'B-7: #light-exp-model must carry data-i18n-aria');
  assert.equal(i18nMod.I18N_ARIA_EN.aria_light_exp_model, 'FLRW expansion model');
  assert.match(i18nMod.I18N_EN.lbl_exp, /Cosmological expansion/i, 'B-7: EN lbl_exp must match FLRW cosmological expansion');
  assert.doesNotMatch(i18nMod.I18N_EN.lbl_exp, /Einstein–de Sitter/i);

  // 2. B-7 controls.js s-gamma range [0.25, 3] default 0.5, phases.js grid-switch toast, Alt+click barrier, higgsVortices dedup
  assert.match(controlsSrc, /readFinite\('s-gamma',\s*0\.5,\s*0\.25,\s*3\)/, 'B-7: s-gamma startup clamp must match HTML [0.25, 3]');
  assert.match(phasesSrc, /showToast\(bi\(/, 'B-7: applyScenario must notify via toast when auto-adjusting incompatible grids');
  assert.match(pointerSrc, /e\.button === 2 \|\| \(e\.button === 0 && e\.altKey\)/, 'B-7: controls-pointer must support Alt+click barrier painting');
  assert.match(labUiSrc, /readHiggsVortices,/, 'B-11: lab-ui must pass readHiggsVortices into experiment API');
  assert.match(higgsWallsSrc, /readHiggsVortices\(u\)/, 'B-11: higgs-walls must call readHiggsVortices directly');
  assert.doesNotMatch(higgsWallsSrc, /\bfunction\s+higgsVortices\b/, 'Wave 4 (P3-2): redundant higgsVortices wrapper removed');

  // 3. B-7 & B-11: bindVisibilityHandler idempotency on same document, and paused frame() flushes spectrumPending immediately
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevS = { ...stateMod.S };
  let visAdds = 0;
  let rafSchedules = 0;
  const elements = new Map();
  const makeEl = (id, value = '0') => {
    const el = {
      id,
      value,
      textContent: '',
      hidden: false,
      disabled: false,
      dataset: {},
      className: '',
      style: {},
      attributes: {},
      setAttribute(k, v) { this.attributes[k] = String(v); },
      getAttribute(k) { return this.attributes[k] ?? null; },
      addEventListener() {},
      append() {},
      appendChild() {},
      replaceChildren() {},
      getContext: () => null,
      getBoundingClientRect: () => ({ width: 0, height: 0 }),
      querySelector: (sel) => elements.get(sel) ?? makeEl(sel),
      querySelectorAll: () => [],
      classList: { toggle() {}, add() {}, remove() {} },
    };
    elements.set(id, el);
    return el;
  };
  for (const id of ['an-setup', 's-spf', 'o-spf', 's-m', 'o-m', 's-g', 'o-g', 'an-help', 'hud', 'warnings', 'toast', 'insp-out', 'pop-body', 'pop-count']) {
    makeEl(id, id === 'an-setup' ? '0' : '1');
  }
  const mockDoc = {
    hidden: false,
    addEventListener(ev) { if (ev === 'visibilitychange') visAdds += 1; },
    createElement: (tag) => makeEl(tag),
    createDocumentFragment: () => makeEl('#frag'),
    getElementById: (id) => elements.get(id) ?? makeEl(id),
    querySelectorAll: () => [],
  };
  globalThis.document = mockDoc;
  globalThis.window = { devicePixelRatio: 1, addEventListener() {} };
  globalThis.requestAnimationFrame = () => { rafSchedules += 1; return 1; };
  try {
    renderMod.bindVisibilityHandler();
    renderMod.bindVisibilityHandler();
    assert.equal(visAdds, 1, 'B-11: bindVisibilityHandler must be idempotent for the same document');

    // Isolated spectrumPending=true (with diagPending=false) must be entered & cleared at frame % 30 === 0 (no infinite rAF)
    stateMod.S.crashed = false;
    stateMod.S.paused = true;
    stateMod.S.labRunning = false;
    stateMod.S.plComputing = false;
    stateMod.S.pointer = null;
    stateMod.S.dirty = false;
    stateMod.S.overlayDirty = false;
    stateMod.S.diagDirty = false;
    stateMod.S.diagPending = false;
    stateMod.S.spectrumPending = true;
    stateMod.S.spectrumDirty = false;
    stateMod.S.frame = 29; // next frame is 30
    stateMod.S.lastDiagStep = 5;
    stateMod.S.lastAnalysedStep = 5;
    stateMod.S.u = {
      time_step: () => 5,
      higgs_mode: () => 0,
      analyze_solitons: () => 0,
      soliton_stats_ptr: () => 0,
      ipr: () => 1.0,
      mass: () => 0.5, g: () => 0.1, e_max: () => 1, capacity: () => 0,
      total_norm: () => 1, max_density: () => 0.1, capacity_activity: () => 0,
      effective_mass: () => 0.5, em_mode: () => 0, gauge_group: () => 1,
      gravity_mode: () => 0,
      compute_power_spectrum: () => {},
      spectrum_len: () => 0,
      spectrum_ptr: () => 0,
    };
    renderMod.frame(performance.now());
    assert.equal(stateMod.S.crashed, false, 'B-7: frame() must not crash on spectrumPending flush');
    assert.equal(stateMod.S.spectrumPending, false, 'B-7: frame() must clear isolated S.spectrumPending (no infinite rAF)');
    assert.equal(renderMod.shouldKeepLoopRunning(), false, 'B-7: paused loop must return to idle after clearing S.spectrumPending');
    assert.equal(rafSchedules, 0, 'B-7: paused loop must not reschedule rAF after clearing S.spectrumPending');

    // 4. B-7: analogConfigure coerces strip setup 0 on 3D grid to 3D vortex-ring setup 3
    let setupPassed = -1;
    stateMod.S.dim = 3;
    stateMod.S.scenario = 10;
    stateMod.S.labRunning = true;
    elements.get('an-setup').value = '0';
    stateMod.S.u = {
      set_analog_setup: (st) => { setupPassed = st; },
      take_message: () => '',
      mass: () => 0.5,
      g: () => -0.03,
      strip_info: () => new Float64Array(16),
      analog_fluid_info: () => new Float64Array(8),
    };
    analogMod.analogConfigure();
    assert.equal(setupPassed, 3, 'B-7: analogConfigure must coerce strip setup 0 on 3D grid to setup 3');
    assert.equal(elements.get('an-setup').value, '3');
  } finally {
    Object.assign(stateMod.S, prevS);
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    globalThis.requestAnimationFrame = prevRaf;
  }
});

test('Audit 2026 Wave 1 (P0): null empty WASM ptrs, soft-OOM fallback, self-alias FFI guards & Exp 94 finally', async (t) => {
  const { patchWasmSelfAliasGuards } = await import('../build_wasm.mjs');
  const stateMod = await import('../../js/state.js');
  const universeMod = await import('../../js/universe.js');

  // 1. HIGH-02: patchWasmSelfAliasGuards patches all 4 cross-Universe methods idempotently and fails loudly if missing
  const syntheticGlue = [
    'class QuantumSpacetimeUniverse {',
    '    add_field_from(other, dx, dy, dz, phase) {',
    '        _assertClass(other, QuantumSpacetimeUniverse);',
    '        wasm.quantumspacetimeuniverse_add_field_from(this.__wbg_ptr, other.__wbg_ptr, dx, dy, dz, phase);',
    '    }',
    '    copy_em_from(other) {',
    '        _assertClass(other, QuantumSpacetimeUniverse);',
    '        wasm.quantumspacetimeuniverse_copy_em_from(this.__wbg_ptr, other.__wbg_ptr);',
    '    }',
    '    copy_field_from(other) {',
    '        _assertClass(other, QuantumSpacetimeUniverse);',
    '        wasm.quantumspacetimeuniverse_copy_field_from(this.__wbg_ptr, other.__wbg_ptr);',
    '    }',
    '    copy_gauge_from(other) {',
    '        _assertClass(other, QuantumSpacetimeUniverse);',
    '        wasm.quantumspacetimeuniverse_copy_gauge_from(this.__wbg_ptr, other.__wbg_ptr);',
    '    }',
    '}',
  ].join('\n');
  const patched1 = patchWasmSelfAliasGuards(syntheticGlue);
  assert.ok(patched1.includes('quantumspacetimeuniverse_add_self_shifted'));
  assert.equal((patched1.match(/other\.__wbg_ptr === this\.__wbg_ptr/g) || []).length, 4);
  assert.equal(patchWasmSelfAliasGuards(patched1), patched1, 'patchWasmSelfAliasGuards must be idempotent');
  assert.throws(() => patchWasmSelfAliasGuards('class QuantumSpacetimeUniverse {}'), /Could not locate wasm-bindgen shim/);

  // Runtime prototype guard defense-in-depth (e.g. raw wasm-pack build without build_wasm.mjs)
  let selfShiftedArgs = null;
  let crossCopyCalls = 0;
  class FakeRawUniverse {
    constructor(ptr) { this.__wbg_ptr = ptr; }
    copy_field_from(other) { if (other === this) throw new Error('recursive use'); crossCopyCalls += 1; }
    copy_em_from(other) { if (other === this) throw new Error('recursive use'); crossCopyCalls += 1; }
    copy_gauge_from(other) { if (other === this) throw new Error('recursive use'); crossCopyCalls += 1; }
    add_field_from(other) { if (other === this) throw new Error('recursive use'); crossCopyCalls += 1; }
    add_self_shifted(dx, dy, dz, phase) { selfShiftedArgs = [dx, dy, dz, phase]; }
  }
  stateMod.hardenUniversePrototype(FakeRawUniverse);
  const f1 = new FakeRawUniverse(101);
  const f2 = new FakeRawUniverse(202);
  f1.copy_field_from(f1);
  f1.copy_em_from(f1);
  f1.copy_gauge_from(f1);
  f1.add_field_from(f1, 3, -2, 0, 0.5);
  assert.deepEqual(selfShiftedArgs, [3, -2, 0, 0.5]);
  f1.copy_field_from(f2);
  assert.equal(crossCopyCalls, 1);

  // 2. HIGH-01: Soft OOM in Universe::new (get_image_len() === 0, ptr === 1 or 0) triggers 2d-128 fallback & ensureViews guard
  const prevS = { ...stateMod.S };
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevWasm = stateMod.getWasm();
  const prevImageData = globalThis.ImageData;
  const { doc: mockDoc } = createMockDocument({ autoCreate: true });
  globalThis.document = mockDoc;
  globalThis.window = { devicePixelRatio: 1, addEventListener() {}, removeEventListener() {} };
  globalThis.ImageData = class FakeImageData { constructor(data, w, h) { this.data = data; this.width = w; this.height = h; } };
  let freedOom = 0;
  const makeMockUniverse = (w, h, dep, imgLenOverride = null) => ({
    width: () => w,
    height: () => h,
    depth: () => dep,
    dim: () => (dep > 1 ? 3 : 2),
    channels: () => (dep > 1 ? 6 : 4),
    scenario: () => 0,
    gauge_group: () => 1,
    higgs_mode: () => 0,
    em_mode: () => 0,
    em_q: () => 0.004,
    em_kappa: () => 0.25,
    field_substeps: () => 1,
    mass: () => 0.5,
    g: () => 0.1,
    e_max: () => 1,
    alpha: () => 0.5,
    capacity: () => 20,
    gravity_mode: () => 0,
    gravity_gamma: () => 1e-6,
    get_image_ptr: () => (imgLenOverride === 0 ? 1 : 64),
    get_image_len: () => (imgLenOverride !== null ? imgLenOverride : w * h * 4),
    set_view() {},
    set_render_mode() {},
    set_g() {},
    set_e_max() {},
    set_mass() {},
    set_neighbor_coupling() {},
    set_capacity() {},
    set_brightness_gamma() {},
    set_field_substeps() {},
    set_em() {},
    set_gravity() {},
    set_higgs() {},
    take_message: () => (imgLenOverride === 0 ? 'Memoria insuficiente para asignar los búferes de materia.' : ''),
    free: () => { if (imgLenOverride === 0) freedOom += 1; },
  });
  try {
    stateMod.S.u = null;
    stateMod.S.crashed = false;
    stateMod.S.busy = false;
    stateMod.S.labRunning = false;
    stateMod.setWasm({ memory: { buffer: new ArrayBuffer(128 * 128 * 4 + 1024) } });

    // Non-strict soft OOM on 2d-512 must free the empty-image Universe and fall back cleanly to 2d-128
    universeMod.createUniverse('2d-512', {
      factory: (w, h, dep) => makeMockUniverse(w, h, dep, w === 512 ? 0 : null),
    });
    assert.equal(freedOom, 1, 'HIGH-01: soft-OOM Universe must be freed before fallback');
    assert.equal(stateMod.S.grid, '2d-128', 'HIGH-01: soft OOM must trigger 2d-128 fallback');
    assert.equal(stateMod.S.crashed, false, 'HIGH-01: soft OOM fallback must not crash the app');

    // Strict soft OOM must throw RangeError and still restore a healthy 2d-128 fallback
    assert.throws(
      () => universeMod.createUniverse('2d-512', {
        strict: true,
        factory: (w, h, dep) => makeMockUniverse(w, h, dep, w === 512 ? 0 : null),
      }),
      RangeError,
    );
    assert.equal(freedOom, 2);
    assert.equal(stateMod.S.grid, '2d-128');

    // ensureViews() must refuse truncated/empty image buffer instead of reading WASM byte 0x1
    stateMod.S.W = 8;
    stateMod.S.H = 8;
    stateMod.S.u = makeMockUniverse(8, 8, 1, 0);
    assert.throws(() => stateMod.ensureViews(), RangeError, 'HIGH-01: ensureViews must reject get_image_len() === 0');

    // 3. HIGH-03: Exp 94 finally block must NOT call stop_w_condensate_record on a freed Universe after mid-run OOM
    const { registerSmPairs } = await import('../../js/experiments/sm-pairs.js');
    const expMap = new Map();
    const apiStub = {
      S: stateMod.S,
      addExperiment: (exp) => expMap.set(exp.id, exp),
      f64view: () => new Float64Array(4),
      runInWorker: async () => 0,
      decayRate: async () => 0,
      nodeLabel: () => '0',
      nodeOdd: () => false,
      SM_SPECIES: [],
      plLab: () => ({}),
      yieldFrame: async () => {},
      scenarioUniverse: () => makeMockUniverse(8, 8, 1),
      colourDir: () => new Float32Array(8),
      cubicInv: () => 0,
      schPred: () => 1,
      higgsPred: () => 1,
      wPred: () => 1,
      zPred: () => 1,
      shellPower: () => [],
      resonantShells: () => ({ w: { mu: 0, k2: 0 }, z: { mu: 0, k2: 0 } }),
    };
    registerSmPairs(apiStub, { auxScenario: () => makeMockUniverse(8, 8, 1) });
    const exp94 = expMap.get(94);
    assert.ok(exp94, 'Exp 94 must be registered');
    let createCalls = 0;
    let freedStopCalls = 0;
    const makeEwStub = () => {
      let freed = false;
      const stub = {
        set_field_substeps() {},
        set_em() {},
        set_electroweak_couplings() {},
        set_higgs() {},
        set_w_condensate() {},
        w_condensate_rates: () => [0.001, 0.001],
        w_condensate_series: () => [2, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7, 0, 0, 0],
        stop_w_condensate_record() {
          if (freed) {
            freedStopCalls += 1;
            throw new Error('use-after-free on freed Universe');
          }
        },
        _markFreed() { freed = true; },
      };
      return stub;
    };
    let activeStub = null;
    await assert.rejects(
      exp94.run({
        universe() {
          createCalls += 1;
          if (activeStub) activeStub._markFreed();
          if (createCalls === 2) {
            stateMod.S.u = null;
            throw new RangeError('simulated OOM on 2nd ew()');
          }
          activeStub = makeEwStub();
          stateMod.S.u = activeStub;
          return activeStub;
        },
        async run() {},
        progress() {},
      }),
      /simulated OOM on 2nd ew/,
    );
    assert.equal(freedStopCalls, 0, 'HIGH-03: Exp 94 finally must not call stop_w_condensate_record on freed Universe');
  } finally {
    Object.assign(stateMod.S, prevS);
    stateMod.setWasm(prevWasm);
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    globalThis.ImageData = prevImageData;
  }

  // 4. Real WASM SIMD128 verification: null ptr on released e_eff & live self-aliasing safety directly on pkg/
  if (hasWasmOrFail(t)) {
    const { mod: wasmExports } = await ensureWasmInit();
    const { QuantumSpacetimeUniverse } = wasmExports;
    const u = new QuantumSpacetimeUniverse(16, 16, 1, 0.5, 0.1, 1.0);
    const refU = new QuantumSpacetimeUniverse(16, 16, 1, 0.5, 0.1, 1.0);
    const snapU = new QuantumSpacetimeUniverse(16, 16, 1, 0.5, 0.1, 1.0);
    try {
      u.inject_wavepacket(6, 7, 0, 2.5, 25, 0.15, -0.05, 0, 0.2);
      const norm0 = u.total_norm();
      // Self-copy calls must be safe no-ops and MUST NOT brick `u`
      u.copy_field_from(u);
      u.copy_em_from(u);
      u.copy_gauge_from(u);
      assert.ok(Math.abs(u.total_norm() - norm0) < 1e-9, 'HIGH-02: self copy_*_from must keep handle alive and norm intact');

      // Self-superposition add_field_from(u, ...) must match ref.add_field_from(snap, ...) without bricking `u`
      refU.copy_field_from(u);
      snapU.copy_field_from(u);
      u.add_field_from(u, 4, -2, 0, 0.6);
      refU.add_field_from(snapU, 4, -2, 0, 0.6);
      assert.ok(
        Math.abs(u.total_norm() - refU.total_norm()) < 1e-6,
        `HIGH-02: self add_field_from must match cross-instance superposition (${u.total_norm()} vs ${refU.total_norm()})`,
      );
      u.step();
      assert.ok(Number.isFinite(u.total_norm()), 'HIGH-02: handle must remain fully usable after self-aliasing calls');

      // HIGH-01: switching to Light releases e_eff; e_eff_ptr() must be 0 (null), never dangling 0x4
      u.set_scenario(4);
      assert.equal(u.e_eff_len(), 0);
      assert.equal(u.e_eff_ptr(), 0, 'HIGH-01: released e_eff must export null pointer (0), never dangling 0x4');
    } finally {
      u.free();
      refU.free();
      snapU.free();
    }
  }
});
