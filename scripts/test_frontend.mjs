#!/usr/bin/env node
/**
 * Automated Node.js unit & WASM SIMD128 runtime test suite for QCA Spacetime Lab.
 * Runs with built-in `node:test` and `node:assert/strict` (zero npm dependencies).
 *
 * Usage:
 *   node --test scripts/test_frontend.mjs
 */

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
  ensureWasmInit,
  createMockCanvas2D,
  createMockDocument,
  withRestoredGlobals,
  withRestoredState,
} from './test_helpers.mjs';
import { fmt, peakFreq, quadFit, linFit } from '../js/utils.js';
import { readF32View, readF64View, readF64Slice } from '../js/wasm-mem.js';
import { ALLOWED_TASKS, executeAllowedTask } from '../js/worker-tasks.js';
import { createWorkerClient } from '../js/worker-client.js';
import { setLangState } from '../js/i18n.js';
import { drawPlot } from '../js/plots.js';

test('WASM artifact presence guard (fails fast in CI / REQUIRE_WASM=1)', () => {
  if (REQUIRE_WASM) {
    assert.ok(
      fs.existsSync(WASM_PATH),
      `Missing required WASM artifact at ${WASM_PATH} (run: node scripts/build_wasm.mjs)`,
    );
  }
});

test('utils.fmt handles finite numbers, non-finite values, and invalid types', () => {
  assert.equal(fmt(3.14159, 2), '3.14');
  assert.equal(fmt(0, 3), '0.000');
  assert.equal(fmt(NaN, 2), '—');
  assert.equal(fmt(Infinity, 2), '—');
  assert.equal(fmt(-Infinity, 2), '—');
  assert.equal(fmt('abc', 2), '—');
  assert.equal(fmt(null, 2), '—');
  assert.equal(fmt(undefined, 2), '—');
});

test('utils.peakFreq recovers exact frequency with precomputed Hann window under high DC offset', () => {
  const wTrue = 0.27;
  const n = 160;
  const ys = Array.from({ length: n }, (_, t) => 1e5 + 0.05 * Math.cos(wTrue * t + 0.7));
  const wFit = peakFreq(ys, 0.05, 0.55);
  assert.ok(Number.isFinite(wFit) && Math.abs(wFit - wTrue) < 2e-3, `peakFreq got ${wFit} vs ${wTrue}`);
  assert.ok(Number.isNaN(peakFreq([1.0], 0.1, 0.5)));
});

test('utils.linFit, quadFit, and canonical wasm-mem readers edge cases', () => {
  const xs = [0, 1, 2, 3, 4];
  const lin = linFit(xs, xs.map((x) => 2.5 * x - 1.0));
  assert.ok(Math.abs(lin.b - 2.5) < 1e-10 && Math.abs(lin.a + 1.0) < 1e-10);
  const quad = quadFit(xs, xs.map((x) => 0.5 * x * x - 3.0 * x + 2.0));
  assert.ok(Math.abs(quad.c - 0.5) < 1e-10 && Math.abs(quad.b + 3.0) < 1e-10 && Math.abs(quad.a - 2.0) < 1e-10);

  const buf = new ArrayBuffer(64);
  new Float32Array(buf, 4, 3).set([1.25, -0.5, 2.0]);
  assert.deepEqual(Array.from(readF32View(buf, 4, 3)), [1.25, -0.5, 2.0]);
  assert.equal(readF32View(buf, 2, 0).length, 0);
  assert.throws(() => readF32View(buf, 2, 2), RangeError); // unaligned f32
  assert.throws(() => readF32View(buf, 60, 2), RangeError); // OOB f32

  new Float64Array(buf, 8, 3).set([1.5, -2.5, 4.0]);
  const view = readF64View(buf, 8, 3);
  const copy = readF64Slice(buf, 8, 3);
  assert.deepEqual(Array.from(view), [1.5, -2.5, 4.0]);
  assert.deepEqual(Array.from(copy), [1.5, -2.5, 4.0]);
  assert.notEqual(copy.buffer, buf, 'readF64Slice must detach from WASM memory');
  assert.equal(readF64Slice(buf, 4, 0).length, 0);
  assert.throws(() => readF64Slice(buf, 0, 2), RangeError); // null ptr
  assert.throws(() => readF64Slice(buf, 4, 2), RangeError); // unaligned
  assert.throws(() => readF64Slice(buf, 56, 4), RangeError); // OOB
  assert.throws(() => readF64Slice(null, 8, 1), TypeError); // bad buffer
});

test('worker-tasks allowlist, argument validation, and pointer bounds checks', () => {
  assert.equal(ALLOWED_TASKS.pair_rate_decay_window.mode, 'scalar');
  assert.equal(ALLOWED_TASKS.via_a_coupled_yee4_3d.mode, 'typedArray');
  assert.equal(ALLOWED_TASKS.wigner_open_oscillator.mode, 'wigner');

  const mem = { buffer: new ArrayBuffer(256) };
  new Float64Array(mem.buffer, 16, 4).set([10, 20, 30, 40]);

  const mockU = {
    pair_rate_decay_window: (...args) => args.reduce((a, b) => a + b, 0),
    via_a_coupled_yee4_3d: () => new Float64Array([11, 22, 33, 44]),
    wigner_open_oscillator: () => new Float64Array(11).fill(1.25),
    wigner_grid_size: () => {
      // Simulate WASM memory growth returning a fresh ArrayBuffer before reading grid
      const grown = new ArrayBuffer(512);
      new Float64Array(grown, 16, 4).set([1, 2, 3, 4]);
      mem.buffer = grown;
      return 2;
    },
    wigner_grid_ptr: () => 16,
  };

  const sc = executeAllowedTask(mockU, mem, 'pair_rate_decay_window', [0, 0, 0.05, 0.2, 1e-4, 200, 0.1, 0.5, 0.01]);
  assert.ok(Number.isFinite(sc.out));

  // Verify typedArray batch export clones cleanly and transfers buffer
  const ta = executeAllowedTask(mockU, mem, 'via_a_coupled_yee4_3d', [0.25]);
  assert.deepEqual(Array.from(ta.out), [11, 22, 33, 44]);
  assert.equal(ta.transfer.length, 1);

  // Verify wigner reads typed stats + re-reads mem.buffer after wigner_grid_size()
  const wg = executeAllowedTask(mockU, mem, 'wigner_open_oscillator', [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 2, 4.0]);
  assert.equal(wg.out.stats.length, 11);
  assert.deepEqual(Array.from(wg.out.grid), [1, 2, 3, 4]);
  assert.equal(wg.transfer.length, 2);

  assert.throws(() => executeAllowedTask(mockU, mem, 'eval', []), /Disallowed worker task/);
  assert.throws(() => executeAllowedTask(mockU, mem, 'pair_rate_decay_window', [NaN]), TypeError);
  assert.throws(() => executeAllowedTask(mockU, mem, 'pair_rate_decay_window', [Infinity]), TypeError);
  assert.throws(() => executeAllowedTask(mockU, mem, 'pair_rate_decay_window', new Array(17).fill(0)), TypeError);
  assert.throws(() => readF64Slice(mem.buffer, 0, 2), RangeError);
  assert.throws(() => readF64Slice(mem.buffer, 12, 2), RangeError);
  assert.equal(readF64Slice(mem.buffer, 4, 0).length, 0);
});

test('plots.drawPlot uses DPR scaling, clipping, constant high-magnitude range, and ImageData heatmap', async () => {
  const prevLang = setLangState('en');
  const ops = [];
  const offCtx = createMockCanvas2D({ ops });
  try {
    await withRestoredGlobals({
      window: { devicePixelRatio: 2 },
      document: {
        createElement: (tag) => {
          assert.equal(tag, 'canvas');
          return { width: 0, height: 0, getContext: () => offCtx };
        },
      },
    }, () => {
      let mainCtx = createMockCanvas2D({ ops });
      const canvas = {
        width: 0,
        height: 0,
        getBoundingClientRect: () => ({ width: 320, height: 180 }),
        getContext: () => mainCtx,
      };

      // 1. Constant 1e17 series + clipping + DPR=2
      drawPlot(canvas, {
        xlabel: 'x',
        ylabel: 'y',
        series: [{ x: [1e17, 1e17], y: [1e17, 1e17], color: '#58a6ff', label: 'const' }],
      });
      assert.equal(canvas.width, 640);
      assert.equal(canvas.height, 360);
      assert.ok(ops.some((o) => o[0] === 'clip'), 'series plot must clip');

      // 2. Heatmap uses ImageData + drawImage (zero N^2 fillRect) & localized EN label
      ops.length = 0;
      mainCtx = createMockCanvas2D({ ops });
      drawPlot(canvas, {
        xlabel: 'q',
        ylabel: 'p',
        heatmap: { n: 4, lim: 3.0, wmin: -0.25, data: Float64Array.from({ length: 16 }, (_, i) => (i - 8) * 0.05) },
      });
      assert.ok(ops.some((o) => o[0] === 'putImageData' && o[1] === 4 && o[2] === 4), 'heatmap should write ImageData');
      assert.ok(ops.some((o) => o[0] === 'drawImage'), 'heatmap should blit via drawImage');
      assert.equal(ops.filter((o) => o[0] === 'fillRect').length, 0, 'ImageData heatmap should emit 0 fillRect calls');
      assert.ok(ops.some((o) => o[0] === 'fillText' && String(o[1]).includes('min ')), 'EN localization expected');
    });
  } finally {
    setLangState(prevLang);
  }
});

test('WASM SIMD128 runtime smoke & physics/render/memory regression test', { skip: SKIP_WASM }, async () => {
  const mod = await import('../pkg/qca_spacetime_lab.js');
  const wasm = mod.initSync({ module: fs.readFileSync(WASM_PATH) });
  const mem = wasm.memory;
  const { QuantumSpacetimeUniverse } = mod;

  // 1. 2D packet injection, strong nonlinear SIMD128 phase (|x| > 4096 fallback + Cody-Waite), norm conservation
  const u2 = new QuantumSpacetimeUniverse(16, 16, 1, 0.5, 5000.0, 1.0);
  try {
    u2.inject_energy_blob(8, 8, 0, 2.0, 10.0);
    const n0 = u2.total_norm();
    assert.ok(Number.isFinite(n0) && n0 > 1.0, `Expected non-zero injected norm, got ${n0}`);
    u2.step_n(20);
    const n1 = u2.total_norm();
    assert.ok(Number.isFinite(n1) && Math.abs(n1 - n0) / n0 < 1e-4, `2D norm drift: ${n0} -> ${n1}`);

    // 2. w_condensate_rates, pairs edge cases, open_quantum symmetry & spinodal, analog Gaussian r=4 & overflow
    const rates = u2.w_condensate_rates(0, 1);
    assert.equal(rates.length, 2);
    assert.equal(u2.pair_rate_decay_window(0, 0, 0.05, 0.2, 1e-4, 200, 0.1, 0.1, 0.01), 0.0);
    assert.ok(Number.isNaN(u2.pair_rate_schwinger(0.1, 1e-5, 64, 0.0)));

    const vPos = Array.from(u2.false_vacuum_lockdown(0.5, 1.0, 0.15, 0.5, 0.2, 1, 4.0, 80));
    const vNeg = Array.from(u2.false_vacuum_lockdown(0.5, 1.0, -0.15, 0.5, 0.2, 1, 4.0, 80));
    assert.ok(Math.abs(vPos[0] - vNeg[0]) < 1e-12, 'false_vacuum_lockdown must be symmetric in ±eps');

    const vSp = Array.from(u2.false_vacuum_lockdown(0.05, 0.5, 1.0, 0.5, 0.0, 0, 4.0, 80));
    assert.ok(Number.isNaN(vSp[0]) && vSp[9] === 0);

    const pAn = u2.gaussian_desqueezing_run(0.0, 1.0, 0.0, 0.0, 0.0, 4.0, 400);
    const vAn = Array.from(new Float64Array(mem.buffer, pAn, 7));
    assert.ok(Math.abs(vAn[0] - 1.0) < 1e-4 && Math.abs(vAn[3] - 0.5) < 1e-3);

    const pOv = u2.gaussian_desqueezing_run(0.0, 10.0, 0.0, 0.0, 0.0, 50.0, 200);
    const vOv = Array.from(new Float64Array(mem.buffer, pOv, 7));
    assert.ok(Number.isNaN(vOv[0]), 'gaussian overflow must propagate NaN');

    u2.hawking_cancel();
    assert.equal(u2.field_energy_density_len(), 0);
    assert.equal(u2.soliton_stats_len(), 0);
  } finally {
    u2.free();
  }

  // 3. 3D lattice (8^3): injection, norm conservation, render_rgba() non-black, clear() gravity & Gauss
  const u3 = new QuantumSpacetimeUniverse(8, 8, 8, 0.5, 0.1, 1.0);
  try {
    u3.set_gravity(2, 0.05);
    u3.set_em(2, 0.5, 0.25);
    u3.inject_wavepacket(4, 4, 4, 1.5, 8.0, 0.2, 0.0, 0.0, 0.0);
    const n0 = u3.total_norm();
    u3.step_n(6);
    const n1 = u3.total_norm();
    assert.ok(Number.isFinite(n1) && Math.abs(n1 - n0) / n0 < 1e-4, `3D norm drift: ${n0} -> ${n1}`);
    u3.render_rgba();
    const img3 = new Uint8Array(mem.buffer, u3.get_image_ptr(), 8 * 8 * 4);
    let lit3 = 0;
    for (let i = 0; i < img3.length; i += 4) if (img3[i] || img3[i + 1] || img3[i + 2]) lit3++;
    assert.ok(lit3 > 0, '3D render_rgba() must produce visible pixels');

    u3.clear();
    u3.step_n(4);
    assert.equal(u3.gravity_phi_range(), 0);
    assert.ok(u3.gauss_residual() < 1e-12);
  } finally {
    u3.free();
  }

  // 4. Vacuum SU(2) gluon mode 4 & vacuum gravity mode 2 rendering non-black
  const ug = new QuantumSpacetimeUniverse(8, 8, 1, 0.5, 0.0, 1.0);
  try {
    ug.set_gauge_group(2);
    ug.set_em(2, 0.5, 0.25);
    ug.set_colour_flux_tube(4, 4, 1.5, 2);
    ug.set_render_mode(4);
    ug.render_rgba();
    const imgG = new Uint8Array(mem.buffer, ug.get_image_ptr(), 8 * 8 * 4);
    let litG = 0;
    for (let i = 0; i < imgG.length; i += 4) if (imgG[i] || imgG[i + 1] || imgG[i + 2]) litG++;
    assert.ok(litG > 0, 'Vacuum SU(2) gluon field must render visible pixels');

    // 5. P0 regression: autonomous engines (buffer_read freed) tolerate add_wall / mask_near_dirac_wall / add_field_from
    ug.set_scenario(4); // Light
    const ug2 = new QuantumSpacetimeUniverse(8, 8, 1, 0.5, 0.0, 1.0);
    try {
      ug2.set_scenario(4);
      ug.add_wall(1, 1, 0, 2, 2, 1);
      ug.mask_near_dirac_wall(2);
      ug.add_field_from(ug2, 0, 0, 0, 0.0);
    } finally {
      ug2.free();
    }

    // 6. P0 regression: hawking_begin clamps u32::MAX ramp to 50_000 and finishes instantaneously
    ug.set_scenario(10);
    ug.acoustic_strip_init(64, 2, -0.05, -0.01, 20.0, 1.35);
    assert.equal(ug.hawking_begin(0, 0xffffffff, 4, 32), true);
    const vinfo = ug.hawking_vacuum_info();
    assert.equal(vinfo[2], 50000);
    assert.equal(ug.hawking_advance(100), 1);
    const lobe = ug.hawking_lobe(0.5, 0.1, 0.5, 0.1);
    assert.ok(lobe.length >= 4);
    ug.hawking_cancel();
  } finally {
    ug.free();
  }
});

test('P0 regression: worker-client main-thread RuntimeError escalates via onFatal and skips buffer reset', async () => {
  const prevWorker = globalThis.Worker;
  const prevRaf = globalThis.requestAnimationFrame;
  try {
    globalThis.Worker = undefined;
    globalThis.requestAnimationFrame = (cb) => setTimeout(() => cb(0), 0);

    let fatalSeen = null;
    let resetCalls = 0;
    const client = createWorkerClient({
      getWasm: () => ({ memory: { buffer: new ArrayBuffer(64) } }),
      getPlLab: () => ({
        pair_rate_decay_window: () => {
          throw new WebAssembly.RuntimeError('unreachable');
        },
      }),
      resetPlLabBuffers: () => { resetCalls++; },
      isCancelled: () => false,
      getCancelMessage: () => 'cancelled',
      onCancel: () => {},
      onFatal: (err) => { fatalSeen = err; },
    });

    await assert.rejects(
      () => client.runInWorker('pair_rate_decay_window', [0]),
      WebAssembly.RuntimeError,
    );
    assert.ok(fatalSeen instanceof WebAssembly.RuntimeError, 'onFatal must be called on main-thread WASM trap');
    assert.equal(resetCalls, 0, 'resetPlLabBuffers must be skipped after a fatal WASM trap');
  } finally {
    globalThis.Worker = prevWorker;
    globalThis.requestAnimationFrame = prevRaf;
  }
});

test('P0 regression: runExperiment finally unlocks UI on RuntimeError and createUniverse({ strict: true }) rethrows', async () => {
  const prevConsoleError = console.error;
  const { doc, getEl } = createMockDocument({
    autoCreate: true,
    elementOpts: { rectWidth: 0, rectHeight: 0 },
  });
  try {
    console.error = () => {};
    await withRestoredGlobals({
      document: doc,
      window: { devicePixelRatio: 1 },
    }, async () => {
      const stateMod = await import('../js/state.js');
      const labUi = await import('../js/lab-ui.js');
      const univMod = await import('../js/universe.js');

      // 1. runExperiment catches WebAssembly.RuntimeError, sets S.crashed, shows fatal banner, and ALWAYS clears S.busy
      const prevExpLen = labUi.EXP.length;
      await withRestoredState(stateMod, async () => {
        try {
          stateMod.S.u = {
            width() { throw new WebAssembly.RuntimeError('poisoned'); },
            gauge_group() { throw new WebAssembly.RuntimeError('poisoned'); },
            higgs_mode() { throw new WebAssembly.RuntimeError('poisoned'); },
          };
          stateMod.S.crashed = false;
          stateMod.S.busy = false;
          stateMod.S.labRunning = false;
          stateMod.S.plBusy = false;
          getEl('fatal-banner').hidden = true;

          labUi.addExperiment({
            id: 9999,
            title: 'Trap Test',
            desc: 'test',
            async run() {
              throw new WebAssembly.RuntimeError('unreachable');
            },
          });
          await labUi.runExperiment(9999);
          assert.equal(stateMod.S.crashed, true, 'S.crashed must be set on RuntimeError');
          assert.equal(stateMod.S.busy, false, 'S.busy must be cleared even when WASM is poisoned');
          assert.equal(stateMod.S.labRunning, false, 'S.labRunning must be cleared');
          assert.equal(stateMod.S.u, null, 'S.u must be cleared after fatal WASM trap');
          assert.equal(getEl('fatal-banner').hidden, false, 'fatal-banner must be shown on RuntimeError');

          // 2. createUniverse({ strict: true }) must throw on allocation failure instead of silently falling back
          stateMod.S.crashed = false;
          stateMod.S.u = null;
          let calls = 0;
          const mockFallback = () => ({
            width: () => 128,
            height: () => 128,
            depth: () => 1,
            dim: () => 2,
            channels: () => 4,
            free() {},
          });
          const strictFactory = (w) => {
            calls++;
            if (w === 256) throw new RangeError('simulated OOM');
            return mockFallback();
          };
          assert.throws(
            () => univMod.createUniverse('2d-256', { strict: true, factory: strictFactory }),
            /simulated OOM/,
          );
          assert.equal(calls, 2, 'strict OOM should restore safe 128² fallback after rejecting');
          assert.equal(stateMod.S.grid, '2d-128');

          // 3. createUniverse({ strict: true }) must also throw when WASM silently clamps oversized geometry
          if (fs.existsSync(WASM_PATH)) {
            await ensureWasmInit();
            assert.throws(
              () => univMod.createUniverse('2d-4096x4096', { strict: true }),
              RangeError,
            );
            assert.equal(stateMod.S.grid, '2d-128');
          }
        } finally {
          if (stateMod.S.u && typeof stateMod.S.u.free === 'function') {
            try { stateMod.S.u.free(); } catch (_) { /* ignore */ }
          }
          labUi.EXP.length = prevExpLen;
        }
      });
    });
  } finally {
    console.error = prevConsoleError;
  }
});

test('ES module graph across js/, js/phases/, and js/experiments/ is strictly acyclic and links cleanly', async () => {
  const jsDir = path.join(ROOT, 'js');
  const phasesDir = path.join(jsDir, 'phases');
  const expDir = path.join(jsDir, 'experiments');
  const files = [
    ...fs.readdirSync(jsDir).filter((f) => f.endsWith('.js')).map((f) => `js/${f}`),
    ...fs.readdirSync(phasesDir).filter((f) => f.endsWith('.js')).map((f) => `js/phases/${f}`),
    ...fs.readdirSync(expDir).filter((f) => f.endsWith('.js')).map((f) => `js/experiments/${f}`),
  ];
  assert.ok(files.length >= 28, `Expected modularized ES files, found ${files.length}`);

  const graph = new Map();
  const importRe = /(?:import|export)\s+[\s\S]*?\s+from\s+['"]([^'"]+)['"]/g;
  for (const f of files) {
    const txt = fs.readFileSync(path.join(ROOT, f), 'utf8');
    const deps = [];
    for (const m of txt.matchAll(importRe)) {
      const spec = m[1];
      if (spec.startsWith('./') || spec.startsWith('../')) {
        deps.push(path.posix.normalize(path.posix.join(path.posix.dirname(f), spec)));
      }
    }
    graph.set(f, deps);
  }

  const visit = new Map();
  const dfs = (u, trail) => {
    visit.set(u, 1);
    for (const v of graph.get(u) || []) {
      assert.notEqual(visit.get(v), 1, `Circular ES import detected: ${[...trail, v].join(' -> ')}`);
      if (!visit.get(v)) dfs(v, [...trail, v]);
    }
    visit.set(u, 2);
  };
  for (const f of files) {
    if (!visit.get(f)) dfs(f, [f]);
  }

  // Link Layer 7 (controls.js) through Node's native ESM resolver (validates every named import/export across Layers 0..7)
  const ctrl = await import('../js/controls.js');
  assert.equal(typeof ctrl.bindPreBootUI, 'function');
  assert.equal(typeof ctrl.bindSimulationControls, 'function');
});

test('registerExperiments registers all 143 experiments in canonical order across 9 submodules', async () => {
  const { registerExperiments } = await import('../js/experiments.js');
  const exps = [];
  const noop = () => {};
  registerExperiments({
    Universe: class {},
    S: {},
    addExperiment: (e) => exps.push(e),
    sliderSet: noop,
    scenarioUniverse: noop,
    f32view: noop,
    f64view: noop,
    applyGroupUI: noop,
    plLab: noop,
    runInWorker: noop,
    analogConfigure: noop,
    setGravUI: noop,
    SM_SPECIES: [],
    nodeLabel: noop,
    nodeOdd: noop,
    schPred: noop,
    higgsPred: noop,
    wPred: noop,
    zPred: noop,
    decayRate: noop,
    colourDir: noop,
    cubicInv: noop,
    shellPower: noop,
    resonantShells: noop,
    yieldFrame: noop,
  });
  assert.equal(exps.length, 143, `Expected 143 experiments, got ${exps.length}`);
  const ids = exps.map((e) => e.id);
  assert.equal(new Set(ids).size, 143, 'Experiment IDs must be unique');
  assert.equal(ids[0], 1);
  assert.equal(ids[ids.length - 1], 143);
  for (const e of exps) {
    assert.equal(typeof e.title, 'string');
    assert.equal(typeof e.desc, 'string');
    assert.equal(typeof e.run, 'function');
  }
});

test('P1: ALLOWED_TASKS matches WASM exports, rejects sparse arrays / DataView, and worker-client falls back on pre-boot onerror', async () => {
  const { ALLOWED_TASKS, executeAllowedTask } = await import('../js/worker-tasks.js');
  const { createWorkerClient } = await import('../js/worker-client.js');

  // 1. Every allowlisted task method (and declared lenGetter) must exist on QuantumSpacetimeUniverse.prototype
  if (fs.existsSync(WASM_PATH) || REQUIRE_WASM) {
    const mod = await import('../pkg/qca_spacetime_lab.js');
    const proto = mod.QuantumSpacetimeUniverse.prototype;
    const missing = Object.keys(ALLOWED_TASKS).filter((k) => typeof proto[k] !== 'function');
    assert.deepEqual(missing, [], `Missing WASM methods for ALLOWED_TASKS: ${missing.join(', ')}`);
    const missingGetters = Object.entries(ALLOWED_TASKS)
      .filter(([, spec]) => spec.lenGetter && typeof proto[spec.lenGetter] !== 'function')
      .map(([k, spec]) => `${k} -> ${spec.lenGetter}`);
    assert.deepEqual(missingGetters, [], `Missing WASM lenGetter methods: ${missingGetters.join(', ')}`);
  }

  // 2. Sparse arrays and DataView outputs must be rejected
  const mem = new WebAssembly.Memory({ initial: 1 });
  const sparse = new Array(2);
  sparse[1] = 1;
  assert.throws(
    () => executeAllowedTask({ pair_rate_decay_window: () => 0 }, mem, 'pair_rate_decay_window', sparse),
    TypeError,
  );
  assert.throws(
    () => executeAllowedTask(
      { dirac_strip_modes: () => new DataView(new ArrayBuffer(8)) },
      mem,
      'dirac_strip_modes',
      [1],
    ),
    TypeError,
  );

  // 3. Async pre-boot w.onerror falls back transparently to main thread and disables further worker creation
  const prevRaf = globalThis.requestAnimationFrame;
  globalThis.requestAnimationFrame = (fn) => setTimeout(fn, 0);
  try {
    let createdWorkers = 0;
    let mainThreadCalls = 0;
    class FailingBootWorker {
      constructor() {
        createdWorkers++;
      }
      postMessage() {
        setTimeout(() => {
          if (this.onerror) this.onerror({ message: 'Module worker blocked by CSP' });
        }, 0);
      }
      terminate() {}
    }
    const client = createWorkerClient({
      getWasm: () => ({ memory: mem }),
      getPlLab: () => ({
        pair_rate_decay_window(a, b) {
          mainThreadCalls++;
          return a + b;
        },
      }),
      resetPlLabBuffers: () => {},
      isCancelled: () => false,
      getCancelMessage: () => 'cancelled',
      WorkerCtor: FailingBootWorker,
    });

    const r1 = await client.runInWorker('pair_rate_decay_window', [2, 3]);
    const r2 = await client.runInWorker('pair_rate_decay_window', [10, 5]);
    assert.equal(r1, 5);
    assert.equal(r2, 15);
    assert.equal(createdWorkers, 1, 'Worker should not be recreated after pre-boot failure');
    assert.equal(mainThreadCalls, 2);
  } finally {
    globalThis.requestAnimationFrame = prevRaf;
  }
});

test('P1: classic js/file-guard.js activates on file:// and stays silent on http:', () => {
  const src = fs.readFileSync(path.join(ROOT, 'js', 'file-guard.js'), 'utf8');
  const runGuard = (protocol, legacyBody = false) => {
    let replaced = null;
    const makeNode = (tag) => ({
      tag,
      className: '',
      textContent: '',
      children: [],
      append(...nodes) { this.children.push(...nodes); },
      appendChild(node) { this.children.push(node); return node; },
    });
    const body = legacyBody
      ? {
        children: [{ tag: 'old' }],
        get firstChild() { return this.children[0] || null; },
        removeChild(n) {
          const i = this.children.indexOf(n);
          if (i >= 0) this.children.splice(i, 1);
          return n;
        },
        appendChild(n) {
          this.children.push(n);
          replaced = this.children.slice();
          return n;
        },
      }
      : {
        replaceChildren(...nodes) { replaced = nodes; },
      };
    const sandbox = {
      window: { location: { protocol } },
      document: {
        readyState: 'complete',
        body,
        createElement: makeNode,
        addEventListener() {},
      },
    };
    vm.runInNewContext(src, sandbox);
    return replaced;
  };

  assert.equal(runGuard('http:'), null, 'file-guard must stay silent over http:');
  assert.equal(runGuard('https:'), null, 'file-guard must stay silent over https:');
  const nodes = runGuard('file:');
  assert.ok(Array.isArray(nodes) && nodes.length === 1, 'file-guard must replace body on file://');
  assert.equal(nodes[0].className, 'boot-err');
  assert.ok(nodes[0].children.some((c) => c.textContent.includes('file://')));
  const legacyNodes = runGuard('file:', true);
  assert.ok(Array.isArray(legacyNodes) && legacyNodes.length === 1, 'file-guard must work without replaceChildren');
  assert.equal(legacyNodes[0].className, 'boot-err');
});

test('P1: lazy compute_power_spectrum in drawDiag, dirty flag separation, #lang-seg busy gating, and applyScenario S.an preservation', async () => {
  const langBtns = [{ disabled: false, dataset: { lang: 'es' } }, { disabled: false, dataset: { lang: 'en' } }];
  let diagStrokeCount = 0;
  const diagCoords = [];
  const { doc, getEl } = createMockDocument({
    autoCreate: true,
    querySelectorAll: (sel) => (sel === '#lang-seg button' ? langBtns : []),
    elementOpts: {
      ctxOpts: {
        onMoveTo: (x, y) => diagCoords.push([x, y]),
        onLineTo: (x, y) => diagCoords.push([x, y]),
        onStroke: () => { diagStrokeCount++; },
      },
    },
  });
  const prevDocument = globalThis.document;
  const prevWindow = globalThis.window;
  try {
    globalThis.document = doc;
    globalThis.window = { devicePixelRatio: 1 };

    const stateMod = await import('../js/state.js');
    const renderMod = await import('../js/render.js');
    const univMod = await import('../js/universe.js');
    const phasesMod = await import('../js/phases.js');
    stateMod.refreshCanvasBindings();

    const prevS = { ...stateMod.S };
    try {
      // 1. Dirty flag separation: markRenderDirty / markOverlayDirty must NOT set diagDirty or spectrumDirty
      stateMod.S.dirty = false;
      stateMod.S.overlayDirty = false;
      stateMod.S.diagDirty = false;
      stateMod.S.spectrumDirty = false;
      stateMod.markOverlayDirty();
      assert.equal(stateMod.S.overlayDirty, true);
      assert.equal(stateMod.S.dirty, false);
      assert.equal(stateMod.S.diagDirty, false);
      assert.equal(stateMod.S.spectrumDirty, false);

      stateMod.markRenderDirty();
      assert.equal(stateMod.S.dirty, true);
      assert.equal(stateMod.S.overlayDirty, true);
      assert.equal(stateMod.S.diagDirty, false);
      assert.equal(stateMod.S.spectrumDirty, false);

      // 2. drawDiag skips compute_power_spectrum when S.autoSpec handles right panel, and caches per step otherwise
      let fftCalls = 0;
      let step = 10;
      stateMod.S.u = {
        time_step: () => step,
        compute_power_spectrum: () => { fftCalls++; },
        spectrum_len: () => 0,
        spectrum_ptr: () => 0,
        spectrum_dk: () => 0.1,
        total_norm: () => 1,
        g: () => 0,
        e_max: () => 1,
        effective_mass: () => 1,
        set_scenario: () => {},
        take_message: () => 'Solo en 3D',
        gauge_group: () => 1,
        higgs_mode: () => 0,
      };
      stateMod.S.hist = [];
      stateMod.S.scenario = 0;
      stateMod.S.an = null;
      stateMod.S.diagSeries = null;
      stateMod.S.autoSpec = [-0.5, 0.25, 0.0, 1.0, 0.5, 2.0];
      stateMod.S.spectrumDirty = true;
      stateMod.S.lastSpectrumStep = -1;

      const strokesBeforeAuto = diagStrokeCount;
      renderMod.drawDiag();
      assert.equal(fftCalls, 0, 'drawDiag must not run FFT when S.autoSpec draws the right panel');
      assert.ok(stateMod.dctx, 'refreshCanvasBindings must bind mock dctx');
      assert.ok(diagStrokeCount > strokesBeforeAuto, `drawAutoSpec must actually stroke on mock dctx (got ${diagStrokeCount} vs ${strokesBeforeAuto})`);
      assert.ok(diagCoords.length > 0 && diagCoords.every(([x, y]) => Number.isFinite(x) && Number.isFinite(y)), 'all stroke coordinates must be finite');

      stateMod.S.autoSpec = null;
      renderMod.drawDiag();
      assert.equal(fftCalls, 1, 'drawDiag must run FFT once when drawing P(k)');
      renderMod.drawDiag();
      assert.equal(fftCalls, 1, 'drawDiag must reuse cached spectrum at same step without dirty flag');
      step = 11;
      renderMod.drawDiag();
      assert.equal(fftCalls, 2, 'drawDiag must recompute spectrum when time_step advances');

      // 3. setBusy(true/false) disables and re-enables #lang-seg buttons
      univMod.setBusy(true, 'exp');
      assert.ok(langBtns.every((b) => b.disabled === true), '#lang-seg buttons must be disabled when busy');
      univMod.setBusy(false);
      assert.ok(langBtns.every((b) => b.disabled === false), '#lang-seg buttons must be re-enabled when idle');

      // 4. applyScenario preserves S.an when WASM rejects scenario change
      const sentinelAn = { setup: 0, w: 512 };
      const prevHudUpdater = stateMod.registerHudUpdater;
      prevHudUpdater(() => {});
      try {
        stateMod.S.scenario = 10;
        stateMod.S.an = sentinelAn;
        stateMod.S.dim = 2;
        const ok = phasesMod.applyScenario(8);
        assert.equal(ok, false, 'applyScenario should return false when WASM rejects transition');
        assert.equal(stateMod.S.an, sentinelAn, 'S.an must remain intact after rejected scenario transition');
      } finally {
        const hudMod = await import('../js/hud.js');
        stateMod.registerHudUpdater(hudMod.updateHUD);
      }
    } finally {
      Object.assign(stateMod.S, prevS);
    }
  } finally {
    globalThis.document = prevDocument;
    globalThis.window = prevWindow;
    const stateMod = await import('../js/state.js');
    stateMod.refreshCanvasBindings();
  }

  // 5. Verify index.html wires classic file-guard.js, #btn-higgs-apply, #row-inj-colour, and #pl-cdir
  const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  assert.ok(html.includes('<script defer src="./js/file-guard.js"></script>'));
  assert.ok(html.includes('id="btn-higgs-apply"'));
  assert.ok(html.includes('id="row-inj-colour"'));
  assert.match(html, /<option value="all" selected\b/);
});

test('P2: readU8ClampedView bounds validation and worker-tasks zero-copy vs safe WASM-memory slicing', async () => {
  const { readU8ClampedView } = await import('../js/wasm-mem.js');
  const mem = new WebAssembly.Memory({ initial: 1 });

  // 1. readU8ClampedView accepts valid bounds and rejects OOB / zero ptr / huge length
  const view = readU8ClampedView(mem.buffer, 16, 64);
  assert.equal(view.length, 64);
  assert.equal(view.buffer, mem.buffer);
  assert.throws(() => readU8ClampedView(mem.buffer, 0, 4), RangeError);
  assert.throws(() => readU8ClampedView(mem.buffer, mem.buffer.byteLength - 2, 4), RangeError);

  // 2. worker-tasks transfers independent wasm-bindgen TypedArray without redundant copy
  const detached = new Float64Array([1.5, 2.5, 3.5]);
  const rDetached = executeAllowedTask(
    { dirac_strip_modes: () => detached },
    mem,
    'dirac_strip_modes',
    [1],
  );
  assert.equal(rDetached.out, detached, 'Already-detached TypedArray should be transferred zero-copy');
  assert.deepEqual(rDetached.transfer, [detached.buffer]);

  // 3. worker-tasks MUST slice a TypedArray backed by WASM linear memory so mem.buffer is never transferred
  const wasmBacked = new Float64Array(mem.buffer, 16, 3);
  wasmBacked.set([4, 5, 6]);
  const rWasm = executeAllowedTask(
    { dirac_strip_modes: () => wasmBacked },
    mem,
    'dirac_strip_modes',
    [1],
  );
  assert.notEqual(rWasm.out.buffer, mem.buffer, 'WASM-backed view must be copied before transfer');
  assert.deepEqual(Array.from(rWasm.out), [4, 5, 6]);
});

test('P3: i18n coverage (HTML keys, ARIA keys, HUD ES/EN, Exp 46/135/136) and accessibility invariants', async () => {
  const { I18N_EN, I18N_ARIA_EN, EXP_EN, setLangState, tr } = await import('../js/i18n.js');

  // 1. Every data-i18n and data-i18n-aria key in index.html must exist in I18N_EN / I18N_ARIA_EN
  const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  const i18nKeys = [...html.matchAll(/data-i18n="([^"]+)"/g)].map((m) => m[1]);
  const ariaKeys = [...html.matchAll(/data-i18n-aria="([^"]+)"/g)].map((m) => m[1]);
  assert.ok(i18nKeys.length >= 90, `Expected expanded i18n key coverage, got ${i18nKeys.length}`);
  assert.ok(ariaKeys.length >= 12, `Expected static ARIA localization keys, got ${ariaKeys.length}`);
  for (const k of i18nKeys) {
    assert.ok(Object.prototype.hasOwnProperty.call(I18N_EN, k), `Missing I18N_EN key: ${k}`);
  }
  for (const k of ariaKeys) {
    assert.ok(Object.prototype.hasOwnProperty.call(I18N_ARIA_EN, k), `Missing I18N_ARIA_EN key: ${k}`);
  }

  // 2. Every <output id="o-..."> in index.html must carry a matching for="s-..." attribute
  const allOutputs = [...html.matchAll(/<output\b[^>]*>/g)].map((m) => m[0]);
  assert.ok(allOutputs.length >= 50, `Expected >=50 output elements, got ${allOutputs.length}`);
  for (const tag of allOutputs) {
    const idM = tag.match(/\bid="o-([^"]+)"/);
    const forM = tag.match(/\bfor="s-([^"]+)"/);
    assert.ok(idM && forM && idM[1] === forM[1], `Output element missing matching for="s-...": ${tag}`);
  }

  // 3. .seg in styles/main.css must NOT clip focus-visible outlines via overflow: hidden
  const css = fs.readFileSync(path.join(ROOT, 'styles', 'main.css'), 'utf8');
  const segRule = css.match(/\.seg\s*\{[^}]*\}/);
  assert.ok(segRule, 'Expected .seg rule in styles/main.css');
  assert.ok(!/overflow\s*:\s*hidden/.test(segRule[0]), '.seg must not use overflow: hidden (clips focus ring)');

  // 4. Factual accuracy fixes: Exp 46 (1200 steps), EXP_EN[135] (WASM 16,22,28), EXP_EN[136] (no BKT Néel claim)
  const hw = fs.readFileSync(path.join(ROOT, 'js', 'experiments', 'higgs-walls.js'), 'utf8');
  assert.ok(hw.includes('1200 pasos'), 'Exp 46 description should state 1200 pasos');
  assert.ok(EXP_EN[135].desc.includes('16, 22, 28'), 'EXP_EN[135] should reflect WASM sizes {16, 22, 28}');
  assert.ok(!/BKT|Néel/.test(EXP_EN[136].desc), 'EXP_EN[136] should not conflate Exp 139 BKT Néel gap');

  // 5. Live HUD localization (ES vs EN) and <progress aria-label> in renderExperiments
  const prevDocument = globalThis.document;
  const prevWindow = globalThis.window;
  const prevLang = setLangState('es');
  try {
    const elements = new Map();
    const makeEl = (tag) => {
      const attrs = new Map();
      return {
        tagName: tag.toUpperCase(),
        id: '',
        className: '',
        textContent: '',
        hidden: false,
        checked: false,
        value: '20',
        dataset: {},
        children: [],
        setAttribute(k, v) { attrs.set(k, String(v)); },
        getAttribute(k) { return attrs.get(k); },
        addEventListener() {},
        append(...nodes) { this.children.push(...nodes); },
        replaceChildren(...nodes) { this.children = nodes; },
        querySelector() { return null; },
        querySelectorAll() { return []; },
      };
    };
    const getEl = (id) => {
      if (!elements.has(id)) {
        const el = makeEl('div');
        el.id = id;
        elements.set(id, el);
      }
      return elements.get(id);
    };
    globalThis.document = {
      getElementById: getEl,
      querySelector: () => null,
      querySelectorAll: () => [],
      createElement: makeEl,
      createDocumentFragment: () => makeEl('frag'),
      createTextNode: (t) => ({ textContent: t }),
      documentElement: { lang: 'es' },
    };
    globalThis.window = { devicePixelRatio: 1 };

    const stateMod = await import('../js/state.js');
    const hudMod = await import('../js/hud.js');
    const labUi = await import('../js/lab-ui.js');
    const prevS = { ...stateMod.S };
    const prevExpLen = labUi.EXP.length;
    try {
      stateMod.S.u = {
        time_step: () => 12,
        mass: () => 0.5,
        g: () => 0.1,
        e_max: () => 1.0,
        capacity: () => 20.0,
        ipr: () => 1.5,
        total_norm: () => 10.0,
        max_density: () => 0.25,
        capacity_activity: () => 0.0,
        effective_mass: () => 1.1,
        higgs_mode: () => 0,
        em_mode: () => 0,
        gravity_mode: () => 0,
        gauge_group: () => 1,
      };
      stateMod.S.dim = 2;
      stateMod.S.W = 64;
      stateMod.S.H = 64;
      stateMod.S.D = 1;
      stateMod.S.nc = 4;
      stateMod.S.scenario = 0;
      stateMod.S.hist = [];
      stateMod.S.paused = false;
      stateMod.S.fps = 60;
      stateMod.S.solCount = 2;
      stateMod.S.lastHudText = '';
      stateMod.S.lastWarnKey = '';

      setLangState('es');
      hudMod.updateHUD();
      const hudEs = getEl('hud').textContent;
      assert.ok(hudEs.includes('solitones = 2') && hudEs.includes('norma 𝒩'), `Expected ES HUD, got: ${hudEs}`);

      setLangState('en');
      stateMod.S.lastHudText = '';
      hudMod.updateHUD();
      const hudEn = getEl('hud').textContent;
      assert.ok(hudEn.includes('solitons = 2') && hudEn.includes('norm 𝒩'), `Expected EN HUD, got: ${hudEn}`);

      // renderExperiments must set localized aria-label on <progress>
      const prevExpItems = labUi.EXP.slice();
      try {
        labUi.EXP.length = 0;
        labUi.addExperiment({ id: 777, title: 'A11y Check', desc: 'desc', async run() { return { id: 777, rows: [] }; } });
        labUi.renderExperiments();
        const frag = getEl('exps').children[0];
        const card = frag.tagName === 'FRAG' ? frag.children[0] : frag;
        const prog = card.children.find((c) => c.tagName === 'PROGRESS');
        assert.ok(prog, 'Expected <progress> element in rendered experiment card');
        assert.equal(prog.getAttribute('aria-label'), tr('exp_progress_aria', 777));
      } finally {
        labUi.EXP.splice(0, labUi.EXP.length, ...prevExpItems);
      }
    } finally {
      labUi.EXP.length = prevExpLen;
      Object.assign(stateMod.S, prevS);
    }
  } finally {
    setLangState(prevLang);
    globalThis.document = prevDocument;
    globalThis.window = prevWindow;
  }
});

test('P1 audit regressions: Exp 140-143 research group, pure syncControlsFromUniverse, HUD single-eval, setBusy RuntimeError, and pre-boot worker fallback', async () => {
  // 1. EXP_GROUPS.research includes Exp 140-143 and UI labels match 128-143
  const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  assert.ok(html.includes('128–143'), 'index.html research filter button must list 128–143');
  const { I18N_EN } = await import('../js/i18n.js');
  assert.ok(I18N_EN.flt_research.includes('128–143'), `EN flt_research must include 128–143, got: ${I18N_EN.flt_research}`);

  // 2. Background-tab-safe nextFrame() resolves without requestAnimationFrame when document.hidden === true
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevRaf = globalThis.requestAnimationFrame;
  try {
    let rafCalled = false;
    globalThis.requestAnimationFrame = () => { rafCalled = true; };
    globalThis.document = { hidden: true };
    const { nextFrame } = await import('../js/utils.js');
    await nextFrame();
    assert.equal(rafCalled, false, 'nextFrame must yield via setTimeout(0) when document.hidden is true');
  } finally {
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
  }

  // 3. worker-client falls back to main thread on pre-boot { ok: false, fatal: false } and ignores stale worker errors
  {
    const { createWorkerClient } = await import('../js/worker-client.js');
    let workerCreated = 0;
    let mainRuns = 0;
    class FailingInitWorker {
      constructor() {
        workerCreated += 1;
        this.terminated = false;
      }
      postMessage(msg) {
        queueMicrotask(() => {
          if (this.onmessage) {
            this.onmessage({ data: { id: msg.id, ok: false, fatal: false, error: 'WASM fetch failed in worker' } });
          }
        });
      }
      terminate() {
        this.terminated = true;
      }
    }
    const client = createWorkerClient({
      WorkerCtor: FailingInitWorker,
      getWasm: () => ({ memory: new WebAssembly.Memory({ initial: 1 }) }),
      getPlLab: () => ({
        chiral_mode_counts: () => {
          mainRuns += 1;
          return new Float64Array([1, 2, 0, 3]);
        },
        reset_lab_buffers: () => {},
      }),
      isCancelled: () => false,
      getCancelMessage: () => 'cancelled',
      resetPlLabBuffers: () => {},
      onFatal: () => { throw new Error('should not call onFatal on pre-boot non-fatal fallback'); },
    });
    const out = await client.runInWorker('chiral_mode_counts', [0, 3, 0]);
    assert.equal(workerCreated, 1);
    assert.equal(mainRuns, 1, 'Pre-boot !ok must fall back to main thread');
    assert.deepEqual(Array.from(out), [1, 2, 0, 3]);
  }

  // 4. syncControlsFromUniverse does not mutate S.u or wipe overlays; setBusy(false) traps RuntimeError; HUD calls WASM once
  const { doc: syncDoc, elements: els, makeEl } = createMockDocument({
    autoCreate: false,
    elementOpts: {
      onDispatch: (_ev, el) => {
        throw new Error(`syncControlsFromUniverse must not dispatch synthetic events on #${el.id}`);
      },
    },
  });
  for (const id of [
    'hud', 'warnings', 'fatal-banner', 'fatal-msg', 'scenario', 'grid', 'gauge-group', 'dirac-colour',
    'higgs-mode', 'sun-tools', 'row-inj-colour', 'inj-colour', 's-cap', 's-q', 'o-q', 's-subs', 'o-subs',
    'row-hq', 'row-hg', 'row-hgp', 'btn-higgs-apply', 'btn-hflux', 'btn-mpair', 'btn-hedgehog', 'ew-boson-tools',
    'p-vortex', 'p-dirac', 'p-dirac3d', 'p-weyl', 'row-kz', 'p-nord', 'p-light', 'p-kaplan', 'p-sm',
    'p-flavour', 'p-twd', 'p-sky', 'p-flq', 'p-analog', 'p-em', 'p-grav', 'p-higgs', 'p-walls',
    'dirac-colour-tools', 'row-group', 's-m', 's-g', 's-emax', 's-alpha', 'weyl-warn', 'weyl-var',
    'chk-compact', 'chk-exp', 'btn-exp-cancel', 'aside-busy-bar', 'btn-pl-stop',
  ]) {
    makeEl(id);
  }
  const prevDocument = globalThis.document;
  const prevWindow = globalThis.window;
  try {
    globalThis.document = syncDoc;
    globalThis.window = { devicePixelRatio: 1 };

    const stateMod = await import('../js/state.js');
    const univMod = await import('../js/universe.js');
    const hudMod = await import('../js/hud.js');
    const labUi = await import('../js/lab-ui.js');
    assert.ok(labUi.EXP_GROUPS.research.has(140), 'EXP_GROUPS.research must include Exp 140');
    assert.ok(labUi.EXP_GROUPS.research.has(141), 'EXP_GROUPS.research must include Exp 141');
    assert.ok(labUi.EXP_GROUPS.research.has(142), 'EXP_GROUPS.research must include Exp 142');
    assert.ok(labUi.EXP_GROUPS.research.has(143), 'EXP_GROUPS.research must include Exp 143');

    const prevS = { ...stateMod.S };
    try {
      const counts = { norm: 0, maxE: 0, emE: 0, setEm: 0 };
      const mockU = {
        width: () => 32, height: () => 32, depth: () => 1, dim: () => 2, channels: () => 4,
        scenario: () => 0, gauge_group: () => 2, higgs_mode: () => 0,
        time_step: () => 10, mass: () => 0.5, g: () => 0.1, e_max: () => 1, capacity: () => 0,
        total_norm: () => { counts.norm += 1; return 12.3; },
        max_density: () => { counts.maxE += 1; return 0.4; },
        capacity_activity: () => 0,
        effective_mass: () => 0.5,
        ipr: () => 1.2,
        em_mode: () => 2, em_q: () => 0.0123, em_kappa: () => 0.25, field_substeps: () => 2,
        em_energy: () => { counts.emE += 1; return 0.05; },
        gauss_residual: () => 1e-14, em_e_rms: () => 0.01,
        gravity_mode: () => 0,
        set_em: () => { counts.setEm += 1; },
      };
      stateMod.S.u = mockU;
      stateMod.S.crashed = false;
      stateMod.S.W = 32; stateMod.S.H = 32; stateMod.S.D = 1; stateMod.S.dim = 2; stateMod.S.nc = 4;
      stateMod.S.scenario = 0; stateMod.S.hist = []; stateMod.S.sol = []; stateMod.S.solCount = 0;
      stateMod.S.stringOn = true;
      stateMod.S.lightTraj = [[1, 2]];
      stateMod.S.an = { setup: 2 };

      // syncControlsFromUniverse must not call set_em or wipe active overlays
      univMod.syncControlsFromUniverse();
      assert.equal(counts.setEm, 0, 'syncControlsFromUniverse must never mutate S.u via set_em');
      assert.equal(stateMod.S.stringOn, true, 'syncControlsFromUniverse must preserve S.stringOn');
      assert.equal(stateMod.S.lightTraj.length, 1, 'syncControlsFromUniverse must preserve S.lightTraj');
      assert.equal(stateMod.S.an.setup, 2, 'syncControlsFromUniverse must preserve S.an');

      // updateHUD must invoke total_norm, max_density, and em_energy at most once per tick (no eager bi() duplication)
      hudMod.updateHUD();
      assert.equal(counts.norm, 1, `Expected 1 total_norm() call, got ${counts.norm}`);
      assert.equal(counts.maxE, 1, `Expected 1 max_density() call, got ${counts.maxE}`);
      assert.equal(counts.emE, 1, `Expected 1 em_energy() call in SU(2) mode, got ${counts.emE}`);

      // runAnalysis in non-soliton scenario must not bump S.solVersion when S.sol is already empty
      stateMod.S.scenario = 2;
      stateMod.S.solVersion = 7;
      stateMod.S.sol = [];
      stateMod.S.solCount = 0;
      mockU.center_of_mass = () => 16;
      mockU.dirac_spin = () => 0;
      hudMod.refreshAnalysis(true);
      assert.equal(stateMod.S.solVersion, 7, 'refreshAnalysis must not bump solVersion when S.sol stays empty');

      // setBusy(false) must catch WebAssembly.RuntimeError and halt cleanly
      stateMod.S.u = {
        gauge_group: () => { throw new WebAssembly.RuntimeError('unreachable'); },
        higgs_mode: () => 0,
      };
      stateMod.S.crashed = false;
      stateMod.S.scenario = 0;
      univMod.setBusy(false);
      assert.equal(stateMod.S.crashed, true, 'setBusy(false) must escalate RuntimeError via haltWithFatalError');
    } finally {
      Object.assign(stateMod.S, prevS);
    }
  } finally {
    globalThis.document = prevDocument;
    globalThis.window = prevWindow;
    const stateMod = await import('../js/state.js');
    stateMod.refreshCanvasBindings();
  }
});

test('P2 audit regressions: setSafeRichText XSS strip, quadFit conditioning, sinFit bounds, halt cleanup, NaN table/IPR, applyLang, and setBusy aside lock', async () => {
  const { setSafeRichText, quadFit, sinFit, sinFitDrift } = await import('../js/utils.js');

  // 1. quadFit under large x-offset (ill-conditioned uncentered Vandermonde)
  const xsOff = Array.from({ length: 10 }, (_, i) => 1e6 + i);
  const ysOff = xsOff.map((x) => 2.5 - 0.3 * (x - 1e6) + 0.07 * (x - 1e6) ** 2);
  const qf = quadFit(xsOff, ysOff);
  assert.ok(Math.abs(qf.c - 0.07) < 1e-10, `quadFit c expected 0.07, got ${qf.c}`);
  const yPred = qf.a + qf.b * xsOff[5] + qf.c * xsOff[5] * xsOff[5];
  assert.ok(Math.abs(yPred - ysOff[5]) < 1e-3, `quadFit prediction mismatch: ${yPred} vs ${ysOff[5]}`);

  // 2. sinFit and sinFitDrift stay strictly within [wlo, whi] even when true frequency is outside
  const ts = Array.from({ length: 40 }, (_, i) => i * 0.5);
  const ysEdge = ts.map((t) => Math.cos(0.95 * t));
  const sf = sinFit(ts, ysEdge, 0.2, 0.6);
  const sfd = sinFitDrift(ts, ysEdge, 0.2, 0.6);
  assert.ok(sf.w >= 0.2 && sf.w <= 0.6, `sinFit escaped [0.2, 0.6]: ${sf.w}`);
  assert.ok(sfd.w >= 0.2 && sfd.w <= 0.6, `sinFitDrift escaped [0.2, 0.6]: ${sfd.w}`);

  // 3. Mock DOM for setSafeRichText, haltWithFatalError, updatePopulation NaN sort, applyLang, setBusy aside loop
  const els = new Map();
  const makeEl = (id, tag = 'div') => {
    const attrs = new Map();
    const el = {
      id,
      tagName: tag.toUpperCase(),
      value: '0',
      textContent: '',
      hidden: false,
      disabled: false,
      dataset: {},
      className: '',
      children: [],
      options: [],
      width: 400,
      height: 200,
      getBoundingClientRect: () => ({ width: 400, height: 200, left: 0, top: 0 }),
      classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
      setAttribute(k, v) { attrs.set(k, String(v)); },
      getAttribute(k) { return attrs.get(k) ?? null; },
      append(...nodes) {
        for (const n of nodes) {
          if (n && n._isFrag) this.children.push(...n.children);
          else this.children.push(n);
        }
      },
      replaceChildren(...nodes) {
        this.children = [];
        this.append(...nodes);
      },
      querySelector(sel) {
        if (sel === 'thead') return this._thead || null;
        if (sel === 'tbody') return this._tbody || null;
        return null;
      },
      querySelectorAll() { return []; },
      addEventListener() {},
      dispatchEvent() {},
      closest() { return null; },
      getContext() {
        return {
          clearRect() {}, fillRect() {}, strokeRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
          stroke() {}, setLineDash() {}, fillText() {},
          measureText: (s) => ({ width: String(s).length * 7 }),
        };
      },
    };
    if (id) els.set(id, el);
    return el;
  };
  for (const id of [
    'hud', 'warnings', 'fatal-banner', 'insp-body', 'pop-count', 'hist', 'diag',
    'header-subtitle', 'seed', 'exp-search', 'btn-pause', 'units-hint', 'em-hint',
    'weyl-warn', 'weyl-var', 'an-help', 'an-setup', 'exp-count', 'en-legacy-note',
    'btn-exp-cancel', 'aside-busy-bar', 'btn-pl-stop', 's-m', 's-g', 's-emax', 's-alpha',
    'row-hq', 'row-hg', 'row-hgp', 'btn-higgs-apply', 'btn-hflux', 'btn-mpair',
    'btn-hedgehog', 'ew-boson-tools', 'sun-tools', 'row-inj-colour', 's-cap', 's-q',
    'o-q', 's-subs', 'o-subs', 'chk-compact', 'chk-exp',
  ]) {
    makeEl(id);
  }
  const popTable = makeEl('pop-table', 'table');
  popTable._thead = makeEl('', 'thead');
  popTable._tbody = makeEl('', 'tbody');

  // Fake i18n elements & aside controls
  const i18nEl = makeEl('i18n-sample', 'button');
  i18nEl.dataset.i18n = 'btn_tube';
  i18nEl.textContent = 'Tubo de flujo (clic)';
  const ariaEl = makeEl('aria-sample', 'canvas');
  ariaEl.dataset.i18nAria = 'aria_view';
  ariaEl.setAttribute('aria-label', 'Simulación de campo cuántico en red');
  const asideUnsafeBtn = makeEl('btn-clear', 'button');
  const asideSafeBtn = makeEl('color-mode', 'select');
  const asidePauseBtn = makeEl('btn-pause', 'button');
  const asideEl = {
    querySelectorAll: () => [asideUnsafeBtn, asideSafeBtn, asidePauseBtn],
  };

  const prevDocument = globalThis.document;
  const prevWindow = globalThis.window;
  try {
    globalThis.document = {
      hidden: false,
      documentElement: { lang: 'es' },
      getElementById: (id) => els.get(id) ?? null,
      querySelector: (sel) => (sel === 'aside' ? asideEl : null),
      querySelectorAll: (sel) => {
        if (sel === '[data-i18n]') return [i18nEl];
        if (sel === '[data-i18n-aria]') return [ariaEl];
        return [];
      },
      createElement: (tag) => makeEl('', tag),
      createDocumentFragment: () => ({ _isFrag: true, children: [], append(...n) { this.children.push(...n); } }),
      createTextNode: (t) => ({ nodeType: 3, textContent: t }),
    };
    globalThis.window = { devicePixelRatio: 1 };

    // setSafeRichText strips XSS tags and preserves allowed formatting tags
    const richTarget = makeEl('rich-box');
    setSafeRichText(richTarget, '<b>ok</b><script>alert(1)</script><img src=x onerror=evil()><code>x</code>');
    const tags = richTarget.children.map((n) => n.tagName || '#text');
    assert.ok(tags.includes('B') && tags.includes('CODE'), `Expected B and CODE tags, got ${tags}`);
    assert.ok(!tags.includes('SCRIPT') && !tags.includes('IMG'), `Unsafe tags leaked: ${tags}`);

    const stateMod = await import('../js/state.js');
    const univMod = await import('../js/universe.js');
    const hudMod = await import('../js/hud.js');
    const renderMod = await import('../js/render.js');
    const labUi = await import('../js/lab-ui.js');

    const prevS = { ...stateMod.S };
    try {
      // 4. updatePopulation sorts NaN to the bottom and sets aria-hidden on sort arrow
      stateMod.S.u = {
        gauge_group: () => 1, higgs_mode: () => 0, width: () => 32, height: () => 32, depth: () => 1,
        dim: () => 2, channels: () => 4, scenario: () => 0, time_step: () => 1, mass: () => 0.5,
        g: () => 0.1, e_max: () => 1, capacity: () => 0, total_norm: () => 1, max_density: () => 0.1,
        capacity_activity: () => 0, effective_mass: () => 0.5, ipr: () => 1, em_mode: () => 0,
        gravity_mode: () => 0, expansion_stopped: () => false,
        compute_power_spectrum: () => {}, spectrum_len: () => 0, spectrum_ptr: () => 0, spectrum_dk: () => 0.1,
      };
      stateMod.S.crashed = false;
      stateMod.S.dim = 2;
      stateMod.S.sortKey = 'omega';
      stateMod.S.sortDir = 1; // ascending
      stateMod.S.sol = [
        { id: 1, N: 10, x: 1, y: 1, z: 0, vx: 0, vy: 0, vz: 0, rg: 1, peak: 1, omega: Number.NaN, type: 0, age: 5 },
        { id: 2, N: 20, x: 2, y: 2, z: 0, vx: 0, vy: 0, vz: 0, rg: 1, peak: 1, omega: 0.4, type: 0, age: 5 },
        { id: 3, N: 30, x: 3, y: 3, z: 0, vx: 0, vy: 0, vz: 0, rg: 1, peak: 1, omega: 0.1, type: 0, age: 5 },
      ];
      stateMod.S.solVersion++;
      hudMod.updatePopulation(true);
      const bodyRows = popTable._tbody.children;
      assert.equal(bodyRows[0].children[0].textContent, '3', 'Lowest finite omega should sort first ascending');
      assert.equal(bodyRows[2].children[0].textContent, '1', 'NaN omega must sort last');
      const headerBtns = popTable._thead.children[0].children.map((th) => th.children[0]);
      const omegaBtn = headerBtns.find((b) => b.dataset.k === 'omega');
      assert.ok(omegaBtn.children.some((c) => c.getAttribute && c.getAttribute('aria-hidden') === 'true'), 'Sort arrow must be aria-hidden');

      // 5. drawDiag handles NaN samples in S.hist without crashing or NaN axis scaling
      stateMod.S.hist = [{ t: 1, ipr: 1.5, n: 2 }, { t: 2, ipr: Number.NaN, n: Number.NaN }, { t: 3, ipr: 2.5, n: 4 }];
      stateMod.S.nc = 4;
      assert.doesNotThrow(() => renderMod.drawDiag());

      // 6. resetHistory restores inspector hint with non-empty localized text instead of leaving stale/blank soliton
      stateMod.S.inspectId = 2;
      stateMod.resetHistory();
      assert.equal(stateMod.S.inspectId, null);
      assert.ok(els.get('insp-body').children.length > 0, 'resetHistory must restore insp-body hint');
      assert.ok(
        String(els.get('insp-body').children[0].textContent || '').trim().length > 0,
        'resetHistory must populate non-empty insp_hint text',
      );

      // 7. applyLang toggles EN/ES across data-i18n, data-i18n-aria, em-hint, weyl-warn, an-help
      labUi.applyLang('en');
      assert.equal(i18nEl.textContent, 'Flux tube (click)');
      assert.equal(ariaEl.getAttribute('aria-label'), 'Lattice quantum field simulation');
      assert.ok(els.get('em-hint').textContent.includes('electromagnetism') || els.get('em-hint').textContent.includes('electrodynamics'));
      assert.ok(els.get('an-help').textContent.includes('512'));
      labUi.applyLang('es');
      assert.equal(i18nEl.textContent, 'Tubo de flujo (clic)');

      // 8. setBusy(true) disables unsafe aside controls (including btn-pause) while keeping safe controls enabled, and restores on false
      stateMod.S.scenario = 0;
      univMod.setBusy(true);
      assert.equal(asideUnsafeBtn.disabled, true);
      assert.equal(asidePauseBtn.disabled, true);
      assert.equal(asideSafeBtn.disabled, false);
      univMod.setBusy(false);
      assert.equal(asideUnsafeBtn.disabled, false);
      assert.equal(asidePauseBtn.disabled, false);

      // 9. haltWithFatalError clears S.imageData and S.anTimer cleanly
      stateMod.S.imageData = { width: 8, height: 8 };
      stateMod.S.anTimer = setTimeout(() => {}, 60000);
      stateMod.haltWithFatalError(new Error('synthetic fatal'));
      assert.equal(stateMod.S.crashed, true);
      assert.equal(stateMod.S.paused, true);
      assert.equal(stateMod.S.imageData, null);
      assert.equal(stateMod.S.anTimer, null);
    } finally {
      Object.assign(stateMod.S, prevS);
    }
  } finally {
    globalThis.document = prevDocument;
    globalThis.window = prevWindow;
    const stateMod = await import('../js/state.js');
    stateMod.refreshCanvasBindings();
  }
});

test('P3 audit regressions: unpackVortices, unruhModeTemperature, drawVortexRings, and modular js/phases.js barrel', async () => {
  const { unpackVortices, unruhModeTemperature } = await import('../js/utils.js');
  const { drawVortexRings } = await import('../js/state.js');
  const phases = await import('../js/phases.js');

  // 1. unpackVortices handles normal views, truncation bounds, and empty/null views
  const flat = new Float32Array([1.5, 2.5, 1, 8.0, 9.0, -1, 99.0]);
  assert.deepEqual(unpackVortices(flat, 2), [[1.5, 2.5, 1], [8.0, 9.0, -1]]);
  assert.deepEqual(unpackVortices(flat, 10), [[1.5, 2.5, 1], [8.0, 9.0, -1]]);
  assert.deepEqual(unpackVortices(flat, 0), []);
  assert.deepEqual(unpackVortices(null, 3), []);

  // 2. unruhModeTemperature recovers exact T = 1.0 on Fermi-Dirac occupancy and guards degenerate edges
  for (const x of [-4.0, -0.7, 0.7, 3.2]) {
    const occ = 1 / (Math.exp(x) + 1);
    const T = unruhModeTemperature(x, occ);
    assert.ok(Math.abs(T - 1.0) < 1e-12, `Expected T = 1.0 at x=${x}, got ${T}`);
  }
  assert.ok(Number.isNaN(unruhModeTemperature(1.0, 0.0)));
  assert.ok(Number.isNaN(unruhModeTemperature(1.0, 1.0)));
  assert.ok(Number.isNaN(unruhModeTemperature(1.0, 0.5)));
  assert.ok(Number.isNaN(unruhModeTemperature(Number.NaN, 0.25)));

  // 3. drawVortexRings renders white (+q) and black (-q) rings with DPR scaling
  const strokes = [];
  const fakeCtx = {
    lineWidth: 0,
    strokeStyle: '',
    beginPath() {},
    arc(x, y, r) { strokes.push({ x, y, r, color: this.strokeStyle, lw: this.lineWidth }); },
    stroke() {},
  };
  drawVortexRings(fakeCtx, [[2, 3, 1], [4, 5, -1]], 2, 3, 2, 5);
  assert.equal(strokes.length, 2);
  assert.deepEqual(strokes[0], { x: 4, y: 9, r: 10, color: '#ffffff', lw: 4 });
  assert.deepEqual(strokes[1], { x: 8, y: 15, r: 10, color: '#000000', lw: 4 });
  assert.doesNotThrow(() => drawVortexRings(fakeCtx, [], 1, 1, 1));

  // 4. js/phases.js barrel re-exports all expected Phase 7/8/10/11 + scenario symbols
  const expectedExports = [
    'SPIN_DIR', 'applyPacketSpin', 'spinorInject', 'applyKaplan', 'applyNordstrom',
    'phase7Click', 'phase7Drag', 'phase7Analysis', 'phase7HUD', 'phase7Overlay', 'phase7Frame',
    'smConfigure', 'smYukawa', 'smRandomYukawa', 'smSeed', 'smInject', 'parseList', 'flavourInject',
    'phase8Click', 'phase8Drag', 'phase8Analysis', 'phase8HUD', 'phase8Warnings',
    'twdConfigure', 'skyInit', 'flqConfigure', 'phase10Click', 'phase10Analysis', 'phase10HUD', 'phase10Warnings',
    'AN_GRID', 'AN_SPF', 'AN_HELP', 'AN_HELP_EN', 'getAnalogHelp', 'analogUI', 'analogEnsureGrid',
    'analogConfigure', 'phase11Click', 'phase11Analysis', 'phase11HUD', 'phase11Warnings',
    'phase11Diag', 'phase11Overlay', 'scenarioSeed', 'applyScenario',
  ];
  for (const name of expectedExports) {
    assert.ok(name in phases && phases[name] !== undefined, `js/phases.js missing export: ${name}`);
  }
});

test('P0 audit regressions: insp_hint ES/EN, smConfigure 3d-32 fallback, and worker fatal reset notification', async () => {
  const { setLangState, tr } = await import('../js/i18n.js');
  const { createWorkerClient } = await import('../js/worker-client.js');

  // 1. insp_hint must exist and be non-empty in both ES and EN
  setLangState('es');
  assert.ok(typeof tr('insp_hint') === 'string' && tr('insp_hint').trim().length > 10, 'Missing ES insp_hint');
  setLangState('en');
  assert.ok(typeof tr('insp_hint') === 'string' && tr('insp_hint').trim().length > 10, 'Missing EN insp_hint');
  setLangState('es');

  // 2. Worker fatal post-task notification (id: null, fatal: true from reset_lab_buffers trap)
  //    must reject all queued tasks and respawn a fresh worker for subsequent calls
  {
    let workerSpawns = 0;
    let terminated = 0;
    class ResetTrappingWorker {
      constructor() {
        this.spawn = ++workerSpawns;
        this.calls = 0;
      }
      postMessage(msg) {
        this.calls += 1;
        if (this.spawn === 1 && this.calls === 1) {
          // Task 1 succeeds, then reset_lab_buffers traps and sends { id: null, fatal: true } before close
          queueMicrotask(() => {
            if (this.onmessage) this.onmessage({ data: { id: msg.id, ok: true, result: 42 } });
            if (this.onmessage) this.onmessage({ data: { id: null, ok: false, fatal: true, error: 'reset trap' } });
          });
        } else if (this.spawn === 1) {
          // Queued task 2 arrives before fatal teardown completes; must be rejected by fatal broadcast
        } else {
          queueMicrotask(() => {
            if (this.onmessage) this.onmessage({ data: { id: msg.id, ok: true, result: 99 } });
          });
        }
      }
      terminate() { terminated += 1; }
    }
    const client = createWorkerClient({
      WorkerCtor: ResetTrappingWorker,
      getWasm: () => ({ memory: new WebAssembly.Memory({ initial: 1 }) }),
      getPlLab: () => ({}),
      resetPlLabBuffers: () => {},
      isCancelled: () => false,
      getCancelMessage: () => 'cancelled',
    });
    const p1 = client.runInWorker('pair_rate_decay_window', [0.1, 0.2]);
    const p2 = client.runInWorker('pair_rate_decay_window', [0.1, 0.2]);
    assert.equal(await p1, 42);
    await assert.rejects(p2, /reset trap/);
    assert.equal(terminated, 1);
    const p3 = await client.runInWorker('pair_rate_decay_window', [0.1, 0.2]);
    assert.equal(p3, 99);
    assert.equal(workerSpawns, 2);
    client.cancelActiveWork();
  }

  // 3. smConfigure falls back to 1 generation in WASM when 3 generations are rejected on 3d-32
  const prevDoc = globalThis.document;
  try {
    const els = new Map();
    const mk = (id, init = {}) => {
      const el = { id, value: '', checked: false, hidden: false, textContent: '', ...init };
      els.set(id, el);
      return el;
    };
    mk('sm-gen', { value: '3' });
    mk('sm-quarks', { checked: true });
    mk('sm-colour', { checked: true });
    mk('s-smg', { value: '0.6' });
    mk('s-smgp', { value: '0.4' });
    mk('s-smgs', { value: '0.8' });
    mk('sm-y3', { hidden: false });
    mk('s-sye', { value: '0.4' });
    mk('s-syd', { value: '0.3' });
    mk('s-syu', { value: '0.5' });
    mk('warnings');
    globalThis.document = {
      getElementById: (id) => els.get(id) || null,
      querySelectorAll: () => [],
    };
    const stateMod = await import('../js/state.js');
    const hudMod = await import('../js/hud.js');
    const smMod = await import('../js/phases/sm-flavour.js');
    const prevS = {
      u: stateMod.S.u, scenario: stateMod.S.scenario, smCfg: stateMod.S.smCfg,
      W: stateMod.S.W, H: stateMod.S.H, D: stateMod.S.D, toast: stateMod.S.toast,
    };
    stateMod.registerHudUpdater(() => {});
    try {
      const smCalls = [];
      let pendingMsg = '';
      let yukawaCalled = 0;
      let seedCalled = 0;
      stateMod.S.scenario = 6;
      stateMod.S.W = 32; stateMod.S.H = 32; stateMod.S.D = 32;
      stateMod.S.u = {
        set_scenario_sm(ng) {
          smCalls.push(ng);
          pendingMsg = ng === 3 ? '3 generaciones limitadas a 24³' : '';
        },
        take_message() {
          const m = pendingMsg;
          pendingMsg = '';
          return m;
        },
        set_yukawa_sm() { yukawaCalled += 1; },
        clear() {},
        set_packet_norm() {},
        inject_sm_packet() { seedCalled += 1; },
        sm_store_gauss_reference() {},
      };
      smMod.smConfigure();
      assert.deepEqual(smCalls, [3, 1], 'smConfigure must re-invoke set_scenario_sm(1, ...) after 3-gen rejection');
      assert.equal(els.get('sm-gen').value, '1');
      assert.equal(stateMod.S.smCfg.ng, 1);
      assert.equal(yukawaCalled, 1);
      assert.ok(seedCalled > 0);
    } finally {
      Object.assign(stateMod.S, prevS);
      stateMod.registerHudUpdater(hudMod.updateHUD);
    }
  } finally {
    globalThis.document = prevDoc;
  }
});

test('P1 audit regressions: worker bootError distinction, workerBooted reset, clearPlacement, and NaN gap breaking in drawPlot', async () => {
  // 1. Task error with bootError: false on first call must NOT permanently disable worker
  let spawns = 0;
  let mainCalls = 0;
  class TaskErrorFirstWorker {
    constructor() {
      spawns += 1;
      this.calls = 0;
      this.onmessage = null;
      this.onerror = null;
      this.onmessageerror = null;
    }
    postMessage(msg) {
      this.calls += 1;
      queueMicrotask(() => {
        if (this.calls === 1) {
          if (this.onmessage) {
            this.onmessage({ data: { id: msg.id, ok: false, fatal: false, bootError: false, error: 'Bad arg' } });
          }
        } else if (this.onmessage) {
          this.onmessage({ data: { id: msg.id, ok: true, result: 77 } });
        }
      });
    }
    terminate() {}
  }
  const client = createWorkerClient({
    WorkerCtor: TaskErrorFirstWorker,
    getWasm: () => ({ memory: new WebAssembly.Memory({ initial: 1 }) }),
    getPlLab: () => ({
      pair_rate_decay_window: () => { mainCalls += 1; return 1; },
    }),
    resetPlLabBuffers: () => {},
    isCancelled: () => false,
    getCancelMessage: () => 'cancelled',
  });
  await assert.rejects(client.runInWorker('pair_rate_decay_window', [0.1]), /Bad arg/);
  assert.equal(mainCalls, 0, 'Task-level error with bootError:false must not trigger main-thread fallback');
  assert.equal(await client.runInWorker('pair_rate_decay_window', [0.1]), 77);
  assert.equal(spawns, 1, 'Worker must remain active after non-boot task error');

  // 2. After cancelActiveWork, workerBooted resets so a subsequent boot failure still falls back
  client.cancelActiveWork();
  let spawns2 = 0;
  let mainFallbackCalls = 0;
  class FailsAfterCancelWorker {
    constructor() {
      spawns2 += 1;
      this.onmessage = null;
      this.onerror = null;
      this.onmessageerror = null;
    }
    postMessage(msg) {
      queueMicrotask(() => {
        if (spawns2 === 1) {
          if (this.onmessage) this.onmessage({ data: { id: msg.id, ok: true, result: 11 } });
        } else if (this.onmessage) {
          this.onmessage({ data: { id: msg.id, ok: false, fatal: false, bootError: true, error: 'WASM boot failed' } });
        }
      });
    }
    terminate() {}
  }
  const client2 = createWorkerClient({
    WorkerCtor: FailsAfterCancelWorker,
    getWasm: () => ({ memory: new WebAssembly.Memory({ initial: 1 }) }),
    getPlLab: () => ({
      pair_rate_decay_window: () => { mainFallbackCalls += 1; return 55; },
    }),
    resetPlLabBuffers: () => {},
    isCancelled: () => false,
    getCancelMessage: () => 'cancelled',
  });
  assert.equal(await client2.runInWorker('pair_rate_decay_window', [0.1]), 11);
  client2.cancelActiveWork();
  assert.equal(await client2.runInWorker('pair_rate_decay_window', [0.1]), 55);
  assert.equal(mainFallbackCalls, 1, 'workerBooted must reset after cancelActiveWork so boot failure falls back');

  // 3. drawPlot breaks polyline on NaN gaps (calls moveTo again after NaN instead of lineTo bridging)
  const ops = [];
  const fakeCtx = {
    font: '',
    strokeStyle: '',
    fillStyle: '',
    lineWidth: 1,
    clearRect() {},
    strokeRect() {},
    fillText() {},
    measureText: () => ({ width: 20 }),
    save() {},
    restore() {},
    beginPath() {},
    rect() {},
    clip() {},
    setLineDash() {},
    moveTo(x, y) { ops.push(['M', x, y]); },
    lineTo(x, y) { ops.push(['L', x, y]); },
    stroke() {},
    fillRect() {},
  };
  const fakeCanvas = {
    width: 0,
    height: 0,
    getBoundingClientRect: () => ({ width: 200, height: 120 }),
    getContext: () => fakeCtx,
  };
  const prevWin = globalThis.window;
  try {
    globalThis.window = { devicePixelRatio: 1 };
    drawPlot(fakeCanvas, {
      xlabel: 'x',
      ylabel: 'y',
      series: [{ x: [0, 1, 2, 3, 4], y: [1, 2, Number.NaN, 4, 5], color: '#6cb6ff' }],
    });
  } finally {
    globalThis.window = prevWin;
  }
  const moveOps = ops.filter((o) => o[0] === 'M');
  assert.equal(moveOps.length, 2, `Expected 2 moveTo segments across NaN gap, got ${JSON.stringify(ops)}`);

  // 4. clearPlacement resets S.place and aria-pressed="false" on all placement buttons
  const prevDoc2 = globalThis.document;
  try {
    const btnMap = new Map();
    for (const id of ['btn-tube', 'btn-charge', 'btn-quark', 'btn-ctube']) {
      const attrs = new Map();
      btnMap.set(id, {
        setAttribute: (k, v) => attrs.set(k, v),
        getAttribute: (k) => attrs.get(k) ?? null,
      });
    }
    globalThis.document = { getElementById: (id) => btnMap.get(id) ?? null };
    const stateMod = await import('../js/state.js');
    const univMod = await import('../js/universe.js');
    const prevPlace = stateMod.S.place;
    try {
      univMod.setPlacement('tube');
      assert.equal(stateMod.S.place, 'tube');
      assert.equal(btnMap.get('btn-tube').getAttribute('aria-pressed'), 'true');
      univMod.clearPlacement();
      assert.equal(stateMod.S.place, null);
      for (const btn of btnMap.values()) {
        assert.equal(btn.getAttribute('aria-pressed'), 'false');
      }
    } finally {
      stateMod.S.place = prevPlace;
    }
  } finally {
    globalThis.document = prevDoc2;
  }
});

test('P2 audit regressions: pair-lab worker offload, Float32Array args, and updateInspector memoization', async () => {
  // 1. Allowlist contains newly offloaded Pair Lab tasks and validates Float32Array args safely
  assert.equal(ALLOWED_TASKS.pair_rate_schwinger.mode, 'pairSchwinger');
  assert.equal(ALLOWED_TASKS.pair_rate_colour_schwinger.mode, 'scalar');
  assert.equal(ALLOWED_TASKS.parametric_resonance.mode, 'typedArray');
  assert.equal(ALLOWED_TASKS.dirac_strip_spectrum.mode, 'typedArray');

  const mem = { buffer: new ArrayBuffer(64) };
  const mockU = {
    pair_rate_schwinger: (m, qe) => m * qe,
    pair_max_occupation: () => 0.91,
    pair_rate_colour_schwinger: (n, qe) => n.reduce((a, b) => a + b, 0) * qe,
  };
  const ps = executeAllowedTask(mockU, mem, 'pair_rate_schwinger', [0.1, 0.02, 4096, 0.3]);
  assert.deepEqual(ps.out, { rate: 0.002, maxOcc: 0.91 });

  const dir = new Float32Array([0, 0, 1, 0, 0, 0, 0, 0]);
  const pc = executeAllowedTask(mockU, mem, 'pair_rate_colour_schwinger', [dir, 0.06, 0.1, 0.3, 2048]);
  assert.ok(Math.abs(pc.out - 0.06) < 1e-6);

  // Reject non-finite or oversized Float32Array arguments
  const badNan = new Float32Array([0, Number.NaN, 1]);
  assert.throws(() => executeAllowedTask(mockU, mem, 'pair_rate_colour_schwinger', [badNan, 0.06, 0.1, 0.3, 2048]), TypeError);
  const badHuge = new Float32Array(65);
  assert.throws(() => executeAllowedTask(mockU, mem, 'pair_rate_colour_schwinger', [badHuge, 0.06, 0.1, 0.3, 2048]), TypeError);

  // 2. Source routing check: Exps 45, 86, 90, 108 and pair-lab use runInWorker()
  const oqSrc = fs.readFileSync(path.join(ROOT, 'js', 'experiments', 'open-quantum-mps.js'), 'utf8');
  assert.ok(oqSrc.includes("runInWorker('parametric_resonance'"), 'Exp 108 must route parametric_resonance via Worker');
  const hwSrc = fs.readFileSync(path.join(ROOT, 'js', 'experiments', 'higgs-walls.js'), 'utf8');
  assert.ok(hwSrc.includes("runInWorker('dirac_strip_spectrum'"), 'Exp 45 must route dirac_strip_spectrum via Worker');
  const plSrc = fs.readFileSync(path.join(ROOT, 'js', 'pair-lab.js'), 'utf8');
  assert.ok(plSrc.includes("runInWorker('pair_rate_schwinger'"), 'pair-lab must route pair_rate_schwinger via Worker');
  assert.ok(plSrc.includes("runInWorker('pair_rate_colour_schwinger'"), 'pair-lab must route pair_rate_colour_schwinger via Worker');

  // 3. updateInspector memoization via S.lastInspKey skips redundant DOM rebuilds
  const prevDoc = globalThis.document;
  const stateMod = await import('../js/state.js');
  const hudMod = await import('../js/hud.js');
  const prevInspect = stateMod.S.inspectId;
  const prevKey = stateMod.S.lastInspKey;
  try {
    let rebuilds = 0;
    const inspEl = {
      children: [],
      replaceChildren(...nodes) {
        rebuilds += 1;
        this.children = nodes;
      },
    };
    globalThis.document = {
      getElementById: (id) => (id === 'insp-body' ? inspEl : null),
      createElement: (tag) => ({ tag, className: '', textContent: '' }),
    };
    setLangState('es');
    stateMod.S.inspectId = null;
    stateMod.S.lastInspKey = '';
    hudMod.updateInspector();
    hudMod.updateInspector();
    hudMod.updateInspector();
    assert.equal(rebuilds, 1, 'updateInspector must memoize identical empty state instead of rebuilding DOM');
    setLangState('en');
    hudMod.updateInspector();
    assert.equal(rebuilds, 2, 'updateInspector must rebuild DOM when language changes');
  } finally {
    setLangState('es');
    stateMod.S.inspectId = prevInspect;
    stateMod.S.lastInspKey = prevKey;
    globalThis.document = prevDoc;
  }
});

test('P3 audit regressions: complete aside i18n, #toast/#warnings a11y split, haltWithFatalError .free(), Object.hasOwn, and shared helpers', async () => {
  const { I18N_EN, I18N_RICH_EN, I18N_ARIA_EN, tr } = await import('../js/i18n.js');
  const { SPIN_DIR } = await import('../js/phases/spinor-kaplan.js');
  const { createExperimentHelpers } = await import('../js/experiments/helpers.js');
  const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  const css = fs.readFileSync(path.join(ROOT, 'styles', 'main.css'), 'utf8');

  // 1. Every data-i18n / data-i18n-rich / data-i18n-aria key in index.html has a non-empty EN entry
  for (const [, k] of html.matchAll(/data-i18n="([^"]+)"/g)) {
    assert.ok(Object.hasOwn(I18N_EN, k) && I18N_EN[k].length > 0, `Missing I18N_EN key: ${k}`);
  }
  for (const [, k] of html.matchAll(/data-i18n-rich="([^"]+)"/g)) {
    assert.ok(Object.hasOwn(I18N_RICH_EN, k) && I18N_RICH_EN[k].length > 0, `Missing I18N_RICH_EN key: ${k}`);
  }
  for (const [, k] of html.matchAll(/data-i18n-aria="([^"]+)"/g)) {
    assert.ok(Object.hasOwn(I18N_ARIA_EN, k) && I18N_ARIA_EN[k].length > 0, `Missing I18N_ARIA_EN key: ${k}`);
  }

  // Every prose hint / w-warn / about paragraph in <aside> carries data-i18n or data-i18n-rich
  const aside = html.match(/<aside[\s\S]*?<\/aside>/)[0];
  for (const m of aside.matchAll(/<(div|p)([^>]*class="[^"]*(hint|w-warn)[^"]*"[^>]*)>([\s\S]*?)<\/\1>/gi)) {
    const [, , attrs, , body] = m;
    const txt = body.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
    if (!txt || txt.startsWith('(η =')) continue;
    assert.ok(/data-i18n(-rich)?=/.test(attrs), `Untranslated aside prose: ${txt.slice(0, 60)}`);
  }

  // 2. Accessibility invariants: #toast separated from #warnings, #view keyboard focusable, .sr-only clip-path
  assert.match(html, /<canvas id="view"[^>]*tabindex="0"/);
  assert.match(html, /<div id="toast" role="status" aria-live="polite" aria-atomic="true"><\/div>/);
  const warnTag = html.match(/<div id="warnings"[^>]*>/)[0];
  assert.ok(!warnTag.includes('aria-live'), '#warnings must not spam aria-live now that #toast owns live announcements');
  assert.match(css, /\.sr-only\s*\{[^}]*clip-path:\s*inset\(50%\)/);

  // 3. Object.hasOwn safety against Object.prototype keys
  assert.equal(tr('toString'), undefined);
  assert.equal(tr('constructor'), undefined);
  assert.ok(Object.isFrozen(SPIN_DIR));
  assert.equal(Object.hasOwn(SPIN_DIR, 'toString'), false);

  // 4. Dead typedArrayOrPtr branch removed from worker-tasks.js
  assert.equal(ALLOWED_TASKS.discover_envelope_equation.mode, 'typedArray');
  assert.equal(ALLOWED_TASKS.envelope_eft_complexity.mode, 'typedArray');
  const wtSrc = fs.readFileSync(path.join(ROOT, 'js', 'worker-tasks.js'), 'utf8');
  assert.ok(!wtSrc.includes('typedArrayOrPtr'), 'dead typedArrayOrPtr branch should be removed');

  // 5. haltWithFatalError frees S.u / S.plU on non-WASM JS errors, skips .free() on WebAssembly.RuntimeError
  const prevDoc = globalThis.document;
  const stateMod = await import('../js/state.js');
  const prevState = {
    crashed: stateMod.S.crashed,
    paused: stateMod.S.paused,
    u: stateMod.S.u,
    plU: stateMod.S.plU,
    toast: stateMod.S.toast,
  };
  try {
    const banner = { hidden: true, replaceChildren() {} };
    const toastEl = { children: [], replaceChildren(...n) { this.children = n; } };
    globalThis.document = {
      getElementById: (id) => (id === 'fatal-banner' ? banner : (id === 'toast' ? toastEl : null)),
      createElement: (tag) => ({
        tag, className: '', textContent: '', type: '',
        append() {}, addEventListener() {},
      }),
    };
    let uFreed = 0;
    let plFreed = 0;
    stateMod.S.u = { free() { uFreed += 1; } };
    stateMod.S.plU = { free() { plFreed += 1; } };
    stateMod.haltWithFatalError(new TypeError('non-WASM error'));
    assert.equal(uFreed, 1, 'haltWithFatalError must free S.u on non-WASM JS error');
    assert.equal(plFreed, 1, 'haltWithFatalError must free S.plU on non-WASM JS error');

    let trapFreed = 0;
    stateMod.S.u = { free() { trapFreed += 1; } };
    stateMod.haltWithFatalError(new WebAssembly.RuntimeError('wasm trap'));
    assert.equal(trapFreed, 0, 'haltWithFatalError must skip .free() on WebAssembly.RuntimeError');
  } finally {
    Object.assign(stateMod.S, prevState);
    globalThis.document = prevDoc;
  }

  // 6. Shared experiment helpers (unwrapPeriodic, specPeaks)
  const helpers = createExperimentHelpers({ Universe: null, S: { dim: 2 }, f32view: () => new Float32Array(0), yieldFrame: async () => {} });
  assert.deepEqual(helpers.unwrapPeriodic([126, 2, 6], 128), [126, 130, 134]);
  const pks = helpers.specPeaks([0.0, 0.1, 0.1, 1.0, 0.2, 0.2, 0.3, 0.8, 0.4, 0.1], 0.5, 0.5);
  assert.deepEqual(pks, [0.1, 0.3]);

  // 7. WASM get_image_len() export and 2D set_view(2, 0) guard
  if (fs.existsSync(WASM_PATH)) {
    const mod = await import('../pkg/qca_spacetime_lab.js');
    const wasm = mod.initSync({ module: fs.readFileSync(WASM_PATH) });
    const u = new mod.QuantumSpacetimeUniverse(16, 16, 1, 0.5, 0.1, 1.0);
    try {
      assert.equal(u.get_image_len(), 16 * 16 * 4);
      u.set_view(2, 0);
      u.inject_energy_blob(8, 8, 0, 2.0, 20.0);
      u.render_rgba();
      const img = new Uint8Array(wasm.memory.buffer, u.get_image_ptr(), u.get_image_len());
      assert.ok(img.some((v, idx) => idx % 4 !== 3 && v > 0), '2D render_rgba must not freeze after set_view(2, 0)');
    } finally {
      u.free();
    }
  }
});

test('P0 audit regressions (round 2): drawHistogram large-N no stack overflow, Exp 10 no Infinity PASS, build_wasm CLI', async () => {
  const { drawHistogram } = await import('../js/plots.js');
  const { registerSolitonsGravity } = await import('../js/experiments/solitons-gravity.js');
  const { spawnSync } = await import('node:child_process');

  // 1. H-17: drawHistogram handles 150,000 solitons without RangeError (Maximum call stack size exceeded)
  const prevWin = globalThis.window;
  globalThis.window = { devicePixelRatio: 1 };
  try {
    let rectCalls = 0;
    const fakeCtx = {
      font: '', fillStyle: '',
      clearRect() {}, fillText() {},
      fillRect() { rectCalls += 1; },
    };
    const fakeCanvas = {
      width: 300, height: 140,
      getBoundingClientRect: () => ({ width: 300, height: 140 }),
      getContext: () => fakeCtx,
    };
    const hugeSol = new Array(150_000);
    for (let i = 0; i < hugeSol.length; i++) hugeSol[i] = { N: (i % 100) + 1 };
    assert.doesNotThrow(() => drawHistogram(fakeCanvas, hugeSol));
    assert.equal(rectCalls, 24, 'drawHistogram must draw all 24 bins for 150,000 solitons');
  } finally {
    globalThis.window = prevWin;
  }

  // 2. H-14: Exp 10 must return ok=false (never Infinity >= 74 === true) when gravitational signal never arrives
  const exps = [];
  registerSolitonsGravity(
    {
      Universe: null,
      S: { dim: 2 },
      addExperiment: (e) => exps.push(e),
      setGravUI: () => {},
      sliderSet: () => {},
    },
    { tracker: () => ({}), auxUniverse: () => ({}), MS2: 1, MS3: 1 },
  );
  const exp10 = exps.find((e) => e.id === 10);
  assert.ok(exp10, 'Exp 10 must be registered');
  const flatU = {
    set_gravity_speed() {},
    set_gravity() {},
    gravity_potential_at: () => 0.0,
    inject_energy_blob() {},
  };
  const res10 = await exp10.run({
    universe: () => flatU,
    progress: () => {},
    run: async (n, _per, each) => {
      if (each) for (let d = 1; d <= n; d++) each(d);
    },
  });
  assert.equal(res10.rows[0].ok, false, 'Exp 10 wave arrival must fail when signal never arrives');
  assert.equal(res10.rows[1].ok, false, 'Exp 10 static arrival must fail when signal never arrives');
  assert.equal(res10.rows[0].meas, 'no llega');
  assert.ok(res10.plot.series[0].y.every((v) => Number.isNaN(v)), 'Exp 10 zero-delta series must be NaN (no 0/0 Infinity)');

  // 3. M-02: scripts/build_wasm.mjs rejects missing/invalid --mode with exit code 2
  const scriptPath = path.join(ROOT, 'scripts', 'build_wasm.mjs');
  for (const args of [['--mode'], ['--mode', 'bogus'], ['--mode=bogus']]) {
    const r = spawnSync(process.execPath, [scriptPath, ...args], { encoding: 'utf8' });
    assert.equal(r.status, 2, `build_wasm.mjs ${args.join(' ')} must exit with code 2`);
  }
});

test('P1 audit regressions (round 2): worker cancelEpoch, restoreFallback, bindSlider, M-15 guards, and grabar_demos selector', async () => {
  const { solveN, besselK0, ewaldGreen3, CancelledError } = await import('../js/utils.js');
  const { createWorkerClient } = await import('../js/worker-client.js');

  // 1. M-15 (utils.js): solveN singular -> NaN, besselK0 domain, ewaldGreen3 r=0 / L<=0
  const sing = solveN([[1, 1], [1, 1]], [1, 2]);
  assert.ok(sing.every((v) => Number.isNaN(v)), `singular solveN must return NaN: ${sing}`);
  const okSol = solveN([[2, 1], [1, 3]], [5, 10]);
  assert.ok(Math.abs(okSol[0] - 1) < 1e-12 && Math.abs(okSol[1] - 3) < 1e-12);
  assert.ok(Number.isNaN(besselK0(-1)));
  assert.equal(besselK0(0), Infinity);
  assert.ok(Number.isFinite(besselK0(1.0)));
  assert.equal(ewaldGreen3(0, 16), Infinity);
  assert.ok(Number.isNaN(ewaldGreen3(4, 0)));
  assert.ok(Number.isFinite(ewaldGreen3(4, 16)));

  // 2. H-16 (worker-client.js): cancelEpoch prevents canceled main-thread fallback task from running after reset
  let cancelled = false;
  let execCount = 0;
  const fakeLab = {
    unruh_entanglement_spectrum() {
      execCount++;
      return new Float64Array([1, 2]);
    },
  };
  const client = createWorkerClient({
    getWasm: () => ({ memory: new WebAssembly.Memory({ initial: 1 }) }),
    getPlLab: () => fakeLab,
    resetPlLabBuffers: () => {},
    isCancelled: () => cancelled,
    getCancelMessage: () => 'cancelled',
    WorkerCtor: null,
  });
  const pOld = client.runInWorker('unruh_entanglement_spectrum', [10, 0]);
  cancelled = true;
  client.cancelActiveWork();
  cancelled = false; // Simulate a new run resetting S.cancelRequested immediately before nextFrame()
  await assert.rejects(pOld, CancelledError, 'canceled main-thread task must reject immediately');
  const pNew = client.runInWorker('unruh_entanglement_spectrum', [10, 0]);
  const resNew = await pNew;
  assert.equal(execCount, 1, 'only the new task (not the canceled one) may execute on main thread');
  assert.equal(resNew.length, 2);

  // 3. H-16 / M-14 / M-15 (DOM-backed checks: restoreFallback, bindSlider, applyLang <code>, ellipse guard, phase7/8 HUD, runExperiment cancel)
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevErr = console.error;
  try {
    console.error = () => {};
    let ellipseCalls = 0;
    const makeMockCtx = () => ({
      fillStyle: '', strokeStyle: '', lineWidth: 1, font: '',
      clearRect() {}, fillRect() {}, strokeRect() {}, beginPath() {},
      moveTo() {}, lineTo() {}, stroke() {}, fillText() {}, setLineDash() {},
      measureText: () => ({ width: 20 }), save() {}, restore() {}, rect() {}, clip() {}, arc() {},
      ellipse(_x, _y, rx, ry) {
        assert.ok(Number.isFinite(rx) && rx > 0 && Number.isFinite(ry) && ry > 0, `invalid ellipse radii (${rx}, ${ry})`);
        ellipseCalls++;
      },
      putImageData() {}, drawImage() {},
    });
    const elements = new Map();
    const makeEl = (id) => {
      const ctx2d = makeMockCtx();
      const listeners = new Map();
      const el = {
        id, width: 300, height: 150, hidden: false, disabled: false, value: '0',
        min: '', max: '', textContent: '', className: '', dataset: {}, style: {},
        children: [], childNodes: [], options: [],
        classList: { add() {}, remove() {} },
        getContext: () => ctx2d,
        getBoundingClientRect: () => ({ width: 300, height: 150, left: 0, top: 0 }),
        dispatchEvent(ev) {
          for (const fn of (listeners.get(ev.type) || [])) fn(ev);
        },
        setAttribute() {},
        getAttribute: () => '',
        addEventListener(type, fn) {
          if (!listeners.has(type)) listeners.set(type, []);
          listeners.get(type).push(fn);
        },
        replaceChildren(...nodes) {
          this.children = [];
          this.childNodes = [];
          for (const n of nodes) {
            if (n && n.id === 'frag' && Array.isArray(n.children)) {
              this.children.push(...n.children);
              this.childNodes.push(...n.children);
            } else {
              this.children.push(n);
              this.childNodes.push(n);
            }
          }
        },
        append(...nodes) {
          this.children.push(...nodes);
          this.childNodes.push(...nodes);
        },
        querySelectorAll: () => [],
        querySelector: () => null,
        closest: () => null,
      };
      return el;
    };
    const getEl = (id) => {
      if (!elements.has(id)) elements.set(id, makeEl(id));
      return elements.get(id);
    };
    const richNode = makeEl('rich-code-test');
    richNode.dataset.i18nRich = 'missing_key_keeps_es';
    richNode.childNodes = [
      { nodeType: 3, textContent: 'Usar ' },
      { nodeType: 1, tagName: 'CODE', textContent: 'qsu_cli' },
      { nodeType: 3, textContent: ' ahora' },
    ];
    globalThis.document = {
      getElementById: getEl,
      querySelector: () => null,
      querySelectorAll: (sel) => (sel === '[data-i18n-rich]' ? [richNode] : []),
      createElement: (tag) => {
        const node = makeEl(tag);
        node.nodeType = 1;
        node.tagName = String(tag).toUpperCase();
        return node;
      },
      createDocumentFragment: () => makeEl('frag'),
      createTextNode: (t) => ({ nodeType: 3, textContent: t }),
      documentElement: { lang: 'es' },
    };
    globalThis.window = { devicePixelRatio: 1 };

    const stateMod = await import('../js/state.js');
    const univMod = await import('../js/universe.js');
    const controlsMod = await import('../js/controls.js');
    const labUi = await import('../js/lab-ui.js');
    const analogMod = await import('../js/phases/analog.js');
    const spinorMod = await import('../js/phases/spinor-kaplan.js');
    const smMod = await import('../js/phases/sm-flavour.js');
    stateMod.refreshCanvasBindings();
    const prevS = { ...stateMod.S };
    const prevLang = setLangState('es');
    const prevExpLen = labUi.EXP.length;
    try {
      // 3a. M-15: applyLang preserves <code> inside [data-i18n-rich]
      labUi.applyLang('en');
      assert.ok(richNode.dataset.richEs.includes('<code>qsu_cli</code>'), `CODE tag lost: ${richNode.dataset.richEs}`);
      assert.ok(richNode.children.some((n) => n.tagName === 'CODE' && n.textContent === 'qsu_cli'));

      // 3b. M-14: bindSlider clamps to [min, max], ignores NaN, and does NOT invoke fn during registration
      const sEl = getEl('s-test-p1');
      const oEl = getEl('o-test-p1');
      sEl.min = '0.1';
      sEl.max = '0.5';
      sEl.value = '0.4';
      const seen = [];
      controlsMod.bindSlider('s-test-p1', (v) => seen.push(v), 2, false);
      assert.equal(seen.length, 0, 'bindSlider must not fire mutating callback on initial bind');
      assert.equal(oEl.textContent, '0.40');
      sEl.value = 'NaN';
      sEl.dispatchEvent({ type: 'input', isTrusted: false });
      assert.equal(seen.length, 0, 'bindSlider must ignore NaN input');
      sEl.value = '9.9';
      sEl.dispatchEvent({ type: 'input', isTrusted: false });
      assert.deepEqual(seen, [0.5], 'bindSlider must clamp above max');

      // 3c. M-15: phase11Overlay guards negative ellipse radii when S.W < 4
      stateMod.S.scenario = 10;
      stateMod.S.W = 2;
      stateMod.S.H = 2;
      stateMod.S.vort = [];
      stateMod.S.an = { setup: 2, re: [-1], fluid: [0, 0, 0, 0, 1] };
      assert.doesNotThrow(() => analogMod.phase11Overlay(1, 1, 1));
      assert.equal(ellipseCalls, 0, 'phase11Overlay must skip ellipse with non-positive radii');

      // 3d. M-15: phase7HUD guards NaN light_centroid & readLightQ unifies [0.1, 0.5]
      getEl('s-lq').value = '99';
      assert.equal(spinorMod.readLightQ(), 0.5);
      let idxCalled = false;
      stateMod.S.scenario = 4;
      stateMod.S.W = 32;
      stateMod.S.H = 32;
      stateMod.S.u = {
        light_rounds: () => 5,
        light_centroid: () => NaN,
        light_index_at: () => { idxCalled = true; return 1.0; },
      };
      const lines7 = ['', '', '', ''];
      spinorMod.phase7HUD(lines7);
      assert.equal(idxCalled, false, 'phase7HUD must not call light_index_at with NaN centroid');

      // 3e. M-15: phase8HUD guards non-finite (Infinity) Gauss residuals without throwing
      stateMod.S.scenario = 6;
      stateMod.S.smCfg = { ng: 1, quarks: false, colour: false, g: 0.6, gp: 0.4, gs: 0.8 };
      stateMod.S.u = {
        sm_gauss_residuals: () => [NaN, Infinity, 0],
        species_norm: () => 0,
        sm_masses: () => [0.4, 0, 0],
      };
      const lines8 = ['', '', '', ''];
      assert.doesNotThrow(() => smMod.phase8HUD(lines8));
      assert.ok(lines8[2].includes('—'), `Infinity Gauss residual must degrade gracefully: ${lines8[2]}`);

      // 3f. H-16: restoreFallback resets S.scenario to 0 and syncs DOM after strict createUniverse failure
      stateMod.S.scenario = 10;
      getEl('scenario').value = '10';
      getEl('view3d').hidden = false;
      let calls = 0;
      const fakeU = (w, h, dep) => ({
        width: () => w, height: () => h, depth: () => dep, dim: () => (dep > 1 ? 3 : 2), channels: () => 4,
        mass: () => 0.5, g: () => 0.1, e_max: () => 1.0, neighbor_coupling: () => 0.5, capacity: () => 0,
        gravity_mode: () => 0, gravity_gamma: () => 0, em_mode: () => 0, em_q: () => 0, em_kappa: () => 0.25,
        field_substeps: () => 1, gauge_group: () => 1, higgs_mode: () => 0, scenario: () => 0,
        set_render_mode() {}, free() {},
      });
      assert.throws(() => univMod.createUniverse('3d-96', {
        strict: true,
        factory: (w, h, dep) => {
          calls++;
          if (calls === 1) throw new Error('simulated allocation failure');
          return fakeU(w, h, dep);
        },
      }));
      assert.equal(stateMod.S.scenario, 0, 'restoreFallback must reset S.scenario to 0');
      assert.equal(getEl('scenario').value, '0', 'restoreFallback must reset #scenario select');
      assert.equal(getEl('grid').value, '2d-128', 'restoreFallback must reset #grid select');
      assert.equal(getEl('view3d').hidden, true, 'restoreFallback must hide #view3d');

      // 3g. M-14: runExperiment respects S.cancelRequested set during e.run(ctx) without marking done
      stateMod.S.crashed = false;
      stateMod.S.busy = false;
      stateMod.S.labRunning = false;
      stateMod.S.plBusy = false;
      const cancelExpId = 9998;
      labUi.addExperiment({
        id: cancelExpId,
        title: 'Cancel race test',
        desc: '',
        async run() {
          stateMod.S.cancelRequested = true;
          return { id: cancelExpId, rows: [], note: '' };
        },
      });
      await labUi.runExperiment(cancelExpId);
      assert.equal(stateMod.S.lastExpResults.has(cancelExpId), false, 'cancelled experiment must not store result');
      assert.equal(getEl(`exp-pr-${cancelExpId}`).value, 0, 'cancelled experiment progress must reset to 0');
    } finally {
      labUi.EXP.length = prevExpLen;
      stateMod.S.lastExpResults.delete(9998);
      setLangState(prevLang);
      Object.assign(stateMod.S, prevS);
    }
  } finally {
    console.error = prevErr;
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    const stateMod = await import('../js/state.js');
    stateMod.refreshCanvasBindings();
  }

  // 4. H-18: grabar_demos.py uses #exp-130 instead of broken h4 selector (local-only private video pipeline)
  const grabarPath = path.join(ROOT, 'videos_divulgacion', 'video2_tres_vias_investigacion', 'grabar_demos.py');
  if (fs.existsSync(grabarPath)) {
    const pySrc = fs.readFileSync(grabarPath, 'utf8');
    assert.ok(pySrc.includes("getElementById('exp-130')"), 'grabar_demos.py must target #exp-130');
    assert.ok(!pySrc.includes("querySelector('h4')"), 'grabar_demos.py must not use broken h4 selector');
  }
});

test('P2 audit regressions (round 2): on-demand rAF loop, worker argMulPtr/bigint tasks, and deterministic Exp 109', { skip: SKIP_WASM }, async () => {
  const { ALLOWED_TASKS, executeAllowedTask } = await import('../js/worker-tasks.js');
  const mod = await import('../pkg/qca_spacetime_lab.js');
  const wasm = mod.initSync({ module: fs.readFileSync(WASM_PATH) });
  const { QuantumSpacetimeUniverse: Universe } = mod;

  // 1. M-13 (worker-tasks.js): new allowlisted tasks, BigInt validation, and argMulPtr bounds
  for (const name of [
    'sea_inertness',
    'homogeneous_sea_run',
    'lorentz_violation_coefficients',
    'photon_polarization_rotation',
    'grover_relativistic_speed',
  ]) {
    assert.ok(Object.hasOwn(ALLOWED_TASKS, name), `${name} must be in ALLOWED_TASKS`);
  }
  const u = new Universe(8, 8, 1, 0.5, 0.0, 1);
  try {
    const inert = executeAllowedTask(u, wasm.memory, 'sea_inertness', [16, 10, 86n]);
    assert.ok(typeof inert.out === 'number' && Number.isFinite(inert.out) && inert.out < 1e-11);
    assert.throws(
      () => executeAllowedTask(u, wasm.memory, 'sea_inertness', [16, 10, -1n]),
      TypeError,
      'negative BigInt must be rejected by worker-tasks',
    );
    const hsea = executeAllowedTask(u, wasm.memory, 'homogeneous_sea_run', [0, 0.3, 1, 0.002, false, 16]);
    assert.equal(hsea.out.length, 32, 'homogeneous_sea_run must return 2 * steps f64 values');
    assert.ok(hsea.out.every((v) => Number.isFinite(v)));
    const lv = executeAllowedTask(u, wasm.memory, 'lorentz_violation_coefficients', [5]);
    assert.equal(lv.out.length, 10);
    const pr = executeAllowedTask(u, wasm.memory, 'photon_polarization_rotation', [0.21, 0.13, 0.07, 40]);
    assert.equal(pr.out.length, 4);
    const gs = executeAllowedTask(u, wasm.memory, 'grover_relativistic_speed', [2, 0.01, 20, 1, 0, 0]);
    assert.ok(typeof gs.out === 'number' && Number.isFinite(gs.out) && gs.out > 0.5);
  } finally {
    u.free();
  }

  // 2. M-13 (render.js / state.js): on-demand rAF stops when paused/busy and wakes on markDirty()
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;
  const prevImageData = globalThis.ImageData;
  try {
    globalThis.window = { devicePixelRatio: 1 };
    globalThis.ImageData = class MockImageData {
      constructor(data, width, height) {
        this.data = data;
        this.width = width;
        this.height = height;
      }
    };
    let nextRafId = 1;
    const rafQueue = [];
    globalThis.requestAnimationFrame = (cb) => {
      const id = nextRafId++;
      rafQueue.push({ id, cb });
      return id;
    };
    globalThis.cancelAnimationFrame = (id) => {
      const idx = rafQueue.findIndex((r) => r.id === id);
      if (idx >= 0) rafQueue.splice(idx, 1);
    };
    const makeCtx = () => ({
      fillStyle: '', strokeStyle: '', lineWidth: 1, font: '',
      clearRect() {}, fillRect() {}, strokeRect() {}, beginPath() {},
      moveTo() {}, lineTo() {}, stroke() {}, fillText() {}, setLineDash() {},
      measureText: () => ({ width: 20 }), save() {}, restore() {}, rect() {}, clip() {}, arc() {},
      putImageData() {}, drawImage() {},
      createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
    });
    const elMap = new Map();
    const getEl = (id) => {
      if (!elMap.has(id)) {
        const ctx = makeCtx();
        elMap.set(id, {
          id, width: 16, height: 16, hidden: false, disabled: false, value: '0',
          textContent: '', className: '', dataset: {}, style: {}, children: [],
          classList: { add() {}, remove() {} },
          getContext: () => ctx,
          getBoundingClientRect: () => ({ width: 16, height: 16, left: 0, top: 0 }),
          querySelectorAll: () => [],
          querySelector: (sel) => getEl(`${id}:${sel}`),
          closest: () => null,
          addEventListener() {},
          setAttribute() {},
          replaceChildren() {},
          append() {},
        });
      }
      return elMap.get(id);
    };
    globalThis.document = {
      hidden: false,
      getElementById: getEl,
      querySelector: (sel) => getEl(sel),
      querySelectorAll: () => [],
      addEventListener() {},
      createElement: () => getEl(`dyn-${Math.random()}`),
      createDocumentFragment: () => ({ append() {}, replaceChildren() {} }),
      body: { replaceChildren() {} },
    };

    const stateMod = await import('../js/state.js');
    const renderMod = await import('../js/render.js');
    stateMod.refreshCanvasBindings();
    const prevS = { ...stateMod.S };
    const uMock = new Universe(8, 8, 1, 0.5, 0.1, 1);
    try {
      stateMod.setWasm(wasm);
      Object.assign(stateMod.S, {
        u: uMock, W: 8, H: 8, D: 1, dim: 2, nc: 4, ncol: 1, scenario: 0,
        crashed: false, busy: false, labRunning: false, plBusy: false,
        paused: true, pointer: null, rafId: null,
        dirty: false, overlayDirty: false, diagDirty: false, spectrumDirty: false,
        imageData: null, memBuf: null, imgPtr: 0, imgW: 0, imgH: 0,
        fps: 0, fpsAcc: 0, fpsFrames: 0, lastT: 0,
      });

      // Idle paused state must NOT schedule rAF
      assert.equal(renderMod.shouldKeepLoopRunning(), false);
      renderMod.frame(100);
      assert.equal(rafQueue.length, 0, 'paused idle frame() must not schedule requestAnimationFrame');
      assert.equal(stateMod.S.rafId, null);

      // markDirty() while paused schedules 1 wake frame; after rendering it, rAF stops again
      stateMod.markDirty();
      assert.equal(rafQueue.length, 1, 'markDirty() while paused must schedule a single wake rAF');
      const wake = rafQueue.shift();
      wake.cb(116);
      assert.equal(rafQueue.length, 0, 'after painting dirty paused frame, rAF must stop again');
      assert.equal(stateMod.S.dirty, false);

      // Busy state without dirty flags must NOT spin rAF
      stateMod.S.paused = false;
      stateMod.S.labRunning = true;
      renderMod.frame(132);
      assert.equal(rafQueue.length, 0, 'busy experiment frame() must not spin rAF');

      // Resuming unpaused & idle schedules rAF continuously
      stateMod.S.labRunning = false;
      renderMod.scheduleFrame();
      assert.equal(rafQueue.length, 1, 'unpaused scheduleFrame() must start rAF');
      const runTick = rafQueue.shift();
      runTick.cb(148);
      assert.equal(rafQueue.length, 1, 'running simulation must keep scheduling rAF');
      assert.ok(uMock.time_step() > 0, 'unpaused frame() must advance simulation');
    } finally {
      if (stateMod.S.u === uMock) uMock.free();
      Object.assign(stateMod.S, prevS);
    }
  } finally {
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
    globalThis.ImageData = prevImageData;
    const stateMod = await import('../js/state.js');
    stateMod.refreshCanvasBindings();
  }

  // 3. M-13 (open-quantum-mps.js): Exp 109 uses deterministic gaussRng(109) and worker offload
  const oqSrc = fs.readFileSync(path.join(ROOT, 'js', 'experiments', 'open-quantum-mps.js'), 'utf8');
  assert.ok(oqSrc.includes('gaussRng(109)'), 'Exp 109 must use deterministic gaussRng(109)');
  assert.ok(!oqSrc.includes('gaussRand'), 'Exp 109 must not use non-deterministic gaussRand');
  assert.ok(oqSrc.includes("runInWorker('lorentz_violation_coefficients'"));
  assert.ok(oqSrc.includes("runInWorker('photon_polarization_rotation'"));
  assert.ok(oqSrc.includes("runInWorker('grover_relativistic_speed'"));
});

test('P3 audit regressions (round 2): LRU cache, cached filter, step_n in ctx.run, i18n title & dead-code cleanup', async () => {
  const { I18N_TITLE_EN } = await import('../js/i18n.js');
  const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  const titleKeys = [...html.matchAll(/data-i18n-title="([^"]+)"/g)].map((m) => m[1]);
  assert.ok(titleKeys.length >= 1, 'index.html must expose at least one data-i18n-title attribute');
  for (const k of titleKeys) {
    assert.ok(Object.hasOwn(I18N_TITLE_EN, k), `Missing I18N_TITLE_EN entry for ${k}`);
  }

  // Verify LRU eviction on S.lastExpResults via cacheExperimentResult
  const stateMod = await import('../js/state.js');
  const labUiMod = await import('../js/lab-ui.js');
  const prevCache = new Map(stateMod.S.lastExpResults);
  try {
    stateMod.S.lastExpResults.clear();
    const lim = labUiMod.MAX_CACHED_EXP_RESULTS;
    assert.ok(lim >= 8 && lim <= 64);
    for (let i = 1; i <= lim + 5; i++) {
      labUiMod.cacheExperimentResult(i, { id: i, rows: [] });
    }
    assert.equal(stateMod.S.lastExpResults.size, lim, 'LRU cache must cap S.lastExpResults size');
    assert.equal(stateMod.S.lastExpResults.has(1), false, 'oldest entries must be evicted');
    assert.equal(stateMod.S.lastExpResults.has(lim + 5), true, 'newest entries must remain');
    // Touching an existing key promotes it so it survives the next eviction
    labUiMod.cacheExperimentResult(6, { id: 6, rows: [] });
    labUiMod.cacheExperimentResult(999, { id: 999, rows: [] });
    assert.equal(stateMod.S.lastExpResults.has(6), true, 'refreshed key must be promoted in LRU order');
    assert.equal(stateMod.S.lastExpResults.has(7), false, 'unreferenced oldest key must be evicted');
  } finally {
    stateMod.S.lastExpResults.clear();
    for (const [k, v] of prevCache.entries()) stateMod.S.lastExpResults.set(k, v);
  }

  // Verify lab-ui uses step_n when !each and caches haystack e._hay
  const labSrc = fs.readFileSync(path.join(ROOT, 'js', 'lab-ui.js'), 'utf8');
  assert.ok(labSrc.includes('S.u.step_n(kk)'), 'ctx.run() must batch steps via step_n(kk) when !each');
  assert.ok(labSrc.includes('e._hay'), 'applyExperimentFilter() must cache search haystack on experiment objects');
  assert.ok(labSrc.includes('[data-i18n-title]'), 'applyLang() must translate [data-i18n-title] attributes');

  // Verify dead plLab() / lazy_walk_c_eff cleanup and i18n bi() coverage
  const wsaSrc = fs.readFileSync(path.join(ROOT, 'js', 'experiments', 'wilson-skyrme-analog.js'), 'utf8');
  const exp96Slice = wsaSrc.slice(wsaSrc.indexOf('id: 96,'), wsaSrc.indexOf('id: 97,'));
  assert.ok(!exp96Slice.includes('plLab()'), 'Exp 96 must not allocate dead plLab() Universe');
  const smPairsSrc = fs.readFileSync(path.join(ROOT, 'js', 'experiments', 'sm-pairs.js'), 'utf8');
  assert.ok(!smPairsSrc.includes('c0 = u.lazy_walk_c_eff'), 'Exp 86 must not keep unused c0');
  const pairLabSrc = fs.readFileSync(path.join(ROOT, 'js', 'pair-lab.js'), 'utf8');
  assert.ok(pairLabSrc.includes("bi('fotón (todas las capas)'"), 'pair-lab.js legend must use bi()');
  const uniSrc = fs.readFileSync(path.join(ROOT, 'js', 'universe.js'), 'utf8');
  assert.ok(uniSrc.includes("showToast(bi("), 'universe.js fallback toast must use bi()');
  const smFlSrc = fs.readFileSync(path.join(ROOT, 'js', 'phases', 'sm-flavour.js'), 'utf8');
  assert.ok(smFlSrc.includes("bi('Sin quarks:"), 'sm-flavour.js toast must use bi()');
});

test('P0 audit regressions (round 3): live dirty throttling, background worker isolation/cancel, and setBusy crash guard', async () => {
  const { createWorkerClient } = await import('../js/worker-client.js');
  const { CancelledError } = await import('../js/utils.js');

  // 1. P0-6a: cancelBackgroundWork terminates idle background Worker without firing onCancel
  let terminated = 0;
  let cancelToasts = 0;
  class HangingWorker {
    constructor() {
      this.onmessage = null;
      this.onerror = null;
      this.onmessageerror = null;
    }
    postMessage() { /* intentionally pending */ }
    terminate() { terminated++; }
  }
  const bgClient = createWorkerClient({
    getWasm: () => null,
    getPlLab: () => null,
    resetPlLabBuffers: () => {},
    isCancelled: () => false,
    isBusy: () => false,
    getCancelMessage: () => 'cancelled',
    onCancel: () => { cancelToasts++; },
    onFatal: () => {},
    WorkerCtor: HangingWorker,
  });
  const bgPromise = bgClient.runInWorker('parametric_resonance', [0.5, -0.03, 0.5, 2, 64, 0], { background: true });
  bgClient.cancelBackgroundWork();
  await assert.rejects(bgPromise, CancelledError, 'cancelBackgroundWork must reject pending background task');
  assert.equal(terminated, 1, 'cancelBackgroundWork must terminate worker running only background tasks');
  assert.equal(cancelToasts, 0, 'cancelBackgroundWork must be silent (no user cancel toast)');

  // 2. P0-6b: Main-thread fallback background task aborts BEFORE runOnMainThread/resetPlLabBuffers when busy turns true
  let busyFlag = false;
  let mainCalls = 0;
  let resetCalls = 0;
  const fallbackClient = createWorkerClient({
    getWasm: () => ({ memory: { buffer: new ArrayBuffer(64) } }),
    getPlLab: () => ({
      parametric_resonance() {
        mainCalls++;
        return new Float64Array([0.1]);
      },
    }),
    resetPlLabBuffers: () => { resetCalls++; },
    isCancelled: () => false,
    isBusy: () => busyFlag,
    getCancelMessage: () => 'cancelled',
    onCancel: () => {},
    onFatal: () => {},
    WorkerCtor: null,
  });
  const fbPromise = fallbackClient.runInWorker('parametric_resonance', [0.5, -0.03, 0.5, 2, 64, 0], { background: true });
  // Foreground Pair Lab becomes busy while the background task awaits nextFrame()
  busyFlag = true;
  await assert.rejects(fbPromise, CancelledError, 'fallback background probe must abort when foreground work turns busy');
  assert.equal(mainCalls, 0, 'background probe must not touch S.plU while foreground task is busy');
  assert.equal(resetCalls, 0, 'background probe must not call resetPlLabBuffers() while foreground task is busy');

  // 3. P0-5 + crash guard: markLiveDirty throttles FFT/DOM, bindSlider flushes on change, setBusy(false) respects S.crashed
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;
  const prevImageData = globalThis.ImageData;
  try {
    const els = new Map();
    const makeEl = (id, tag = 'div') => {
      const listeners = new Map();
      const el = {
        id,
        tagName: tag.toUpperCase(),
        value: '0.2',
        min: '0',
        max: '1',
        textContent: '',
        hidden: false,
        disabled: false,
        width: 300,
        height: 150,
        dataset: {},
        style: {},
        classList: { toggle() {}, add() {}, remove() {} },
        setAttribute() {},
        getAttribute() { return ''; },
        closest() { return null; },
        replaceChildren() {},
        getBoundingClientRect() { return { width: 300, height: 150 }; },
        getContext() {
          return {
            clearRect() {}, strokeRect() {}, fillRect() {}, fillText() {},
            beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, save() {}, restore() {},
            rect() {}, clip() {}, setLineDash() {}, putImageData() {},
            measureText(s) { return { width: String(s).length * 6 }; },
          };
        },
        addEventListener(ev, fn) {
          if (!listeners.has(ev)) listeners.set(ev, []);
          listeners.get(ev).push(fn);
        },
        dispatchEvent(ev) {
          for (const fn of listeners.get(ev.type) || []) fn(ev);
        },
      };
      els.set(id, el);
      return el;
    };
    const getEl = (id) => els.get(id) || makeEl(id);
    const langBtn = makeEl('btn-lang-en', 'button');
    const asideBtn = makeEl('btn-soup', 'button');
    const asideEl = {
      querySelectorAll() { return [asideBtn]; },
    };
    globalThis.ImageData = class MockImageData {
      constructor(data, w, h) { this.data = data; this.width = w; this.height = h; }
    };
    globalThis.requestAnimationFrame = () => 1;
    globalThis.cancelAnimationFrame = () => {};
    globalThis.window = { devicePixelRatio: 1, matchMedia: () => ({ matches: false }) };
    globalThis.document = {
      hidden: false,
      getElementById: (id) => (els.has(id) ? els.get(id) : (['view', 'overlay', 'diag', 'hud', 'warnings', 'toast'].includes(id) ? getEl(id) : null)),
      querySelector: (sel) => (sel === 'aside' ? asideEl : null),
      querySelectorAll: (sel) => (sel === '#lang-seg button' ? [langBtn] : []),
      createElement: (tag) => makeEl(`anon-${Math.random()}`, tag),
    };

    const stateMod = await import('../js/state.js');
    const renderMod = await import('../js/render.js');
    const controlsMod = await import('../js/controls.js');
    const universeMod = await import('../js/universe.js');
    stateMod.refreshCanvasBindings();
    const prevS = { ...stateMod.S };
    const prevWasm = stateMod.getWasm();
    try {
      // 3a. markLiveDirty must NOT set diagDirty or spectrumDirty
      stateMod.S.dirty = false;
      stateMod.S.overlayDirty = false;
      stateMod.S.diagDirty = false;
      stateMod.S.spectrumDirty = false;
      stateMod.S.diagPending = false;
      stateMod.S.spectrumPending = false;
      stateMod.markLiveDirty();
      assert.equal(stateMod.S.dirty, true);
      assert.equal(stateMod.S.diagDirty, false, 'markLiveDirty must not bypass frame throttle via diagDirty');
      assert.equal(stateMod.S.spectrumDirty, false, 'markLiveDirty must not force immediate FFT via spectrumDirty');
      assert.equal(stateMod.S.diagPending, true);
      assert.equal(stateMod.S.spectrumPending, true);

      // 3b. bindSlider uses markLiveDirty on trusted input and flushes markDirty on change
      const sEl = getEl('s-live-p0');
      getEl('o-live-p0');
      controlsMod.bindSlider('s-live-p0', () => {}, 2, true);
      stateMod.S.diagDirty = false;
      stateMod.S.spectrumDirty = false;
      stateMod.S.diagPending = false;
      stateMod.S.spectrumPending = false;
      stateMod.S.crashed = false;
      stateMod.S.busy = false;
      stateMod.S.labRunning = false;
      stateMod.S.plBusy = false;
      sEl.value = '0.6';
      sEl.dispatchEvent({ type: 'input', isTrusted: true });
      assert.equal(stateMod.S.diagDirty, false, 'trusted slider drag input must throttle diagnostics');
      assert.equal(stateMod.S.diagPending, true, 'trusted slider drag input must mark diagnostics pending');
      sEl.dispatchEvent({ type: 'change', isTrusted: true });
      assert.equal(stateMod.S.diagDirty, true, 'slider change (release) must flush markDirty');
      assert.equal(stateMod.S.diagPending, false);

      // 3c. 20 frames of live dragging (markLiveDirty every frame) must NOT invoke compute_power_spectrum 20 times
      const fakeMem = new ArrayBuffer(1024);
      stateMod.setWasm({ memory: { buffer: fakeMem } });
      let spectrumCalls = 0;
      const uFake = {
        time_step: () => 0,
        render_rgba() {},
        get_image_ptr: () => 16,
        get_image_len: () => 16,
        width: () => 2,
        height: () => 2,
        depth: () => 1,
        em_mode: () => 0,
        higgs_mode: () => 0,
        compute_power_spectrum() { spectrumCalls++; },
        spectrum_len: () => 0,
        analyze_solitons: () => 0,
        ipr: () => 1.25,
        total_norm: () => 1,
        max_density: () => 0.5,
        gauge_group: () => 1,
        gravity_mode: () => 0,
        capacity: () => 0,
        capacity_activity: () => 0,
        capacity_last_iterations: () => 0,
        e_max: () => 1,
        g: () => 0.1,
        effective_mass: () => 1,
        mass: () => 0.5,
        alpha: () => 0.5,
      };
      Object.assign(stateMod.S, {
        u: uFake, W: 2, H: 2, D: 1, dim: 2, nc: 4, scenario: 0,
        paused: true, pointer: null, crashed: false, busy: false, labRunning: false, plBusy: false,
        frame: 0, lastDiagStep: 0, lastSpectrumStep: 0, lastAnalysedStep: 0,
        dirty: false, overlayDirty: false, diagDirty: false, spectrumDirty: false,
        diagPending: false, spectrumPending: false, autoSpec: null, an: null,
        memBuf: null, imageData: null, imgPtr: 0, imgW: 0, imgH: 0,
      });
      for (let f = 0; f < 20; f++) {
        stateMod.markLiveDirty();
        renderMod.frame(100 + f * 16);
      }
      assert.equal(spectrumCalls, 0, '20 frames of live dragging (frames 1..20) must not trigger 60fps FFT storm');
      // On frame 30 it runs once, and after flush it clears pending
      for (let f = 20; f < 30; f++) {
        stateMod.markLiveDirty();
        renderMod.frame(100 + f * 16);
      }
      assert.equal(spectrumCalls, 1, '30 frames of live dragging must compute_power_spectrum at most once (2 Hz)');

      // 3d. setBusy(false) must NOT unlock UI controls when S.crashed === true
      stateMod.S.crashed = false;
      asideBtn.disabled = false;
      langBtn.disabled = false;
      universeMod.setBusy(true, 'exp');
      assert.equal(asideBtn.disabled, true);
      assert.equal(langBtn.disabled, true);
      stateMod.S.crashed = true;
      universeMod.setBusy(false);
      assert.equal(asideBtn.disabled, true, 'setBusy(false) must keep aside controls disabled after fatal crash');
      assert.equal(langBtn.disabled, true, 'setBusy(false) must keep #lang-seg disabled after fatal crash');
      assert.equal(asideBtn.dataset.busyDisabled, undefined);
    } finally {
      stateMod.setWasm(prevWasm);
      Object.assign(stateMod.S, prevS);
    }
  } finally {
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
    globalThis.ImageData = prevImageData;
    const stateMod = await import('../js/state.js');
    stateMod.refreshCanvasBindings();
  }
});

test('P1 audit regressions (round 3): pre-call argMulPtr guard, lenGetter bounds, visibility-safe nextFrame, shared WebAssembly.Module', async () => {
  // 1. P1-3: argMulPtr must validate/clamp BEFORE invoking the WASM method
  const mem = new WebAssembly.Memory({ initial: 1 });
  const f64 = new Float64Array(mem.buffer);
  f64.set([1.5, 2.5, 3.5, 4.5], 8);
  let seaCalls = 0;
  let seaLastSteps = -1;
  const mockU = {
    homogeneous_sea_run(_m, _th, _q, _e0, _back, steps) {
      seaCalls++;
      seaLastSteps = steps;
      return 64;
    },
    homogeneous_sea_len() {
      return 4;
    },
    vortex_radial_bdg() {
      return 64;
    },
    vortex_radial_bdg_len() {
      return 1; // intentionally shorter than fixedPtr len=2
    },
  };
  assert.throws(
    () => executeAllowedTask(mockU, mem, 'homogeneous_sea_run', [0.1, 0.3, 0.1, 0.01, false, -1]),
    TypeError,
    'negative argMulPtr count must throw TypeError before calling WASM',
  );
  assert.equal(seaCalls, 0, 'WASM homogeneous_sea_run must NOT be called when count is negative');
  assert.throws(
    () => executeAllowedTask(mockU, mem, 'homogeneous_sea_run', [0.1, 0.3, 0.1, 0.01, false]),
    TypeError,
    'missing argMulPtr count must throw TypeError before calling WASM',
  );
  assert.equal(seaCalls, 0, 'WASM homogeneous_sea_run must NOT be called when count is missing');

  const clamped = executeAllowedTask(mockU, mem, 'homogeneous_sea_run', [0.1, 0.3, 0.1, 0.01, false, 999_999]);
  assert.equal(seaCalls, 1);
  assert.equal(seaLastSteps, 20_000, 'argMulPtr must clamp count to maxArg BEFORE passing to WASM');
  assert.equal(clamped.out.length, 4, 'argMulPtr must cap slice length by authoritative homogeneous_sea_len()');

  assert.throws(
    () => executeAllowedTask(mockU, mem, 'vortex_radial_bdg', [2, 9.5, 2]),
    RangeError,
    'fixedPtr must throw RangeError when authoritative lenGetter reports fewer elements than expected',
  );

  // 2. P1-5: nextFrame() resolves and cancels pending rAF if document.hidden flips true after rAF is registered
  const prevDoc = globalThis.document;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;
  try {
    const visListeners = new Set();
    let cancelledId = null;
    globalThis.document = {
      hidden: false,
      addEventListener(ev, fn) { if (ev === 'visibilitychange') visListeners.add(fn); },
      removeEventListener(ev, fn) { if (ev === 'visibilitychange') visListeners.delete(fn); },
    };
    globalThis.requestAnimationFrame = () => 77;
    globalThis.cancelAnimationFrame = (id) => { cancelledId = id; };
    const { nextFrame } = await import('../js/utils.js');
    const p = nextFrame();
    assert.equal(visListeners.size, 1, 'nextFrame must subscribe to visibilitychange while rAF is pending');
    globalThis.document.hidden = true;
    for (const fn of Array.from(visListeners)) fn();
    await p;
    assert.equal(cancelledId, 77, 'nextFrame must cancel pending rAF when tab becomes hidden');
    assert.equal(visListeners.size, 0, 'nextFrame must remove visibilitychange listener after resolving');
  } finally {
    globalThis.document = prevDoc;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
  }

  // 3. P1-8: createWorkerClient forwards precompiled WebAssembly.Module on worker spawn
  const minimalWasm = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]);
  const compiledMod = await WebAssembly.compile(minimalWasm);
  const posted = [];
  class InitMockWorker {
    postMessage(msg) {
      posted.push(msg);
      if (msg.id !== undefined) {
        queueMicrotask(() => this.onmessage && this.onmessage({ data: { id: msg.id, ok: true, result: 42 } }));
      }
    }
    terminate() {}
  }
  const client = createWorkerClient({
    getWasm: () => null,
    getWasmModule: () => compiledMod,
    getPlLab: () => null,
    resetPlLabBuffers: () => {},
    isCancelled: () => false,
    isBusy: () => false,
    getCancelMessage: () => 'cancelled',
    onCancel: () => {},
    onFatal: () => {},
    WorkerCtor: InitMockWorker,
  });
  const res = await client.runInWorker('sea_inertness', [8, 2, 1n]);
  assert.equal(res, 42);
  assert.equal(posted.length, 2);
  assert.equal(posted[0].type, 'init');
  assert.strictEqual(posted[0].module, compiledMod, 'Worker must receive precompiled WebAssembly.Module before first task');
  client.cancelActiveWork();
});

test('P2 audit regressions (round 3): DPR cap, pagehide Worker cleanup, utils domain guards, strict CSP/WCAG & i18n', async () => {
  const { safeDpr, pushCapped, leapOmega, sinFit, sinFitDrift, minImage, forgacsF } = await import('../js/utils.js');
  const { setLangState, getLang, translateWasmMessage } = await import('../js/i18n.js');
  const { createWorkerClient } = await import('../js/worker-client.js');

  // 1. P2-9: safeDpr caps devicePixelRatio at 2
  const prevWin = globalThis.window;
  try {
    globalThis.window = { devicePixelRatio: 4 };
    assert.equal(safeDpr(), 2, 'safeDpr must cap 4x DPR at 2');
    globalThis.window = { devicePixelRatio: 1.5 };
    assert.equal(safeDpr(), 1.5, 'safeDpr must preserve DPR <= 2');
    globalThis.window = { devicePixelRatio: NaN };
    assert.equal(safeDpr(), 1, 'safeDpr must fallback to 1 on NaN');
  } finally {
    globalThis.window = prevWin;
  }

  // 2. P2-9: pushCapped bounds history array cleanly without per-step shift
  const hist = [];
  for (let i = 0; i < 150; i++) pushCapped(hist, i, 50);
  assert.ok(hist.length <= 82 && hist.length >= 50, `unexpected capped length: ${hist.length}`);
  assert.equal(hist[hist.length - 1], 149);

  // 3. P2-9: worker-client terminates active Worker on pagehide (bfcache eligibility)
  const pageHideListeners = new Set();
  let terminated = 0;
  class PageHideMockWorker {
    postMessage(msg) {
      if (msg.id !== undefined) {
        queueMicrotask(() => this.onmessage && this.onmessage({ data: { id: msg.id, ok: true, result: 7 } }));
      }
    }
    terminate() { terminated++; }
  }
  const prevWin2 = globalThis.window;
  try {
    globalThis.window = {
      addEventListener: (ev, fn) => { if (ev === 'pagehide') pageHideListeners.add(fn); },
      removeEventListener: (ev, fn) => { if (ev === 'pagehide') pageHideListeners.delete(fn); },
    };
    const wc = createWorkerClient({
      getWasm: () => null,
      getPlLab: () => null,
      resetPlLabBuffers: () => {},
      isCancelled: () => false,
      isBusy: () => false,
      getCancelMessage: () => 'cancelled',
      onCancel: () => {},
      onFatal: () => {},
      WorkerCtor: PageHideMockWorker,
    });
    assert.equal(pageHideListeners.size, 1, 'worker-client must register a pagehide listener');
    assert.equal(await wc.runInWorker('sea_inertness', [8, 2, 1n]), 7);
    assert.equal(terminated, 0);
    for (const fn of Array.from(pageHideListeners)) fn();
    assert.equal(terminated, 1, 'pagehide must terminate active Worker immediately');
    wc.dispose();
    assert.equal(pageHideListeners.size, 0, 'dispose() must detach pagehide listener');
  } finally {
    globalThis.window = prevWin2;
  }

  // 4. P2-7: utils domain guards (leapOmega, sinFit, sinFitDrift, minImage, forgacsF)
  assert.ok(Number.isFinite(leapOmega(1.0, Math.PI, 0.5, 1)), 'leapOmega must clamp asin arg instead of NaN');
  assert.ok(Number.isNaN(leapOmega(0.25, 0.1, 0.1, 0)), 'leapOmega must return NaN when s <= 0');
  assert.ok(Number.isNaN(minImage(1.0, 0)), 'minImage must return NaN for L <= 0');
  assert.ok(Number.isNaN(forgacsF(-1)), 'forgacsF must return NaN for r < 0');
  assert.ok(Number.isNaN(sinFit([], [], 0.1, 1.0).w), 'sinFit must return NaN on empty input');
  assert.ok(Number.isNaN(sinFit([0, 1, 2], [0, 1, 0], 1.0, 0.5).w), 'sinFit must return NaN when wlo >= whi');
  assert.ok(Number.isNaN(sinFitDrift([0, 1, 2], [0, 1, 0], 0.1, 1.0).w), 'sinFitDrift must require >= 4 points');

  // 5. P2-2 & Sec. 6: strict CSP without data:, favicon.svg exists, WCAG 2.1 AA landmarks/live regions & contrast
  const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  assert.ok(fs.existsSync(path.join(ROOT, 'favicon.svg')), 'static favicon.svg must exist at repo root');
  assert.ok(html.includes('href="./favicon.svg"'), 'index.html must link ./favicon.svg');
  assert.ok(html.includes("img-src 'self';") && !html.includes("img-src 'self' data:"), 'CSP must restrict img-src to self without data:');
  assert.ok(html.includes('class="skip-link" href="#stage"'), 'index.html must include skip-to-content link');
  assert.ok(html.includes('id="view"') && html.includes('role="application"') && html.includes('aria-keyshortcuts=') && html.includes('aria-describedby="view-kbd-hint"'), '#view canvas must use interactive ARIA attributes');
  assert.ok(html.includes('id="fatal-live" class="sr-only" role="alert"'), 'persistent #fatal-live alert region must be present');
  assert.ok(!html.includes('id="aside-busy-bar" class="row row-nowrap" role="status"'), '#aside-busy-bar must not wrap interactive cancel button inside role="status"');
  assert.ok(html.includes('id="warnings" role="region" aria-label='), '#warnings must remain a named region while #toast/#fatal-live own live announcements');
  assert.ok(html.includes('<section id="lab" aria-labelledby="lab-heading">'), '#lab must be a named landmark');
  assert.ok(html.includes('id="insp-body" class="hint" data-i18n="insp_hint"'), '#insp-body must wire data-i18n="insp_hint"');
  assert.ok(html.includes('data-i18n="hud_loading"'), '#hud initial text must be localizable via data-i18n');

  const plotsSrc = fs.readFileSync(path.join(ROOT, 'js', 'plots.js'), 'utf8');
  const renderSrc = fs.readFileSync(path.join(ROOT, 'js', 'render.js'), 'utf8');
  assert.ok(!plotsSrc.includes("'#555'") && plotsSrc.includes("'#7d8796'"), 'plots.js reference line must meet WCAG contrast');
  assert.ok(!renderSrc.includes("'#555'") && renderSrc.includes("'#7d8796'"), 'render.js reference line must meet WCAG contrast');

  // 6. Sec. 6: translateWasmMessage translates Rust messages in EN mode and preserves ES in ES mode
  const prevLang = getLang();
  try {
    const sampleEs = 'El escenario luz es solo 2D (§2.19).';
    setLangState('es');
    assert.equal(translateWasmMessage(sampleEs), sampleEs);
    setLangState('en');
    assert.equal(translateWasmMessage(sampleEs), 'Light scenario is 2D only (§2.19).');
    assert.equal(translateWasmMessage('El escenario 99 aún no existe en esta versión.'), 'Scenario 99 does not exist in this version.');
  } finally {
    setLangState(prevLang);
  }
});

test('P3 audit regressions (round 3): worker.js protocol, prefixPtr/setup, pair-lab, twd-skyrme-floquet, app boot, controls-pointer & real experiments', { skip: SKIP_WASM }, async () => {
  const pkgMod = await import('../pkg/qca_spacetime_lab.js');
  const wasmBytes = fs.readFileSync(WASM_PATH);
  const wasm = pkgMod.initSync({ module: wasmBytes });
  const Universe = pkgMod.QuantumSpacetimeUniverse;
  const compiledMod = await WebAssembly.compile(wasmBytes);

  // 1. Real js/worker.js protocol execution (init with WebAssembly.Module, valid run, disallowed rejection)
  const prevSelf = globalThis.self;
  try {
    const listeners = [];
    const posted = [];
    globalThis.self = {
      addEventListener(type, fn) {
        if (type === 'message') listeners.push(fn);
      },
      postMessage(msg) {
        posted.push(msg);
      },
    };
    await import(`../js/worker.js?p3=${Date.now()}`);
    assert.equal(listeners.length, 1, 'worker.js must register a single message listener');
    const dispatch = (data) => listeners[0]({ data });
    dispatch({ type: 'init', module: compiledMod });

    const waitMsg = (id) => new Promise((resolve, reject) => {
      const deadline = Date.now() + 5000;
      const poll = () => {
        const hit = posted.find((m) => m && m.id === id);
        if (hit) return resolve(hit);
        if (Date.now() > deadline) return reject(new Error(`Timeout waiting for worker message id=${id}`));
        setTimeout(poll, 5);
      };
      poll();
    });

    dispatch({ id: 101, method: 'spin2_emergent_gravity_check', args: [] });
    const okMsg = await waitMsg(101);
    assert.equal(okMsg.ok, true, `worker.js valid task failed: ${okMsg.error}`);
    assert.ok(okMsg.result instanceof Float64Array && okMsg.result.length >= 7);
    assert.ok(Array.from(okMsg.result).every((v) => Number.isFinite(v)));

    dispatch({ id: 102, method: 'clear', args: [] });
    const badMsg = await waitMsg(102);
    assert.equal(badMsg.ok, false, 'worker.js must reject non-allowlisted method');
    assert.match(badMsg.error, /Disallowed worker task/);
  } finally {
    if (prevSelf === undefined) delete globalThis.self;
    else globalThis.self = prevSelf;
  }

  // 2. Real executeAllowedTask execution for `prefixPtr` (gaussian_desqueezing_run) and `opts.setup` (bdg_power_rate)
  const uTask = new Universe(8, 8, 1, 0.5, 0.1, 1);
  try {
    const pref = executeAllowedTask(uTask, wasm.memory, 'gaussian_desqueezing_run', [0, 0.5, 0.2, 0.1, 0, 1.0, 40]);
    assert.ok(pref.out instanceof Float64Array && pref.out.length >= 7, 'prefixPtr must return full header+body slice');
    assert.ok(Array.from(pref.out).every((v) => Number.isFinite(v)), 'gaussian_desqueezing_run output must be finite');
    assert.equal(pref.out.length, 7 + 4 * Math.floor(pref.out[6]));

    const setupRes = executeAllowedTask(
      uTask,
      wasm.memory,
      'bdg_power_rate',
      [10],
      { setup: [['acoustic_strip_init', [64, 4, -0.05, -0.4, 8, 0.5]]] },
    );
    assert.equal(typeof setupRes.out, 'number');
    assert.ok(Number.isFinite(setupRes.out), `bdg_power_rate with opts.setup must return finite number, got ${setupRes.out}`);

    assert.throws(
      () => executeAllowedTask(uTask, wasm.memory, 'bdg_power_rate', [10], { setup: [['clear', []]] }),
      /Disallowed worker setup method/,
    );
  } finally {
    uTask.free();
  }

  // 3. Real js/pair-lab.js analytical helpers & plUI DOM state switching + js/plots.js fallback heatmap path
  const pairLab = await import('../js/pair-lab.js');
  assert.equal(pairLab.nodeLabel(0), '(0, 0, 0)');
  assert.equal(pairLab.nodeOdd(0), false);
  assert.equal(pairLab.nodeOdd(1), true);
  assert.ok(Number.isFinite(pairLab.schPred(0.1, 0.02, 0.5)) && pairLab.schPred(0.1, 0.02, 0.5) > 0);
  assert.ok(Number.isFinite(pairLab.decayPred(0, 0.1, 0.5, 0.05)));
  assert.ok(Number.isFinite(pairLab.decayPred(1, 0.1, 0.5, 0.05)));
  assert.ok(Number.isFinite(pairLab.decayPred(2, 0.1, 0.5, 0.05)));
  const cDir3 = pairLab.colourDir('3');
  assert.ok(cDir3 instanceof Float32Array && cDir3.length === 8 && cDir3[2] === 1);

  // Exercise plots.js fillRect fallback heatmap path (when document.createElement is unavailable)
  const prevDocPlot = globalThis.document;
  const prevWinPlot = globalThis.window;
  try {
    globalThis.window = { devicePixelRatio: 1 };
    globalThis.document = undefined;
    let rectCount = 0;
    const mockCtx = {
      fillStyle: '', strokeStyle: '', lineWidth: 1, font: '', textAlign: 'left',
      clearRect() {}, fillRect() { rectCount++; },
      strokeRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {},
      fillText() {}, setLineDash() {}, save() {}, restore() {}, rect() {}, clip() {},
      measureText: () => ({ width: 20 }),
    };
    const mockCanvas = {
      width: 0, height: 0,
      getBoundingClientRect: () => ({ width: 160, height: 120 }),
      getContext: () => mockCtx,
    };
    drawPlot(mockCanvas, {
      heatmap: { n: 4, data: new Float64Array([-1, -0.5, 0, 0.5, 1, NaN, 0.2, -0.2, 0, 0, 0.5, -0.5, 0.1, -0.1, 0.8, -0.8]) },
      xlabel: 'q', ylabel: 'p',
    });
    assert.ok(rectCount >= 16, `plots.js heatmap fallback must render 4x4 cells, got ${rectCount}`);
  } finally {
    globalThis.document = prevDocPlot;
    globalThis.window = prevWinPlot;
  }

  // 4. Real js/phases/twd-skyrme-floquet.js (twdConfigure, skyInit, flqConfigure, phase10Click, phase10Analysis)
  //    + js/controls-pointer.js (togglePause) + js/app.js (bootApp)
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const stateMod = await import('../js/state.js');
  const prevS = { ...stateMod.S };
  try {
    globalThis.window = { devicePixelRatio: 1 };
    const els = new Map();
    const mkEl = (id, props = {}) => {
      const listeners = new Map();
      const el = {
        id, value: '0', checked: false, hidden: false, disabled: false,
        textContent: '', className: '', dataset: {}, style: {},
        addEventListener: (ev, fn) => {
          if (!listeners.has(ev)) listeners.set(ev, []);
          listeners.get(ev).push(fn);
        },
        dispatchEvent: (ev) => {
          for (const fn of (listeners.get(ev.type) || [])) fn(ev);
        },
        setAttribute() {},
        replaceChildren() {},
        append() {},
        classList: { add() {}, remove() {}, toggle() {} },
        querySelectorAll: () => [],
        getContext: () => null,
        getBoundingClientRect: () => ({ width: 64, height: 64, left: 0, top: 0 }),
        ...props,
      };
      els.set(id, el);
      return el;
    };
    mkEl('s-twm', { value: '0.15' });
    mkEl('s-twdt', { value: '0.25' });
    mkEl('s-twq', { value: '0' });
    mkEl('twd-dyn', { checked: false });
    mkEl('sky-h', { value: '0.3' });
    mkEl('sky-cen', { checked: true });
    mkEl('flq-lat', { value: '0' });
    mkEl('flq-dis', { checked: false });
    mkEl('btn-pause', { textContent: 'Pausa' });
    mkEl('pl-proc', { value: 'hig' });
    mkEl('pl-node-row');
    mkEl('pl-walk-row');
    mkEl('s-plm', { value: '0.1' });
    mkEl('o-plm');
    mkEl('s-plth', { value: '0.3' });
    mkEl('o-plth');
    mkEl('hud');
    mkEl('warnings');
    mkEl('toast');

    globalThis.document = {
      hidden: false,
      getElementById: (id) => els.get(id) || null,
      querySelectorAll: () => [],
      querySelector: () => null,
      createElement: () => mkEl(`dyn-${Math.random()}`),
    };

    pairLab.plUI();
    assert.equal(els.get('pl-node-row').hidden, false, 'plUI(hig) must show #pl-node-row');
    assert.equal(els.get('pl-walk-row').hidden, true, 'plUI(hig) must hide #pl-walk-row');

    const twdMod = await import('../js/phases/twd-skyrme-floquet.js');
    const ptrMod = await import('../js/controls-pointer.js');
    const u3 = new Universe(8, 8, 8, 0.5, 0.1, 1);
    try {
      stateMod.setWasm(wasm);
      Object.assign(stateMod.S, {
        u: u3, W: 8, H: 8, D: 8, dim: 3, nc: 6, ncol: 1, scenario: 7,
        crashed: false, busy: false, labRunning: false, plBusy: false,
        paused: false, fps: 60, fpsAcc: 10, fpsFrames: 5, hist: [],
        sol: [], solCount: 0, solVersion: 0, twdCfg: null, skyCentered: false,
      });

      twdMod.twdConfigure();
      assert.deepEqual(stateMod.S.twdCfg, { m: 0.15, dt: 0.25, q: 0, dyn: false });
      assert.ok(u3.twd_norm() > 0.5, 'twdConfigure must inject normalized TWD packet');
      assert.equal(twdMod.phase10Click({ x: 4, y: 4, fx: 4, fy: 4 }), true);
      assert.equal(twdMod.phase10Analysis(true), true);
      assert.equal(stateMod.S.hist.length, 1);

      stateMod.S.scenario = 8;
      twdMod.skyInit(1);
      assert.equal(stateMod.S.skyCentered, true, 'skyInit must sync S.skyCentered from #sky-cen');

      stateMod.S.scenario = 9;
      twdMod.flqConfigure();
      assert.ok(u3.floquet_size() > 0, 'flqConfigure must initialize Floquet strip');
      assert.equal(twdMod.phase10Click({ x: 4, y: 4, fx: 4, fy: 4 }), true);

      // togglePause shared between #btn-pause and P keydown
      ptrMod.togglePause();
      assert.equal(stateMod.S.paused, true);
      assert.equal(stateMod.S.fps, 0);
      ptrMod.togglePause();
      assert.equal(stateMod.S.paused, false);
    } finally {
      u3.free();
    }

    // 5. Real js/app.js bootApp protocol branches (file:, load error, ok)
    const appMod = await import('../js/app.js');
    const bootCalls = [];
    const rFile = await appMod.bootApp({
      loc: { protocol: 'file:' },
      onBootError: (kind) => bootCalls.push(kind),
    });
    assert.equal(rFile, 'file');
    assert.deepEqual(bootCalls, ['file']);

    const rLoad = await appMod.bootApp({
      loc: { protocol: 'https:' },
      compileModule: async () => { throw new Error('network down'); },
      onBootError: (kind) => bootCalls.push(kind),
    });
    assert.equal(rLoad, 'load');
    assert.deepEqual(bootCalls, ['file', 'load']);

    let readyRan = false;
    const rOk = await appMod.bootApp({
      loc: { protocol: 'https:' },
      compileModule: async () => compiledMod,
      initWasm: async () => wasm,
      onBootError: () => { throw new Error('unexpected boot error'); },
      onFatal: () => { throw new Error('unexpected fatal error'); },
      onReady: () => { readyRan = true; },
    });
    assert.equal(rOk, 'ok');
    assert.equal(readyRan, true);

    // 6. Real behavioral execution of additional registered experiments (Exp 121 & Exp 125)
    const { registerExperiments } = await import('../js/experiments.js');
    const uExp = new Universe(8, 8, 1, 0.5, 0.1, 1);
    try {
      const exps = [];
      registerExperiments({
        S: stateMod.S,
        addExperiment: (e) => exps.push(e),
        runInWorker: async (method, args = [], opts = {}) => executeAllowedTask(uExp, wasm.memory, method, args, opts).out,
        yieldFrame: async () => {},
        sliderSet: () => {},
        scenarioUniverse: () => uExp,
        f32view: () => new Float32Array(0),
        f64view: () => new Float64Array(0),
      });
      const dummyCtx = { progress() {}, universe: () => uExp, run: async () => {} };
      for (const expId of [121, 125]) {
        const exp = exps.find((e) => e.id === expId);
        assert.ok(exp, `Experiment ${expId} must be registered`);
        const res = await exp.run(dummyCtx);
        assert.equal(res.id, expId);
        assert.ok(Array.isArray(res.rows) && res.rows.length > 0, `Experiment ${expId} must emit rows`);
        assert.ok(res.rows.every((row) => row.ok !== false), `Experiment ${expId} rows must pass: ${JSON.stringify(res.rows)}`);
      }
    } finally {
      uExp.free();
    }
  } finally {
    Object.assign(stateMod.S, prevS);
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
  }
});

test('Phase 26 (Papers 2026): WASM execution of Exps 141-143, allowlisted tasks, and FLRW expansion selector', { skip: SKIP_WASM }, async () => {
  const { ALLOWED_TASKS, executeAllowedTask } = await import('../js/worker-tasks.js');
  const { registerExperiments } = await import('../js/experiments.js');
  const { EXP_EN } = await import('../js/i18n.js');
  const mod = await import('../pkg/qca_spacetime_lab.js');
  const wasm = mod.initSync({ module: fs.readFileSync(WASM_PATH) });
  const { QuantumSpacetimeUniverse: Universe } = mod;

  for (const name of [
    'cosmo_qcd_de_and_liv_systematics',
    'via_b_multichain_rhat',
    'proper_time_superoscillation',
    'clock_interferometry_witness',
    'schwinger_theta_vacuum_study',
    'su2_4d_topological_mc',
  ]) {
    assert.ok(Object.hasOwn(ALLOWED_TASKS, name), `${name} must be in ALLOWED_TASKS`);
  }
  for (const id of [141, 142, 143]) {
    assert.ok(EXP_EN[id]?.title && EXP_EN[id]?.desc, `EXP_EN must include Exp ${id}`);
  }

  const u = new Universe(16, 16, 1, 0.5, 0.0, 1);
  try {
    // FLRW expansion selector in gravity.rs
    u.set_gravity(1, 5e-5);
    u.set_expansion_model(2);
    assert.equal(u.expansion_model(), 2);
    u.seed_uniform_background(0.4, 1e-4, 42);
    u.set_expansion(true, 10.0);
    u.step_n(10);
    assert.ok(u.scale_factor() > 1.0, 'QCD-DE expansion must advance scale factor');

    // Execute Exps 141, 142, 143 directly against real WASM SIMD engine
    const exps = [];
    registerExperiments({
      Universe,
      S: {},
      addExperiment: (e) => exps.push(e),
      runInWorker: async (method, args = [], opts = {}) => executeAllowedTask(u, wasm.memory, method, args, opts).out,
      yieldFrame: async () => {},
      sliderSet: () => {},
      scenarioUniverse: () => u,
      f32view: () => new Float32Array(0),
      f64view: () => new Float64Array(0),
    });
    const dummyCtx = { progress() {}, universe: () => u, run: async () => {} };
    for (const expId of [141, 142, 143]) {
      const exp = exps.find((e) => e.id === expId);
      assert.ok(exp, `Experiment ${expId} must be registered`);
      const res = await exp.run(dummyCtx);
      assert.equal(res.id, expId);
      assert.ok(Array.isArray(res.rows) && res.rows.length === 4, `Exp ${expId} must emit 4 rows`);
      assert.ok(res.rows.every((r) => r.ok === true), `Exp ${expId} failed rows: ${JSON.stringify(res.rows)}`);
      assert.ok(res.plot && Array.isArray(res.plot.series) && res.plot.series.length >= 2);
    }
  } finally {
    u.free();
  }
});

test('P0 audit regressions (round 4): step_n accounting, analog cancel, diagSeries clear, paused diagPending flush, fatal UI lock, applyLang HUD guard, CI & SECURITY parity', async () => {
  // 1. SECURITY.md CSP parity with index.html (img-src 'self' without data:) and CI workflow hardening
  const secMd = fs.readFileSync(path.join(ROOT, 'SECURITY.md'), 'utf8');
  assert.ok(secMd.includes("img-src 'self';"), 'SECURITY.md CSP must match index.html (img-src \'self\';)');
  assert.ok(!secMd.includes("img-src 'self' data:"), 'SECURITY.md must not permit data: in img-src');

  const ciYml = fs.readFileSync(path.join(ROOT, '.github', 'workflows', 'ci.yml'), 'utf8');
  const checkoutMatches = ciYml.match(/uses:\s*actions\/checkout@/g) || [];
  const persistFalseMatches = ciYml.match(/persist-credentials:\s*false/g) || [];
  assert.ok(checkoutMatches.length >= 4, 'ci.yml should have checkout steps');
  assert.equal(
    persistFalseMatches.length,
    checkoutMatches.length,
    `every actions/checkout step (${checkoutMatches.length}) must set persist-credentials: false (found ${persistFalseMatches.length})`,
  );
  assert.ok(
    ciYml.includes('^[0-9]+\\.[0-9]+\\.[0-9]+([.-][0-9A-Za-z]+)*$'),
    'ci.yml must validate extracted wasm-bindgen version against strict semver regex',
  );

  // 2. Real WASM step_n return value (when WASM artifact exists)
  if (fs.existsSync(WASM_PATH)) {
    const { mod } = await ensureWasmInit();
    const uWasm = new mod.QuantumSpacetimeUniverse(8, 8, 1, 0.5, 0.0, 1);
    try {
      assert.equal(uWasm.step_n(0), 0, 'WASM step_n(0) must return 0');
      assert.equal(uWasm.step_n(5), 5, 'WASM step_n(5) must return 5');
      assert.equal(uWasm.time_step(), 5);
    } finally {
      uWasm.free();
    }
  }

  // 3. stepChunked accounts for capped step_n return value and terminates safely on 0
  const { createExperimentHelpers } = await import('../js/experiments/helpers.js');
  const helpers = createExperimentHelpers({
    S: {},
    Universe: null,
    sliderSet() {},
    yieldFrame: async () => {},
  });
  let totalRan = 0;
  let chunkCalls = 0;
  await helpers.stepChunked({
    step_n(n) {
      chunkCalls++;
      const cap = Math.min(n, 3);
      totalRan += cap;
      return cap;
    },
  }, 10, 8);
  assert.equal(totalRan, 10, 'stepChunked must complete all 10 steps even when step_n is capped at 3');
  assert.equal(chunkCalls, 4, 'stepChunked should issue 4 calls (3+3+3+1) for total=10 capped at 3');

  let zeroCalls = 0;
  await helpers.stepChunked({
    step_n() { zeroCalls++; return 0; },
  }, 10, 5);
  assert.equal(zeroCalls, 1, 'stepChunked must break cleanly if step_n returns 0');

  // 4. DOM-backed tests for ctx.run, S.relaxLeft, clearAnalogTimer, diagSeries, paused diagPending, haltWithFatalError & applyLang
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;
  const prevImageData = globalThis.ImageData;
  try {
    globalThis.ImageData = class { constructor(data, w, h) { this.data = data; this.width = w; this.height = h; } };
    const { doc, makeEl, getEl } = createMockDocument({
      autoCreate: true,
      elementOpts: { width: 200, height: 100, ctxOpts: { charWidth: 7 } },
    });
    const expBtn = makeEl('btn-exp-p0r4', 'button');
    const langBtn = makeEl('btn-lang-en-p0r4', 'button');
    langBtn.dataset.lang = 'en';
    const asideCtrl = makeEl('btn-aside-p0r4', 'button');
    const hudEl = makeEl('hud', 'div');
    hudEl.dataset.i18n = 'hud_loading';
    hudEl.textContent = 'step 42 · norm 1.0000';
    const popTable = makeEl('pop-table', 'table');
    const popThead = makeEl('pop-thead', 'thead');
    const popTbody = makeEl('pop-tbody', 'tbody');
    popTable.querySelector = (sel) => (sel === 'thead' ? popThead : (sel === 'tbody' ? popTbody : null));
    const asideEl = {
      querySelectorAll: () => [asideCtrl],
    };
    doc.querySelector = (sel) => (sel === 'aside' ? asideEl : null);
    doc.querySelectorAll = (sel) => {
      if (sel === 'button[data-exp]') return [expBtn];
      if (sel === '#lang-seg button') return [langBtn];
      if (sel === '[data-i18n]') return [hudEl];
      return [];
    };
    globalThis.window = { devicePixelRatio: 1, location: { reload() {} } };
    globalThis.requestAnimationFrame = () => 1;
    globalThis.cancelAnimationFrame = () => {};
    globalThis.document = doc;

    const stateMod = await import('../js/state.js');
    const renderMod = await import('../js/render.js');
    const univMod = await import('../js/universe.js');
    const labUi = await import('../js/lab-ui.js');
    stateMod.refreshCanvasBindings();
    const prevS = { ...stateMod.S };
    const prevWasm = stateMod.getWasm();
    try {
      // 4a. clearAnalogTimer() must transition S.an.probeState from 'pending' -> 'failed' and clear #an-out
      const anOut = getEl('an-out');
      anOut.textContent = 'calculando la tasa paramétrica del fondo…';
      stateMod.S.an = { setup: 2, probeState: 'pending' };
      stateMod.S.anTimer = setTimeout(() => {}, 60000);
      stateMod.clearAnalogTimer();
      assert.equal(stateMod.S.anTimer, null);
      assert.equal(stateMod.S.an.probeState, 'failed', 'clearAnalogTimer must clear stuck pending probeState');
      assert.equal(anOut.textContent, '', 'clearAnalogTimer must clear stale computing text in #an-out');

      // 4b. scenarioPanels() and resetHistory() must clear S.diagSeries
      stateMod.S.diagSeries = { kind: 'cmb', title: 'test', t: [1], y: [2] };
      univMod.scenarioPanels(0);
      assert.equal(stateMod.S.diagSeries, null, 'scenarioPanels must clear S.diagSeries');
      stateMod.S.diagSeries = { kind: 'hosc', title: 'test', t: [1], w: [1], z: [1], g: [1] };
      stateMod.resetHistory();
      assert.equal(stateMod.S.diagSeries, null, 'resetHistory must clear S.diagSeries');

      // 4c. frame() decrements S.relaxLeft by actual step_n return value, and flushes paused diagPending cleanly
      const fakeMem = new ArrayBuffer(1024);
      stateMod.setWasm({ memory: { buffer: fakeMem } });
      let spectrumCalls = 0;
      let relaxCleared = false;
      const uFake = {
        time_step: () => 0,
        step_n: (n) => Math.min(n, 3),
        set_relaxation(v) { if (v === 0) relaxCleared = true; },
        render_rgba() {},
        get_image_ptr: () => 16,
        get_image_len: () => 16,
        width: () => 2,
        height: () => 2,
        depth: () => 1,
        dim: () => 2,
        channels: () => 4,
        scenario: () => 0,
        render_mode: () => 0,
        em_mode: () => 0,
        em_e: () => 0,
        em_q: () => 1,
        em_substeps: () => 1,
        em_compact: () => false,
        em_theta: () => 0,
        higgs_mode: () => 0,
        higgs_v: () => 0,
        higgs_lambda: () => 0,
        higgs_g: () => 0,
        higgs_gp: () => 0,
        higgs_q: () => 0,
        compute_power_spectrum() { spectrumCalls++; },
        spectrum_len: () => 0,
        analyze_solitons: () => 0,
        ipr: () => 1.0,
        total_norm: () => 1.0,
        max_density: () => 0.5,
        gauge_group: () => 1,
        gravity_mode: () => 0,
        gravity_gamma: () => 0,
        expansion_on: () => false,
        expansion_model: () => 0,
        capacity: () => 0,
        capacity_mode: () => 0,
        capacity_activity: () => 0,
        capacity_last_iterations: () => 0,
        neighbor_coupling: () => 0,
        e_max: () => 1,
        g: () => 0.1,
        effective_mass: () => 1,
        mass: () => 0.5,
        alpha: () => 0.5,
      };
      Object.assign(stateMod.S, {
        u: uFake, W: 2, H: 2, D: 1, dim: 2, nc: 4, ncol: 1, scenario: 0,
        paused: false, spf: 8, relaxLeft: 5, pointer: null, crashed: false,
        busy: false, labRunning: false, plBusy: false,
        frame: 0, lastDiagStep: 0, lastSpectrumStep: 0, lastAnalysedStep: 0,
        dirty: false, overlayDirty: false, diagDirty: false, spectrumDirty: false,
        diagPending: false, spectrumPending: false, autoSpec: null, an: null, diagSeries: null,
        memBuf: null, imageData: null, imgPtr: 0, imgW: 0, imgH: 0,
      });
      renderMod.frame(100);
      assert.equal(stateMod.S.relaxLeft, 2, 'S.relaxLeft (5) must decrement by actual ran=3, leaving 2 (not 0)');
      assert.equal(relaxCleared, false);
      renderMod.frame(116);
      assert.equal(stateMod.S.relaxLeft, 0);
      assert.equal(relaxCleared, true);

      // Paused markLiveDirty: shouldKeepLoopRunning stays true until frame 30 flushes diagnostics, then stops
      stateMod.S.paused = true;
      stateMod.S.frame = 0;
      stateMod.S.dirty = false;
      stateMod.S.overlayDirty = false;
      stateMod.S.diagDirty = false;
      stateMod.S.spectrumDirty = false;
      stateMod.S.diagPending = false;
      stateMod.S.spectrumPending = false;
      spectrumCalls = 0;
      stateMod.markLiveDirty();
      renderMod.frame(200); // frame 1: paints canvas (dirty=false), diagPending remains true
      assert.equal(stateMod.S.dirty, false);
      assert.equal(stateMod.S.diagPending, true);
      assert.equal(renderMod.shouldKeepLoopRunning(), true, 'paused loop must stay alive while diagPending is true');
      for (let f = 2; f <= 30; f++) {
        renderMod.frame(200 + f * 16);
      }
      assert.equal(stateMod.S.crashed, false, 'paused frame flush must not crash');
      assert.equal(spectrumCalls, 1, 'paused diagPending/spectrumPending must flush compute_power_spectrum at frame 30');
      assert.equal(stateMod.S.diagPending, false);
      assert.equal(stateMod.S.spectrumPending, false);
      assert.equal(renderMod.shouldKeepLoopRunning(), false, 'paused loop must return to idle after flushing diagPending');

      // 4d. ctx.run inside runExperiment accounts for capped step_n return value
      const prevExpLen = labUi.EXP.length;
      let ctxRunTotal = 0;
      let ctxRunCalls = 0;
      const origStepN = uFake.step_n;
      const origRaf = globalThis.requestAnimationFrame;
      try {
        globalThis.requestAnimationFrame = (cb) => { queueMicrotask(() => cb(performance.now())); return 1; };
        uFake.step_n = (k) => {
          ctxRunCalls++;
          const ran = Math.min(k, 3);
          ctxRunTotal += ran;
          return ran;
        };
        stateMod.S.u = uFake;
        stateMod.S.crashed = false;
        stateMod.S.busy = false;
        stateMod.S.labRunning = false;
        stateMod.S.plBusy = false;
        labUi.addExperiment({
          id: 9998,
          title: 'Capped step_n test',
          desc: 'test',
          async run(ctx) {
            await ctx.run(10, 8);
            return { id: 9998, rows: [{ label: 'steps', pred: '10', meas: String(ctxRunTotal), ok: ctxRunTotal === 10 }], note: '' };
          },
        });
        await labUi.runExperiment(9998);
        assert.equal(stateMod.S.crashed, false, 'runExperiment with capped step_n must complete cleanly');
        assert.equal(ctxRunTotal, 10, 'ctx.run(10, 8) must execute 10 real steps when step_n is capped at 3');
        assert.equal(ctxRunCalls, 4, 'ctx.run(10, 8) capped at 3 should issue 4 step_n calls (3+3+3+1)');
      } finally {
        uFake.step_n = origStepN;
        globalThis.requestAnimationFrame = origRaf;
        labUi.EXP.length = prevExpLen;
      }

      // 4e. haltWithFatalError locks interactive controls and applyLang does not overwrite #hud with hud_loading
      expBtn.disabled = false;
      langBtn.disabled = false;
      asideCtrl.disabled = false;
      stateMod.haltWithFatalError(new WebAssembly.RuntimeError('synthetic trap in frame'));
      assert.equal(stateMod.S.crashed, true);
      assert.equal(expBtn.disabled, true, 'haltWithFatalError must disable experiment buttons');
      assert.equal(langBtn.disabled, true, 'haltWithFatalError must disable #lang-seg buttons');
      assert.equal(asideCtrl.disabled, true, 'haltWithFatalError must disable aside controls');

      hudEl.textContent = 'step 42 · norm 1.0000';
      labUi.applyLang('en');
      assert.equal(hudEl.textContent, 'step 42 · norm 1.0000', 'applyLang must not overwrite #hud with hud_loading when crashed');
    } finally {
      stateMod.setWasm(prevWasm);
      Object.assign(stateMod.S, prevS);
    }
  } finally {
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
    globalThis.ImageData = prevImageData;
    const stateMod = await import('../js/state.js');
    stateMod.refreshCanvasBindings();
  }
});

test('P1 audit regressions (round 4): WASM view=2 exports, pinned Binaryen SHA-256, and build_wasm hardening', async () => {
  // 1. CI pins hash-verified Binaryen version_117 matching local wasm-pack
  const ciYml = fs.readFileSync(path.join(ROOT, '.github', 'workflows', 'ci.yml'), 'utf8');
  assert.ok(ciYml.includes('VER="version_117"'), 'ci.yml must pin Binaryen version_117');
  assert.ok(ciYml.includes('sha256sum -c -'), 'ci.yml must verify Binaryen tarball SHA-256');

  // 2. build_wasm.mjs hardening: XDG_CACHE_HOME, mkdtempSync, symlink check, renameWithRetry
  const bwSrc = fs.readFileSync(path.join(ROOT, 'scripts', 'build_wasm.mjs'), 'utf8');
  assert.ok(bwSrc.includes('XDG_CACHE_HOME'), 'build_wasm.mjs must honor XDG_CACHE_HOME');
  assert.ok(bwSrc.includes('mkdtempSync'), 'build_wasm.mjs must use mkdtempSync for temp wasm-opt output');
  assert.ok(bwSrc.includes('isSymbolicLink'), 'build_wasm.mjs must refuse symlink destinations');
  assert.ok(bwSrc.includes('renameWithRetry'), 'build_wasm.mjs must retry transient Windows rename errors');

  // 3. WASM exports e_eff_ptr, e_eff_len, reset_capacity_stats so 3D view=2 is functional from JS
  if (fs.existsSync(WASM_PATH)) {
    const { mod, wasm } = await ensureWasmInit();
    const u3 = new mod.QuantumSpacetimeUniverse(4, 4, 4, 0.5, 0.0, 1);
    try {
      assert.equal(typeof u3.e_eff_ptr, 'function');
      assert.equal(typeof u3.e_eff_len, 'function');
      assert.equal(typeof u3.reset_capacity_stats, 'function');
      u3.set_view(2, 0);
      u3.inject_energy_blob(2, 2, 2, 1.5, 2.0);
      u3.render_rgba();
      assert.equal(u3.e_eff_len(), 64);
      const eff = readF32View(wasm.memory.buffer, u3.e_eff_ptr(), u3.e_eff_len());
      assert.equal(eff.length, 64);
      assert.ok(eff.some((v) => v > 0), '3D view=2 render_rgba must populate positive e_eff values');
      u3.reset_capacity_stats();
    } finally {
      u3.free();
    }
  }
});

test('P2 audit regressions (round 4): string_breaking worker offload, qs dedup, Dirac3D HUD skips, wasm stream cancel & CI filters', async () => {
  const { ALLOWED_TASKS, executeAllowedTask } = await import('../js/worker-tasks.js');
  const { compileSharedWasmModule } = await import('../js/app.js');

  // 1. Pair Lab string_breaking tasks are allowlisted and execute cleanly on real WASM
  assert.equal(ALLOWED_TASKS.string_breaking_start.mode, 'stringStart');
  assert.equal(ALLOWED_TASKS.string_breaking_step.mode, 'stringStep');
  assert.equal(ALLOWED_TASKS.string_breaking_pairs.mode, 'typedArray');

  if (fs.existsSync(WASM_PATH)) {
    const { mod, wasm } = await ensureWasmInit();
    const u = new mod.QuantumSpacetimeUniverse(8, 8, 1, 0.5, 0.0, 1);
    try {
      const startRes = executeAllowedTask(u, wasm.memory, 'string_breaking_start', [32, 0.1, 0.3, 0.4, 10]);
      assert.ok(startRes.out instanceof Float64Array && startRes.out.length >= 4 && startRes.out[0] === 32);
      const stepRes = executeAllowedTask(u, wasm.memory, 'string_breaking_step', [4]);
      assert.ok(stepRes.out.out instanceof Float64Array && stepRes.out.out.length === 5);
      assert.ok(stepRes.out.profiles instanceof Float64Array && stepRes.out.profiles.length === 64);
      const pairsRes = executeAllowedTask(u, wasm.memory, 'string_breaking_pairs', []);
      assert.ok(pairsRes.out instanceof Float64Array && pairsRes.out.length >= 2 && Number.isFinite(pairsRes.out[0]));
    } finally {
      u.free();
    }
  }

  // 2. pair-lab.js deduplicates default qe in qs and routes p === 'str' through runInWorker
  const pairLabSrc = fs.readFileSync(path.join(ROOT, 'js', 'pair-lab.js'), 'utf8');
  assert.ok(pairLabSrc.includes("qs.some((v) => Math.abs(v - qe)"), 'pair-lab.js must deduplicate qe in Schwinger qs');
  assert.ok(pairLabSrc.includes("runInWorker('string_breaking_start'"), 'pair-lab.js must offload string_breaking_start');
  assert.ok(pairLabSrc.includes("runInWorker('string_breaking_step'"), 'pair-lab.js must offload string_breaking_step');
  assert.ok(pairLabSrc.includes("runInWorker('string_breaking_pairs'"), 'pair-lab.js must offload string_breaking_pairs');

  // 3. app.js compileSharedWasmModule cancels resp.body after compileStreaming succeeds
  const prevFetch = globalThis.fetch;
  const prevCompileStreaming = WebAssembly.compileStreaming;
  let cancelCalls = 0;
  const fakeMod = { __fakeModule: true };
  try {
    globalThis.fetch = async () => ({
      ok: true,
      status: 200,
      clone() { return { __cloned: true }; },
      body: { cancel() { cancelCalls++; return Promise.resolve(); } },
      arrayBuffer: async () => new ArrayBuffer(0),
    });
    WebAssembly.compileStreaming = async () => fakeMod;
    const modOut = await compileSharedWasmModule();
    assert.equal(modOut, fakeMod);
    assert.equal(cancelCalls, 1, 'compileSharedWasmModule must cancel unconsumed resp.body stream on streaming success');
  } finally {
    globalThis.fetch = prevFetch;
    WebAssembly.compileStreaming = prevCompileStreaming;
  }

  // 4. hud.js and spinor-kaplan.js skip empty buffer_read sweeps on Dirac 3D and Weyl
  const stateMod = await import('../js/state.js');
  const hudMod = await import('../js/hud.js');
  const skMod = await import('../js/phases/spinor-kaplan.js');
  const prevDoc = globalThis.document;
  const prevS = { ...stateMod.S };
  const hudEl = { textContent: '' };
  let normCalls = 0;
  let comCalls = 0;
  let dspinCalls = 0;
  let iprCalls = 0;
  try {
    globalThis.document = {
      getElementById(id) { return id === 'hud' ? hudEl : null; },
      querySelector() { return null; },
      querySelectorAll() { return []; },
    };
    const fakeU = {
      time_step: () => 5,
      mass: () => 0.25,
      g: () => 0,
      e_max: () => 1,
      capacity: () => 0,
      higgs_mode: () => 0,
      total_norm: () => { normCalls++; return 0; },
      max_density: () => 0,
      capacity_activity: () => 0,
      effective_mass: () => 0,
      ipr: () => { iprCalls++; return 0; },
      center_of_mass: () => { comCalls++; return 0; },
      dirac_spin: () => { dspinCalls++; return 0; },
      gauge_group: () => 1,
      dirac_order_fixed: () => false,
      spinor_norm: () => 1,
      spinor_spin: () => 0,
      part_centroid: () => 4,
      em_mode: () => 0,
      gravity_mode: () => 0,
      has_ext_gravity: () => false,
      dirac_mass_kind: () => 0,
      weyl_variant: () => 0,
      weyl_kz: () => 0,
      autocorrelation_length: () => 0,
      weyl_nodes_count: () => 2,
      weyl_chirality: () => 0,
      weyl_is_dirac: () => false,
      weyl_norm: () => 1,
      last_message: () => '',
    };
    stateMod.S.u = fakeU;
    stateMod.S.scenario = 2;
    stateMod.S.dim = 3;
    stateMod.S.W = 8;
    stateMod.S.H = 8;
    stateMod.S.D = 8;
    stateMod.S.hist = [];
    stateMod.S.lastHudText = '';
    hudMod.updateHUD();
    assert.equal(normCalls, 0, 'Dirac 3D HUD must not call total_norm()');
    assert.equal(comCalls, 0, 'Dirac 3D HUD must not call center_of_mass()');
    assert.equal(dspinCalls, 0, 'Dirac 3D HUD must not call dirac_spin()');
    assert.equal(iprCalls, 0, 'Dirac 3D HUD must not call ipr()');

    stateMod.S.scenario = 3;
    stateMod.S.hist = [];
    stateMod.S.lastHudText = '';
    hudMod.updateHUD();
    assert.equal(normCalls, 0, 'Weyl HUD must not call total_norm()');
    assert.equal(iprCalls, 0, 'Weyl HUD must not call ipr()');

    stateMod.S.scenario = 8;
    skMod.phase7Analysis(true);
    assert.equal(iprCalls, 0, 'Autonomous scenarios (sc >= 4) must not call ipr() in phase7Analysis');
  } finally {
    Object.assign(stateMod.S, prevS);
    globalThis.document = prevDoc;
  }

  // 5. ci.yml excludes src/tests/ and src/bin/qsu_cli/ from python/pages and unifies fast suite with phase26
  const ciYml = fs.readFileSync(path.join(ROOT, '.github', 'workflows', 'ci.yml'), 'utf8');
  assert.ok(ciYml.includes('!/^src\\/(tests|bin\\/qsu_cli)\\//'), 'ci.yml must exclude src/tests/ and src/bin/qsu_cli/ from Python/Pages jobs');
  assert.ok(ciYml.includes('tests::phase26 --nocapture'), 'ci.yml unified fast suite must include tests::phase26');
  const fastMatches = ciYml.match(/cargo test --release --locked --lib --/g) || [];
  assert.equal(fastMatches.length, 1, 'ci.yml should invoke unified fast Rust suite in a single cargo test command');
});

test('P3 audit regressions (round 4): JS state lifecycle helpers, open-quantum-mps readability, test_helpers & CI coverage', async () => {
  const stateMod = await import('../js/state.js');
  const { doc, makeEl } = createMockDocument({ autoCreate: true });
  await withRestoredGlobals({ document: doc, window: { devicePixelRatio: 1 } }, async () => {
    await withRestoredState(stateMod, () => {
      // 1. resetRenderViewCache resets typed-array cache handles cleanly
      stateMod.S.memBuf = new ArrayBuffer(16);
      stateMod.S.imageData = { width: 4, height: 4 };
      stateMod.S.imgPtr = 64;
      stateMod.S.imgW = 4;
      stateMod.S.imgH = 4;
      stateMod.resetRenderViewCache();
      assert.equal(stateMod.S.memBuf, null);
      assert.equal(stateMod.S.imageData, null);
      assert.equal(stateMod.S.imgPtr, 0);
      assert.equal(stateMod.S.imgW, 0);
      assert.equal(stateMod.S.imgH, 0);

      // 2. resetScenarioSubstate clears transient fields, respects keepAnalog, and clears configs only when requested
      const analogRef = { setup: 2, probeState: 'ready' };
      const smCfgRef = { gens: 3 };
      stateMod.S.an = analogRef;
      stateMod.S.smCfg = smCfgRef;
      stateMod.S.wallX = 12;
      stateMod.S.vort = [{ x: 1, y: 2 }];
      stateMod.S.diagSeries = { kind: 'cmb', t: [0], y: [1] };
      stateMod.resetScenarioSubstate({ keepAnalog: true, clearConfigs: false });
      assert.equal(stateMod.S.an, analogRef, 'keepAnalog=true must preserve S.an');
      assert.equal(stateMod.S.smCfg, smCfgRef, 'clearConfigs=false must preserve S.smCfg');
      assert.equal(stateMod.S.wallX, null);
      assert.deepEqual(stateMod.S.vort, []);
      assert.equal(stateMod.S.diagSeries, null);

      stateMod.resetScenarioSubstate({ keepAnalog: false, clearConfigs: true });
      assert.equal(stateMod.S.an, null, 'keepAnalog=false must clear S.an');
      assert.equal(stateMod.S.smCfg, null, 'clearConfigs=true must clear S.smCfg');

      // 3. test_helpers mock element classList / attributes / listeners behave deterministically
      const el = makeEl('p3-btn', 'button');
      el.classList.add('active');
      assert.equal(el.classList.contains('active'), true);
      el.classList.toggle('active');
      assert.equal(el.classList.contains('active'), false);
      el.setAttribute('aria-pressed', 'true');
      assert.equal(el.getAttribute('aria-pressed'), 'true');
    });
  });

  // 4. open-quantum-mps.js no longer contains hyper-compact >400-char lines
  const oqLines = fs.readFileSync(path.join(ROOT, 'js', 'experiments', 'open-quantum-mps.js'), 'utf8').split(/\r?\n/);
  const maxLen = Math.max(...oqLines.map((l) => l.length));
  assert.ok(maxLen <= 200, `Expected readable lines (<= 200 chars) in open-quantum-mps.js, found ${maxLen}`);

  // 5. CI workflow runs Python unit tests, syntax-checks test_helpers.mjs, and smoke-tests CLI artifact generation in TMPDIR
  const ciYml = fs.readFileSync(path.join(ROOT, '.github', 'workflows', 'ci.yml'), 'utf8');
  assert.ok(ciYml.includes('python -O scripts/test_scripts.py'), 'ci.yml must run scripts/test_scripts.py under -O');
  assert.ok(ciYml.includes('scripts/test_helpers.mjs'), 'ci.yml must syntax-check and watch scripts/test_helpers.mjs');
  assert.ok(ciYml.includes('via-a-yee4') && ciYml.includes('via_a_coupled_yee4.json'), 'ci.yml must smoke-test CLI JSON artifact generation in TMPDIR');
});

test('Ola 1 P0/P1 WASM regressions: Pair Lab string_breaking keepBuffers, Exp 82 SM 128x128x4, Exp 101 2D/3D, Exp 104 Rd<=28 & copy_em_from', async () => {
  const { ALLOWED_TASKS } = await import('../js/worker-tasks.js');
  const { createWorkerClient } = await import('../js/worker-client.js');

  // 1. Stateful string_breaking tasks preserve buffers until string_breaking_pairs / reset_lab_buffers
  assert.equal(ALLOWED_TASKS.string_breaking_start.keepBuffers, true);
  assert.equal(ALLOWED_TASKS.string_breaking_step.keepBuffers, true);
  assert.ok(!ALLOWED_TASKS.string_breaking_pairs.keepBuffers);
  assert.equal(ALLOWED_TASKS.reset_lab_buffers.mode, 'void');

  if (!fs.existsSync(WASM_PATH)) return;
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
    const stateMod = await import('../js/state.js');
    const univMod = await import('../js/universe.js');
    const { doc } = createMockDocument();
    await withRestoredGlobals({ document: doc }, async () => {
      await withRestoredState(stateMod, async () => {
        try {
          assert.throws(
            () => univMod.scenarioUniverse('3d-48', 6, { strict: true }),
            /65 536|escenario 6/i,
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

test('Ola 2 P1 regressions: UI state/crash guards, non-cubic 3D guards, capacity_pass DoS cap, gaussian_open & bosons message hygiene', async () => {
  const stateMod = await import('../js/state.js');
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

  if (!fs.existsSync(WASM_PATH)) return;
  const { mod, wasm } = await ensureWasmInit();

  // 3. P1-8: applyScenario rejection (e.g. Vortex 2D on 3D grid) keeps S.scenario & #scenario synchronized with S.u.scenario()
  {
    const univMod = await import('../js/universe.js');
    const phasesMod = await import('../js/phases.js');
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

test('Ola 3 P1/P2 CI, build_wasm, ResizeObserver & drawDiag/WASM perf regressions', async () => {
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
  const { drawHistogram } = await import('../js/plots.js');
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
  const stateMod = await import('../js/state.js');
  const renderMod = await import('../js/render.js');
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

  // 5. §4.5/§4.6/§4.9 WASM smoke check: total_momentum 1D FFT, Dirac nc=2 colour & Skyrme batched step_n
  if (!fs.existsSync(WASM_PATH)) return;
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

test('Ola 4 P3 architecture, JS dedup, test_helpers isolation & stateless WASM batch exports', async () => {
  // 1. P3-3: js/controls.js has only a single #lab > details toggle listener
  const controlsSrc = fs.readFileSync(path.join(ROOT, 'js', 'controls.js'), 'utf8');
  const toggleMatches = controlsSrc.match(/addEventListener\('toggle'/g) || [];
  assert.equal(toggleMatches.length, 1, `expected 1 consolidated toggle listener in controls.js, found ${toggleMatches.length}`);

  // 2. P3-3: colourOptions preserves user selection across repeated calls when valid
  const univMod = await import('../js/universe.js');
  const stateMod = await import('../js/state.js');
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
  if (!fs.existsSync(WASM_PATH)) return;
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

test('Audit Wave 1 (P0): build_wasm PATH precedence/flag allowlist & WASM cap_last_iters reset', async () => {
  const { selectBestWasmOptCandidate, validateWasmOptFlags } = await import('../scripts/build_wasm.mjs');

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
  if (!fs.existsSync(WASM_PATH)) return;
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

test('Audit Wave 2 (P1): Higgs/EM sync (A-10), Worker keepBuffers (A-11), hasOwn (A-12), ResizeObserver & syncControls (M-14)', async () => {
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
  const { hasOwn } = await import('../js/utils.js');
  assert.equal(hasOwn({ a: 1 }, 'a'), true);
  assert.equal(hasOwn({ a: 1 }, 'toString'), false);
  assert.equal(hasOwn(null, 'a'), false);
  assert.equal(hasOwn(undefined, 'a'), false);

  // 2. A-11: Worker idle timer is suppressed while keepBuffers:true is live and background probes are rejected
  const { createWorkerClient } = await import('../js/worker-client.js');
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
  const plotsMod = await import('../js/plots.js');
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
  const stateMod = await import('../js/state.js');
  const univMod = await import('../js/universe.js');
  const prevS2 = { ...stateMod.S };
  try {
    globalThis.document = domDoc;
    globalThis.window = { devicePixelRatio: 1 };

    if (fs.existsSync(WASM_PATH)) {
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

test('Audit Wave 3 (P2): HUD memoization (A-13), free batch_* routing & vortex ptr/len (M-12), startup/DOM/Exp88 (M-15)', async () => {
  // 1. M-12: worker-tasks routes all 16 stateless batch_* tasks to freeExports without touching Universe `u`
  const { ALLOWED_TASKS, executeAllowedTask } = await import('../js/worker-tasks.js');
  const freeSpecs = Object.entries(ALLOWED_TASKS).filter(([, spec]) => Boolean(spec.freeFn));
  assert.equal(freeSpecs.length, 16, `Expected 16 stateless freeFn tasks, found ${freeSpecs.length}`);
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
  const { compileSharedWasmModule } = await import('../js/app.js');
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
  const stateMod = await import('../js/state.js');
  const hudMod = await import('../js/hud.js');
  const labUi = await import('../js/lab-ui.js');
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
    if (fs.existsSync(WASM_PATH)) {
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
  const i18nMod = await import('../js/i18n.js');
  const renderMod = await import('../js/render.js');
  const stateMod = await import('../js/state.js');
  const analogMod = await import('../js/phases/analog.js');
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
  assert.match(higgsWallsSrc, /if \(typeof readHiggsVortices === 'function'\) return readHiggsVortices\(u\)/, 'B-11: higgs-walls must delegate to readHiggsVortices');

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

test('Audit 2026 Wave 1 (P0): null empty WASM ptrs, soft-OOM fallback, self-alias FFI guards & Exp 94 finally', async () => {
  const { patchWasmSelfAliasGuards } = await import('./build_wasm.mjs');
  const stateMod = await import('../js/state.js');
  const universeMod = await import('../js/universe.js');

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
    const { registerSmPairs } = await import('../js/experiments/sm-pairs.js');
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
  if (!SKIP_WASM) {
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

test('Audit 2026 Wave 2 (P1): TWD advisory dt>0.5 continuation and setBusy higgsUI reset', async () => {
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevImageData = globalThis.ImageData;
  const { doc: mockDoc, getEl } = createMockDocument({ autoCreate: true });
  globalThis.document = mockDoc;
  globalThis.window = { devicePixelRatio: 1, location: { search: '' } };
  globalThis.ImageData = class MockImageData {
    constructor(data, width, height) { this.data = data; this.width = width; this.height = height; }
  };

  const stateMod = await import('../js/state.js');
  const twdMod = await import('../js/phases/twd-skyrme-floquet.js');
  const uniMod = await import('../js/universe.js');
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
  if (!SKIP_WASM) {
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
  const { validateWasmOptFlags } = await import('../scripts/build_wasm.mjs');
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
  const { createWorkerClient } = await import('../js/worker-client.js');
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
  const { sinFitDrift, peakFreq } = await import('../js/utils.js');
  const { resonantShells } = await import('../js/pair-lab.js');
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
  const stateMod = await import('../js/state.js');
  const hudMod = await import('../js/hud.js');
  const uniMod = await import('../js/universe.js');
  const renderMod = await import('../js/render.js');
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

test('Audit 2026 Wave 4 (P3): WASM_MSG_EN 100% parity, lockUiAfterCrash, resetUiCaches, slider steps & WASM budget', async () => {
  // 1. LOW-01: automated parity between EVERY Rust set_message / init_msg / check_mode_budget literal and translateWasmMessage('en')
  const { setLangState, translateWasmMessage } = await import('../js/i18n.js');
  const prevLang = setLangState('en');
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
    setLangState(prevLang === 'en' ? 'es' : prevLang);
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
  const stateMod = await import('../js/state.js');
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
  const { MAX_WASM_BUDGET_BYTES } = await import('../scripts/build_wasm.mjs');
  assert.ok(Number.isInteger(MAX_WASM_BUDGET_BYTES) && MAX_WASM_BUDGET_BYTES > 0);
  if (!SKIP_WASM && fs.existsSync(WASM_PATH)) {
    const wasmSize = fs.statSync(WASM_PATH).size;
    assert.ok(
      wasmSize <= MAX_WASM_BUDGET_BYTES,
      `WASM binary (${wasmSize} B) exceeds MAX_WASM_BUDGET_BYTES (${MAX_WASM_BUDGET_BYTES} B)`,
    );
  }
});
