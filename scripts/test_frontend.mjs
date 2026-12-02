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
import { fileURLToPath } from 'node:url';

import { fmt, peakFreq, quadFit, linFit } from '../js/utils.js';
import { readF32View, readF64View, readF64Slice } from '../js/wasm-mem.js';
import { ALLOWED_TASKS, executeAllowedTask } from '../js/worker-tasks.js';
import { setLangState } from '../js/i18n.js';
import { drawPlot } from '../js/plots.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const WASM_PATH = path.join(ROOT, 'pkg', 'qca_spacetime_lab_bg.wasm');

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

test('plots.drawPlot uses DPR scaling, clipping, constant high-magnitude range, and ImageData heatmap', () => {
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  try {
    globalThis.window = { devicePixelRatio: 2 };
    setLangState('en');

    const ops = [];
    const makeCtx = () => ({
      lineWidth: 1,
      strokeStyle: '',
      fillStyle: '',
      font: '',
      imageSmoothingEnabled: true,
      clearRect: (...a) => ops.push(['clearRect', ...a]),
      strokeRect: (...a) => ops.push(['strokeRect', ...a]),
      fillRect: (...a) => ops.push(['fillRect', ...a]),
      fillText: (...a) => ops.push(['fillText', ...a]),
      beginPath: () => ops.push(['beginPath']),
      rect: (...a) => ops.push(['rect', ...a]),
      clip: () => ops.push(['clip']),
      save: () => ops.push(['save']),
      restore: () => ops.push(['restore']),
      moveTo: () => {},
      lineTo: () => {},
      stroke: () => {},
      setLineDash: () => {},
      measureText: (s) => ({ width: String(s).length * 6 }),
      createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
      putImageData: (img, x, y) => ops.push(['putImageData', img.width, img.height, x, y]),
      drawImage: (_img, x, y, w, h) => ops.push(['drawImage', x, y, w, h]),
    });

    const offCtx = makeCtx();
    globalThis.document = {
      createElement: (tag) => {
        assert.equal(tag, 'canvas');
        return { width: 0, height: 0, getContext: () => offCtx };
      },
    };

    const canvas = {
      width: 0,
      height: 0,
      getBoundingClientRect: () => ({ width: 320, height: 180 }),
      getContext: () => mainCtx,
    };

    // 1. Constant 1e17 series + clipping + DPR=2
    let mainCtx = makeCtx();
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
    mainCtx = makeCtx();
    drawPlot(canvas, {
      xlabel: 'q',
      ylabel: 'p',
      heatmap: { n: 4, lim: 3.0, wmin: -0.25, data: Float64Array.from({ length: 16 }, (_, i) => (i - 8) * 0.05) },
    });
    assert.ok(ops.some((o) => o[0] === 'putImageData' && o[1] === 4 && o[2] === 4), 'heatmap should write ImageData');
    assert.ok(ops.some((o) => o[0] === 'drawImage'), 'heatmap should blit via drawImage');
    assert.equal(ops.filter((o) => o[0] === 'fillRect').length, 0, 'ImageData heatmap should emit 0 fillRect calls');
    assert.ok(ops.some((o) => o[0] === 'fillText' && String(o[1]).includes('min ')), 'EN localization expected');
  } finally {
    globalThis.window = prevWindow;
    globalThis.document = prevDocument;
  }
});

test('WASM SIMD128 runtime smoke & physics/render/memory regression test', { skip: !fs.existsSync(WASM_PATH) }, async () => {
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
  } finally {
    ug.free();
  }
});

test('ES module graph across js/ and js/experiments/ is strictly acyclic and links cleanly', async () => {
  const jsDir = path.join(ROOT, 'js');
  const expDir = path.join(jsDir, 'experiments');
  const files = [
    ...fs.readdirSync(jsDir).filter((f) => f.endsWith('.js')).map((f) => `js/${f}`),
    ...fs.readdirSync(expDir).filter((f) => f.endsWith('.js')).map((f) => `js/experiments/${f}`),
  ];
  assert.ok(files.length >= 24, `Expected modularized ES files, found ${files.length}`);

  const graph = new Map();
  const importRe = /import\s+[\s\S]*?\s+from\s+['"]([^'"]+)['"]/g;
  for (const f of files) {
    const txt = fs.readFileSync(path.join(ROOT, f), 'utf8');
    const deps = [];
    for (const m of txt.matchAll(importRe)) {
      const spec = m[1];
      if (spec.startsWith('./') || spec.startsWith('../js/')) {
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

test('registerExperiments registers all 140 experiments in canonical order across 9 submodules', async () => {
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
  assert.equal(exps.length, 140, `Expected 140 experiments, got ${exps.length}`);
  const ids = exps.map((e) => e.id);
  assert.equal(new Set(ids).size, 140, 'Experiment IDs must be unique');
  assert.equal(ids[0], 1);
  assert.equal(ids[ids.length - 1], 140);
  for (const e of exps) {
    assert.equal(typeof e.title, 'string');
    assert.equal(typeof e.desc, 'string');
    assert.equal(typeof e.run, 'function');
  }
});
