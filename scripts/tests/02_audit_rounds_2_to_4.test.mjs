// Modular frontend test suite (02_audit_rounds_2_to_4.test.mjs)

import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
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

test('P0 audit regressions (round 2): drawHistogram large-N no stack overflow, Exp 10 no Infinity PASS, build_wasm CLI', async () => {
  const { drawHistogram } = await import('../../js/plots.js');
  const { registerSolitonsGravity } = await import('../../js/experiments/solitons-gravity.js');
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
  const { solveN, besselK0, ewaldGreen3, CancelledError } = await import('../../js/utils.js');
  const { createWorkerClient } = await import('../../js/worker-client.js');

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

    const stateMod = await import('../../js/state.js');
    const univMod = await import('../../js/universe.js');
    const controlsMod = await import('../../js/controls.js');
    const labUi = await import('../../js/lab-ui.js');
    const analogMod = await import('../../js/phases/analog.js');
    const spinorMod = await import('../../js/phases/spinor-kaplan.js');
    const smMod = await import('../../js/phases/sm-flavour.js');
    stateMod.refreshCanvasBindings();
    const prevS = { ...stateMod.S };
    const prevLang = getLang();
    setLangState('es');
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
    const stateMod = await import('../../js/state.js');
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

test('P2 audit regressions (round 2): on-demand rAF loop, worker argMulPtr/bigint tasks, and deterministic Exp 109', async (t) => {
  if (!hasWasmOrFail(t)) return;
  const { ALLOWED_TASKS, executeAllowedTask } = await import('../../js/worker-tasks.js');
  const mod = await import('../../pkg/qca_spacetime_lab.js');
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

    const stateMod = await import('../../js/state.js');
    const renderMod = await import('../../js/render.js');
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
    const stateMod = await import('../../js/state.js');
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
  const { I18N_TITLE_EN } = await import('../../js/i18n.js');
  const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  const titleKeys = [...html.matchAll(/data-i18n-title="([^"]+)"/g)].map((m) => m[1]);
  assert.ok(titleKeys.length >= 1, 'index.html must expose at least one data-i18n-title attribute');
  for (const k of titleKeys) {
    assert.ok(Object.hasOwn(I18N_TITLE_EN, k), `Missing I18N_TITLE_EN entry for ${k}`);
  }

  // Verify LRU eviction on S.lastExpResults via cacheExperimentResult
  const stateMod = await import('../../js/state.js');
  const labUiMod = await import('../../js/lab-ui.js');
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
  const { createWorkerClient } = await import('../../js/worker-client.js');
  const { CancelledError } = await import('../../js/utils.js');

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

    const stateMod = await import('../../js/state.js');
    const renderMod = await import('../../js/render.js');
    const controlsMod = await import('../../js/controls.js');
    const universeMod = await import('../../js/universe.js');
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
    const stateMod = await import('../../js/state.js');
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
    const { nextFrame } = await import('../../js/utils.js');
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
  const { safeDpr, pushCapped, leapOmega, sinFit, sinFitDrift, minImage, forgacsF } = await import('../../js/utils.js');
  const { setLangState, getLang, translateWasmMessage } = await import('../../js/i18n.js');
  const { createWorkerClient } = await import('../../js/worker-client.js');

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

test('P3 audit regressions (round 3): worker.js protocol, prefixPtr/setup, pair-lab, twd-skyrme-floquet, app boot, controls-pointer & real experiments', async (t) => {
  if (!hasWasmOrFail(t)) return;
  const pkgMod = await import('../../pkg/qca_spacetime_lab.js');
  const wasmBytes = fs.readFileSync(WASM_PATH);
  const wasm = pkgMod.initSync({ module: wasmBytes });
  const Universe = pkgMod.QuantumSpacetimeUniverse;
  const compiledMod = await WebAssembly.compile(wasmBytes);

  // 1. Real js/worker.js protocol execution in a fresh cold Node subprocess (zero prior initSync cache):
  //    genuinely exercises init({ module_or_path: compiledMod }), stateless freeFn, stateful ensureLabU()
  //    + opts.setup + labU.reset_lab_buffers() in finally, and non-allowlisted method rejection (ARCH-01).
  {
    const workerUrl = pathToFileURL(path.join(ROOT, 'js', 'worker.js')).href;
    const childScript = `
      import assert from 'node:assert/strict';
      import fs from 'node:fs';
      const wasmBytes = fs.readFileSync(${JSON.stringify(WASM_PATH)});
      const compiledMod = await WebAssembly.compile(wasmBytes);
      const listeners = [];
      const posted = [];
      globalThis.self = {
        addEventListener(type, fn) { if (type === 'message') listeners.push(fn); },
        postMessage(msg) { posted.push(msg); },
      };
      await import(${JSON.stringify(workerUrl)});
      assert.equal(listeners.length, 1, 'worker.js must register a single message listener');
      const dispatch = (data) => listeners[0]({ data });
      dispatch({ type: 'init', module: compiledMod });
      const waitMsg = (id) => new Promise((resolve, reject) => {
        const deadline = Date.now() + 10000;
        const poll = () => {
          const hit = posted.find((m) => m && m.id === id);
          if (hit) return resolve(hit);
          if (Date.now() > deadline) return reject(new Error('Timeout waiting for worker message id=' + id));
          setTimeout(poll, 5);
        };
        poll();
      });
      // (a) Stateless freeFn task (does not touch labU; preservedBuffers must be true)
      dispatch({ id: 101, method: 'parametric_resonance', args: [1.4, -0.01, 0.5, 1, 128, 0] });
      const freeMsg = await waitMsg(101);
      assert.equal(freeMsg.ok, true, 'worker.js freeFn task failed: ' + freeMsg.error);
      assert.equal(freeMsg.preservedBuffers, true, 'stateless freeFn must report preservedBuffers=true');
      assert.ok(freeMsg.result instanceof Float64Array && freeMsg.result.length === 5);
      assert.ok(Array.from(freeMsg.result).every((v) => Number.isFinite(v)));
      // (b) Stateful Universe method (constructs labU lazily and clears buffers in finally)
      dispatch({ id: 102, method: 'spin2_emergent_gravity_check', args: [] });
      const okMsg = await waitMsg(102);
      assert.equal(okMsg.ok, true, 'worker.js stateful task failed: ' + okMsg.error);
      assert.equal(okMsg.preservedBuffers, false, 'non-keepBuffers Universe task must report preservedBuffers=false');
      assert.ok(okMsg.result instanceof Float64Array && okMsg.result.length >= 7);
      assert.ok(Array.from(okMsg.result).every((v) => Number.isFinite(v)));
      // (c) Stateful task with opts.setup: exercises ensureLabU() + opts.setup + reset_lab_buffers()
      dispatch({ id: 103, method: 'bdg_power_rate', args: [20], opts: { setup: [['acoustic_strip_init', [64, 4, -0.05, -0.4, 8, 0.5]]] } });
      const stMsg = await waitMsg(103);
      assert.equal(stMsg.ok, true, 'worker.js setup task failed: ' + stMsg.error);
      assert.equal(stMsg.preservedBuffers, false, 'non-keepBuffers setup task must report preservedBuffers=false');
      assert.equal(typeof stMsg.result, 'number');
      assert.ok(Number.isFinite(stMsg.result));
      // (d) Disallowed method rejection
      dispatch({ id: 104, method: 'clear', args: [] });
      const badMsg = await waitMsg(104);
      assert.equal(badMsg.ok, false, 'worker.js must reject non-allowlisted method');
      assert.match(badMsg.error, /Disallowed worker task/);
    `;
    const proc = spawnSync(process.execPath, ['--input-type=module', '-e', childScript], {
      cwd: ROOT,
      encoding: 'utf8',
      timeout: 20000,
    });
    assert.equal(proc.status, 0, `Isolated worker.js protocol test failed (status=${proc.status}):\n${proc.stderr || proc.stdout}`);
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
  const pairLab = await import('../../js/pair-lab.js');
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
  const stateMod = await import('../../js/state.js');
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

    const twdMod = await import('../../js/phases/twd-skyrme-floquet.js');
    const ptrMod = await import('../../js/controls-pointer.js');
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
    const appMod = await import('../../js/app.js');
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
    const { registerExperiments } = await import('../../js/experiments.js');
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

test('Phase 26 (Papers 2026): WASM execution of Exps 141-143, allowlisted tasks, and FLRW expansion selector', async (t) => {
  if (!hasWasmOrFail(t)) return;
  const { ALLOWED_TASKS, executeAllowedTask } = await import('../../js/worker-tasks.js');
  const { registerExperiments } = await import('../../js/experiments.js');
  const { EXP_EN } = await import('../../js/i18n.js');
  const mod = await import('../../pkg/qca_spacetime_lab.js');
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

test('P0 audit regressions (round 4): step_n accounting, analog cancel, diagSeries clear, paused diagPending flush, fatal UI lock, applyLang HUD guard, CI & SECURITY parity', async (t) => {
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
  if (hasWasmOrFail(t)) {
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
  const { createExperimentHelpers } = await import('../../js/experiments/helpers.js');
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

    const stateMod = await import('../../js/state.js');
    const renderMod = await import('../../js/render.js');
    const univMod = await import('../../js/universe.js');
    const labUi = await import('../../js/lab-ui.js');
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
      const prevLang4e = getLang();
      try {
        labUi.applyLang('en');
        assert.equal(hudEl.textContent, 'step 42 · norm 1.0000', 'applyLang must not overwrite #hud with hud_loading when crashed');
      } finally {
        setLangState(prevLang4e);
      }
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
    const stateMod = await import('../../js/state.js');
    stateMod.refreshCanvasBindings();
  }
});

test('P1 audit regressions (round 4): WASM view=2 exports, pinned Binaryen SHA-256, and build_wasm hardening', async (t) => {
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
  if (hasWasmOrFail(t)) {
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

test('P2 audit regressions (round 4): string_breaking worker offload, qs dedup, Dirac3D HUD skips, wasm stream cancel & CI filters', async (t) => {
  const { ALLOWED_TASKS, executeAllowedTask } = await import('../../js/worker-tasks.js');
  const { compileSharedWasmModule } = await import('../../js/app.js');

  // 1. Pair Lab string_breaking tasks are allowlisted and execute cleanly on real WASM
  assert.equal(ALLOWED_TASKS.string_breaking_start.mode, 'stringStart');
  assert.equal(ALLOWED_TASKS.string_breaking_step.mode, 'stringStep');
  assert.equal(ALLOWED_TASKS.string_breaking_pairs.mode, 'typedArray');

  if (hasWasmOrFail(t)) {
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
  const stateMod = await import('../../js/state.js');
  const hudMod = await import('../../js/hud.js');
  const skMod = await import('../../js/phases/spinor-kaplan.js');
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

  // 5. ci.yml excludes src/tests/ and src/bin/qsu_cli/ from python/pages and unifies fast suite (phases 18-26) via cargo-nextest archive
  const ciYml = fs.readFileSync(path.join(ROOT, '.github', 'workflows', 'ci.yml'), 'utf8');
  assert.ok(ciYml.includes('!/^src\\/(tests|bin\\/qsu_cli)\\//'), 'ci.yml must exclude src/tests/ and src/bin/qsu_cli/ from Python/Pages jobs');
  assert.ok(
    ciYml.includes('test(/^tests::phase(1[89]|2[0-6])(_[a-z0-9_]+)?::/)'),
    'ci.yml unified fast suite must cover phases 18–26 via a single cargo-nextest filterset',
  );
  const fastMatches = ciYml.match(/cargo-nextest nextest run .*phase\(1\[89\]\|2\[0-6\]\)/g) || [];
  assert.equal(fastMatches.length, 1, 'ci.yml should invoke unified fast Rust suite in a single cargo-nextest command');
});

test('P3 audit regressions (round 4): JS state lifecycle helpers, open-quantum-mps readability, test_helpers & CI coverage', async () => {
  const stateMod = await import('../../js/state.js');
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
