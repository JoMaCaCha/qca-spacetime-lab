// Application entrypoint: binds pre-boot UI, loads WebAssembly SIMD128, and launches the loop.

import init from '../pkg/qca_spacetime_lab.js';
import {
  WASM_SIMD_PROBE,
  setWasm,
  setWasmModule,
  renderBootError,
  haltWithFatalError,
  unitsHint,
  resizeDiag,
} from './state.js';
import { createUniverse, seedSoup } from './universe.js';
import { updateHUD, updatePopulation } from './hud.js';
import { scheduleFrame, bindVisibilityHandler } from './render.js';
import { bindPreBootUI, bindSimulationControls } from './controls.js';

if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
  const isWasmTrap = (err) => typeof WebAssembly !== 'undefined' && err instanceof WebAssembly.RuntimeError;
  window.addEventListener('error', (ev) => {
    if (ev && isWasmTrap(ev.error)) {
      haltWithFatalError(ev.error);
    }
  });
  window.addEventListener('unhandledrejection', (ev) => {
    if (ev && isWasmTrap(ev.reason)) {
      haltWithFatalError(ev.reason);
    }
  });
}

export async function compileSharedWasmModule() {
  if (typeof fetch !== 'function' || typeof WebAssembly.compile !== 'function') return null;
  const url = new URL('../pkg/qca_spacetime_lab_bg.wasm', import.meta.url);
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch WebAssembly binary (${resp.status})`);
  const ct = resp.headers && typeof resp.headers.get === 'function' ? resp.headers.get('content-type') : null;
  if (typeof WebAssembly.compileStreaming === 'function') {
    if (ct && ct.toLowerCase().includes('application/wasm')) {
      return WebAssembly.compileStreaming(resp);
    }
    if (ct !== null && ct !== '') {
      return WebAssembly.compile(await resp.arrayBuffer());
    }
    try {
      const mod = await WebAssembly.compileStreaming(resp.clone());
      if (resp.body && typeof resp.body.cancel === 'function') {
        resp.body.cancel().catch(() => {});
      }
      return mod;
    } catch (_) {
      // Fall back to ArrayBuffer compilation when the server omits application/wasm MIME.
    }
  }
  return WebAssembly.compile(await resp.arrayBuffer());
}

export async function bootApp(deps = {}) {
  const {
    loc = typeof location !== 'undefined' ? location : null,
    initWasm = init,
    compileModule = compileSharedWasmModule,
    onBootError = renderBootError,
    onFatal = haltWithFatalError,
    onReady = () => {
      unitsHint();
      resizeDiag();
      createUniverse('2d-256');
      bindSimulationControls();
      seedSoup();
      updateHUD();
      updatePopulation(true);
      scheduleFrame();
    },
  } = deps;

  if (loc && loc.protocol === 'file:') {
    onBootError('file');
    return 'file';
  }
  if (typeof WebAssembly === 'undefined' || !WebAssembly.validate(WASM_SIMD_PROBE)) {
    onBootError('simd');
    return 'simd';
  }
  try {
    const mod = await compileModule();
    if (mod) {
      setWasmModule(mod);
      setWasm(await initWasm({ module_or_path: mod }));
    } else {
      setWasm(await initWasm());
    }
  } catch (err) {
    onBootError('load', err);
    return 'load';
  }
  try {
    onReady();
    return 'ok';
  } catch (err) {
    console.error('Boot initialization failed:', err);
    onFatal(err);
    return 'fatal';
  }
}

if (typeof document !== 'undefined' && typeof document.getElementById === 'function' && document.getElementById('view')) {
  // Start fetching & streaming-compiling WASM in parallel before building the pre-boot DOM (M-15).
  const canPrefetchWasm = (typeof location === 'undefined' || location.protocol !== 'file:')
    && typeof WebAssembly !== 'undefined'
    && WebAssembly.validate(WASM_SIMD_PROBE);
  const preCompile = canPrefetchWasm
    ? compileSharedWasmModule().catch((err) => ({ __bootErr: err }))
    : null;
  bindPreBootUI();
  bindVisibilityHandler();
  bootApp({
    compileModule: preCompile
      ? async () => {
        const res = await preCompile;
        if (res && res.__bootErr) throw res.__bootErr;
        return res;
      }
      : compileSharedWasmModule,
  });
}
