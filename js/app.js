// Application entrypoint: binds pre-boot UI, loads WebAssembly SIMD128, and launches the loop.

import init from '../pkg/qca_spacetime_lab.js';
import {
  WASM_SIMD_PROBE,
  S,
  setWasm,
  renderBootError,
  haltWithFatalError,
  unitsHint,
  resizeDiag,
} from './state.js';
import { createUniverse, seedSoup } from './universe.js';
import { updateHUD, updatePopulation } from './hud.js';
import { scheduleFrame, bindVisibilityHandler } from './render.js';
import { bindPreBootUI, bindSimulationControls } from './controls.js';

bindPreBootUI();
bindVisibilityHandler();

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

async function boot() {
  if (location.protocol === 'file:') {
    renderBootError('file');
    return;
  }
  if (typeof WebAssembly === 'undefined' || !WebAssembly.validate(WASM_SIMD_PROBE)) {
    renderBootError('simd');
    return;
  }
  try {
    setWasm(await init());
  } catch (err) {
    renderBootError('load', err);
    return;
  }
  try {
    unitsHint();
    resizeDiag();
    createUniverse('2d-256');
    bindSimulationControls();
    seedSoup();
    updateHUD();
    updatePopulation(true);
    scheduleFrame();
  } catch (err) {
    console.error('Boot initialization failed:', err);
    haltWithFatalError(err);
  }
}

boot();
