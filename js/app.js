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
import { frame, bindVisibilityHandler } from './render.js';
import { bindPreBootUI, bindSimulationControls } from './controls.js';

bindPreBootUI();
bindVisibilityHandler();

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
    if (!document.hidden) {
      S.lastT = performance.now();
      S.rafId = requestAnimationFrame(frame);
    }
  } catch (err) {
    console.error('Boot initialization failed:', err);
    haltWithFatalError(err);
  }
}

boot();
