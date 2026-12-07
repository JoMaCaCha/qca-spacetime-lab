import init, { QuantumSpacetimeUniverse as Universe } from '../pkg/qca_spacetime_lab.js';
import { executeAllowedTask } from './worker-tasks.js';

let wasmReady = null;
let wasmMod = null;
let labU = null;
let dead = false;
let taskQueue = Promise.resolve();

function ensureWasm() {
  if (dead) {
    return Promise.reject(new WebAssembly.RuntimeError('Worker WASM instance already terminated'));
  }
  if (!wasmReady) {
    wasmReady = init().then((mod) => {
      wasmMod = mod;
      labU = new Universe(8, 8, 1, 0.5, 0, 1);
      return mod;
    }).catch((err) => {
      wasmReady = null;
      wasmMod = null;
      if (labU) {
        try { labU.free(); } catch (_) { /* ignore */ }
        labU = null;
      }
      throw err;
    });
  }
  return wasmReady;
}

self.addEventListener('message', (ev) => {
  const payload = ev.data || {};
  const { id, method, args = [], opts = {} } = payload;
  taskQueue = taskQueue.then(async () => {
    if (dead) return;
    let fatal = false;
    try {
      await ensureWasm();
      if (dead || !labU || !wasmMod) return;
      const { out, transfer } = executeAllowedTask(labU, wasmMod.memory, method, args, opts);
      self.postMessage({ id, ok: true, result: out }, transfer);
    } catch (err) {
      fatal = err instanceof WebAssembly.RuntimeError;
      self.postMessage({
        id,
        ok: false,
        fatal,
        error: String(err && err.message ? err.message : err),
      });
      if (fatal) {
        dead = true;
        labU = null;
        wasmMod = null;
        wasmReady = null;
        self.close();
      }
    } finally {
      if (!fatal && !dead && labU && typeof labU.reset_lab_buffers === 'function') {
        try {
          labU.reset_lab_buffers();
        } catch (resetErr) {
          if (typeof WebAssembly !== 'undefined' && resetErr instanceof WebAssembly.RuntimeError) {
            dead = true;
            labU = null;
            wasmMod = null;
            wasmReady = null;
            self.close();
          }
        }
      }
    }
  }).catch(() => { /* keep taskQueue alive after unexpected errors */ });
});
