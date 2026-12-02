import init, { QuantumSpacetimeUniverse as Universe } from '../pkg/qca_spacetime_lab.js';
import { executeAllowedTask } from './worker-tasks.js';

let wasmReady = null;
let wasmMod = null;
let labU = null;

function ensureWasm() {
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

self.addEventListener('message', async (ev) => {
  const payload = ev.data || {};
  const { id, method, args = [], opts = {} } = payload;
  let fatal = false;
  try {
    await ensureWasm();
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
      labU = null;
      wasmMod = null;
      wasmReady = null;
      self.close();
    }
  } finally {
    if (!fatal && labU && typeof labU.reset_lab_buffers === 'function') {
      try { labU.reset_lab_buffers(); } catch (_) { /* ignore */ }
    }
  }
});
