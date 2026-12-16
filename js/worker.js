import init, { QuantumSpacetimeUniverse as Universe } from '../pkg/qca_spacetime_lab.js';
import { executeAllowedTask } from './worker-tasks.js';

let wasmReady = null;
let wasmMod = null;
let precompiledModule = null;
let labU = null;
let dead = false;
let taskQueue = Promise.resolve();

function ensureWasm() {
  if (dead) {
    return Promise.reject(new WebAssembly.RuntimeError('Worker WASM instance already terminated'));
  }
  if (!wasmReady) {
    const initArg = precompiledModule ? { module_or_path: precompiledModule } : undefined;
    wasmReady = init(initArg).then((mod) => {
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

function safePostMessage(msg, transfer = []) {
  try {
    self.postMessage(msg, transfer);
  } catch (postErr) {
    try {
      self.postMessage({
        id: msg && msg.id !== undefined ? msg.id : null,
        ok: false,
        fatal: Boolean(msg && msg.fatal),
        error: String(postErr && postErr.message ? postErr.message : postErr),
      });
    } catch (_) { /* worker closing or disconnected */ }
  }
}

self.addEventListener('message', (ev) => {
  const payload = ev.data || {};
  if (payload.type === 'init') {
    if (typeof WebAssembly !== 'undefined' && payload.module instanceof WebAssembly.Module) {
      precompiledModule = payload.module;
    }
    return;
  }
  const { id, method, args = [], opts = {} } = payload;
  taskQueue = taskQueue.then(async () => {
    if (dead) {
      safePostMessage({
        id,
        ok: false,
        fatal: true,
        error: 'Worker WASM instance already terminated',
      });
      return;
    }
    let fatal = false;
    let bootError = false;
    let keepBuffers = false;
    try {
      try {
        await ensureWasm();
      } catch (initErr) {
        bootError = true;
        throw initErr;
      }
      if (dead || !labU || !wasmMod) {
        safePostMessage({
          id,
          ok: false,
          fatal: true,
          bootError: false,
          error: 'Worker WASM instance already terminated',
        });
        return;
      }
      const { out, transfer, keepBuffers: keep } = executeAllowedTask(labU, wasmMod.memory, method, args, opts);
      keepBuffers = Boolean(keep);
      safePostMessage({ id, ok: true, result: out }, transfer);
    } catch (err) {
      fatal = err instanceof WebAssembly.RuntimeError;
      safePostMessage({
        id,
        ok: false,
        fatal,
        bootError,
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
      if (!fatal && !dead && !keepBuffers && labU && typeof labU.reset_lab_buffers === 'function') {
        try {
          labU.reset_lab_buffers();
        } catch (resetErr) {
          if (typeof WebAssembly !== 'undefined' && resetErr instanceof WebAssembly.RuntimeError) {
            dead = true;
            labU = null;
            wasmMod = null;
            wasmReady = null;
            // Notify main thread BEFORE self.close() (self.close() does NOT fire worker.onerror!)
            // so worker-client tears down the dead worker and rejects queued tasks cleanly.
            safePostMessage({
              id: null,
              ok: false,
              fatal: true,
              error: String(resetErr && resetErr.message ? resetErr.message : resetErr),
            });
            self.close();
          }
        }
      }
    }
  }).catch(() => { /* keep taskQueue alive after unexpected errors */ });
});
