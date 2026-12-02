// Web Worker client with idle auto-termination (60 s), messageerror handling,
// clean cancellation, and main-thread fallback using the same strict allowlist.

import { CancelledError, nextFrame } from './utils.js';
import { executeAllowedTask } from './worker-tasks.js';

const IDLE_TERMINATE_MS = 60_000;

export function createWorkerClient({
  getWasm,
  getPlLab,
  resetPlLabBuffers,
  isCancelled,
  getCancelMessage,
  onCancel,
}) {
  let labWorker = null;
  let workerSeq = 0;
  let idleTimer = null;
  const workerPending = new Map();

  function clearIdleTimer() {
    if (idleTimer !== null) {
      clearTimeout(idleTimer);
      idleTimer = null;
    }
  }

  function detachAndTerminate(w) {
    if (!w) return;
    w.onmessage = null;
    w.onerror = null;
    w.onmessageerror = null;
    try { w.terminate(); } catch (_) { /* ignore */ }
  }

  function scheduleIdleTermination() {
    clearIdleTimer();
    if (!labWorker || workerPending.size > 0) return;
    idleTimer = setTimeout(() => {
      idleTimer = null;
      if (labWorker && workerPending.size === 0) {
        const w = labWorker;
        labWorker = null;
        detachAndTerminate(w);
      }
    }, IDLE_TERMINATE_MS);
  }

  function rejectAllPending(err) {
    for (const entry of workerPending.values()) {
      entry.reject(err);
    }
    workerPending.clear();
  }

  function teardownWorker(w, err) {
    detachAndTerminate(w);
    if (labWorker !== w) return;
    clearIdleTimer();
    labWorker = null;
    if (err) rejectAllPending(err);
  }

  function ensureWorker() {
    if (typeof Worker === 'undefined') return null;
    if (labWorker) return labWorker;
    try {
      const w = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
      w.onmessage = (ev) => {
        if (labWorker !== w) return;
        const { id, ok, fatal, result, error } = ev.data || {};
        const entry = workerPending.get(id);
        if (fatal) {
          workerPending.delete(id);
          const err = new Error(error || 'WebAssembly runtime error in worker');
          teardownWorker(w, err);
          if (entry) entry.reject(err);
          return;
        }
        if (!entry) return;
        workerPending.delete(id);
        if (ok) entry.resolve(result);
        else entry.reject(new Error(error || 'Worker error'));
        scheduleIdleTermination();
      };
      w.onerror = (ev) => {
        const msg = ev && ev.message ? ev.message : 'Web Worker failed';
        teardownWorker(w, new Error(msg));
      };
      w.onmessageerror = () => {
        teardownWorker(w, new Error('Web Worker message deserialization failed'));
      };
      labWorker = w;
      return w;
    } catch (_) {
      return null;
    }
  }

  function cancelActiveWork() {
    clearIdleTimer();
    if (labWorker) {
      const w = labWorker;
      labWorker = null;
      detachAndTerminate(w);
    }
    const msg = typeof getCancelMessage === 'function' ? getCancelMessage() : 'Cancelled by user';
    rejectAllPending(new CancelledError(msg));
    if (typeof onCancel === 'function') onCancel();
  }

  function runOnMainThread(method, args = [], opts = {}) {
    const wasm = getWasm();
    const u = getPlLab();
    try {
      const { out } = executeAllowedTask(u, wasm.memory, method, args, opts);
      return out;
    } finally {
      resetPlLabBuffers();
    }
  }

  async function runInWorker(method, args = [], opts = {}) {
    const cancelMsg = typeof getCancelMessage === 'function' ? getCancelMessage() : 'Cancelled by user';
    if (isCancelled()) throw new CancelledError(cancelMsg);
    const w = ensureWorker();
    if (!w) {
      await nextFrame();
      if (isCancelled()) throw new CancelledError(cancelMsg);
      return runOnMainThread(method, args, opts);
    }
    clearIdleTimer();
    const id = ++workerSeq;
    const result = await new Promise((resolve, reject) => {
      workerPending.set(id, { resolve, reject });
      try {
        w.postMessage({ id, method, args, opts });
      } catch (err) {
        workerPending.delete(id);
        scheduleIdleTermination();
        reject(err);
      }
    });
    if (isCancelled()) throw new CancelledError(cancelMsg);
    return result;
  }

  return {
    runInWorker,
    cancelActiveWork,
  };
}
