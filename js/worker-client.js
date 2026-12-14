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
  onFatal,
  WorkerCtor,
}) {
  let labWorker = null;
  let workerSeq = 0;
  let cancelEpoch = 0;
  let idleTimer = null;
  let workerBooted = false;
  let workerDisabled = false;
  let mainQueue = Promise.resolve();
  const workerPending = new Map();
  const mainPending = new Set();

  function enqueueMainThread(fn) {
    const p = mainQueue.then(fn, fn);
    mainQueue = p.then(() => {}, () => {});
    return p;
  }

  function scheduleMainTask(method, args, opts, taskEpoch, resolve, reject) {
    const cancelMsg = typeof getCancelMessage === 'function' ? getCancelMessage() : 'Cancelled by user';
    let settled = false;
    const settleResolve = (val) => {
      if (settled) return;
      settled = true;
      mainPending.delete(tracker);
      resolve(val);
    };
    const settleReject = (err) => {
      if (settled) return;
      settled = true;
      mainPending.delete(tracker);
      reject(err);
    };
    const tracker = { reject: settleReject, epoch: taskEpoch };
    if (taskEpoch !== cancelEpoch || isCancelled()) {
      settleReject(new CancelledError(cancelMsg));
      return;
    }
    mainPending.add(tracker);
    enqueueMainThread(async () => {
      try {
        if (settled || taskEpoch !== cancelEpoch || isCancelled()) {
          settleReject(new CancelledError(cancelMsg));
          return;
        }
        await nextFrame();
        if (settled || taskEpoch !== cancelEpoch || isCancelled()) {
          settleReject(new CancelledError(cancelMsg));
          return;
        }
        const out = runOnMainThread(method, args, opts);
        if (settled || taskEpoch !== cancelEpoch || isCancelled()) {
          settleReject(new CancelledError(cancelMsg));
          return;
        }
        settleResolve(out);
      } catch (err) {
        settleReject(err);
      }
    });
  }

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
        workerBooted = false;
        detachAndTerminate(w);
      }
    }, IDLE_TERMINATE_MS);
  }

  function rejectAllPending(err) {
    for (const entry of workerPending.values()) {
      entry.reject(err);
    }
    workerPending.clear();
    for (const entry of Array.from(mainPending)) {
      entry.reject(err);
    }
    mainPending.clear();
  }

  function teardownWorker(w, err) {
    detachAndTerminate(w);
    if (labWorker !== w) return;
    clearIdleTimer();
    labWorker = null;
    workerBooted = false;
    if (err) rejectAllPending(err);
  }

  function fallbackPendingToMainThread(pendingEntries) {
    for (const entry of pendingEntries) {
      scheduleMainTask(entry.method, entry.args, entry.opts, entry.epoch, entry.resolve, entry.reject);
    }
  }

  function ensureWorker() {
    const Ctor = WorkerCtor !== undefined ? WorkerCtor : (typeof Worker !== 'undefined' ? Worker : null);
    if (workerDisabled || !Ctor) return null;
    if (labWorker) return labWorker;
    try {
      const w = new Ctor(new URL('./worker.js', import.meta.url), { type: 'module' });
      w.onmessage = (ev) => {
        if (labWorker !== w) return;
        const { id, ok, fatal, bootError, result, error } = ev.data || {};
        const entry = workerPending.get(id);
        if (fatal) {
          workerPending.delete(id);
          const err = new Error(error || 'WebAssembly runtime error in worker');
          teardownWorker(w, err);
          if (entry) entry.reject(err);
          return;
        }
        if (ok) {
          workerBooted = true;
          if (!entry) return;
          workerPending.delete(id);
          entry.resolve(result);
          scheduleIdleTermination();
          return;
        }
        if (!workerBooted && bootError !== false) {
          // Pre-boot WASM init failure inside the worker: fall back transparently to main thread.
          workerDisabled = true;
          const pending = Array.from(workerPending.values());
          workerPending.clear();
          teardownWorker(w, null);
          fallbackPendingToMainThread(pending);
          return;
        }
        if (bootError === false) workerBooted = true;
        if (!entry) return;
        workerPending.delete(id);
        entry.reject(new Error(error || 'Worker error'));
        scheduleIdleTermination();
      };
      w.onerror = (ev) => {
        if (labWorker !== w) return;
        if (!workerBooted) {
          // Async startup failure (e.g. browser/CSP rejecting module Workers): fall back transparently.
          workerDisabled = true;
          const pending = Array.from(workerPending.values());
          workerPending.clear();
          teardownWorker(w, null);
          fallbackPendingToMainThread(pending);
          return;
        }
        const msg = ev && ev.message ? ev.message : 'Web Worker failed';
        teardownWorker(w, new Error(msg));
      };
      w.onmessageerror = () => {
        if (labWorker !== w) return;
        teardownWorker(w, new Error('Web Worker message deserialization failed'));
      };
      labWorker = w;
      return w;
    } catch (_) {
      workerDisabled = true;
      return null;
    }
  }

  function cancelActiveWork() {
    cancelEpoch++;
    clearIdleTimer();
    if (labWorker) {
      const w = labWorker;
      labWorker = null;
      workerBooted = false;
      detachAndTerminate(w);
    }
    const msg = typeof getCancelMessage === 'function' ? getCancelMessage() : 'Cancelled by user';
    rejectAllPending(new CancelledError(msg));
    if (typeof onCancel === 'function') onCancel();
  }

  function runOnMainThread(method, args = [], opts = {}) {
    const wasm = getWasm();
    const u = getPlLab();
    let fatal = false;
    try {
      const { out } = executeAllowedTask(u, wasm.memory, method, args, opts);
      return out;
    } catch (err) {
      if (typeof WebAssembly !== 'undefined' && err instanceof WebAssembly.RuntimeError) {
        fatal = true;
        if (typeof onFatal === 'function') onFatal(err);
      }
      throw err;
    } finally {
      if (!fatal) resetPlLabBuffers();
    }
  }

  async function runInWorker(method, args = [], opts = {}) {
    const cancelMsg = typeof getCancelMessage === 'function' ? getCancelMessage() : 'Cancelled by user';
    if (isCancelled()) throw new CancelledError(cancelMsg);
    const taskEpoch = cancelEpoch;
    const w = ensureWorker();
    if (!w) {
      return new Promise((resolve, reject) => {
        scheduleMainTask(method, args, opts, taskEpoch, resolve, reject);
      });
    }
    clearIdleTimer();
    const id = ++workerSeq;
    const result = await new Promise((resolve, reject) => {
      workerPending.set(id, { resolve, reject, method, args, opts, epoch: taskEpoch });
      try {
        w.postMessage({ id, method, args, opts });
      } catch (err) {
        workerPending.delete(id);
        scheduleIdleTermination();
        reject(err);
      }
    });
    if (taskEpoch !== cancelEpoch || isCancelled()) throw new CancelledError(cancelMsg);
    return result;
  }

  return {
    runInWorker,
    cancelActiveWork,
  };
}
