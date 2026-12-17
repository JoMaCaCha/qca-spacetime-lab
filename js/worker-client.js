// Web Worker client with idle auto-termination (60 s), messageerror handling,
// clean cancellation, and main-thread fallback using the same strict allowlist.

import { CancelledError, hasOwn, nextFrame } from './utils.js';
import { ALLOWED_TASKS, executeAllowedTask } from './worker-tasks.js';

const IDLE_TERMINATE_MS = 60_000;

export function createWorkerClient({
  getWasm,
  getWasmModule,
  getWasmExports,
  getPlLab,
  resetPlLabBuffers,
  isCancelled,
  isBusy,
  getCancelMessage,
  onCancel,
  onFatal,
  WorkerCtor,
  idleTerminateMs = IDLE_TERMINATE_MS,
}) {
  let labWorker = null;
  let workerSeq = 0;
  let cancelEpoch = 0;
  let bgCancelEpoch = 0;
  let idleTimer = null;
  let workerBooted = false;
  let workerDisabled = false;
  let hasLiveBuffers = false;
  let mainQueue = Promise.resolve();
  const workerPending = new Map();
  const mainPending = new Set();

  const busyNow = () => (typeof isBusy === 'function' ? Boolean(isBusy()) : false);
  const taskKeepsBuffers = (method) => Boolean(hasOwn(ALLOWED_TASKS, method) && ALLOWED_TASKS[method].keepBuffers);
  const taskIsStatelessFree = (method, opts) => Boolean(
    hasOwn(ALLOWED_TASKS, method)
    && ALLOWED_TASKS[method].freeFn
    && (!opts || opts.setup === undefined),
  );
  const anyPendingKeepsBuffers = () => {
    for (const p of workerPending.values()) {
      if (taskKeepsBuffers(p.method)) return true;
    }
    return false;
  };

  function enqueueMainThread(fn) {
    const p = mainQueue.then(fn, fn);
    mainQueue = p.then(() => {}, () => {});
    return p;
  }

  function scheduleMainTask(method, args, opts, taskEpoch, taskBgEpoch, resolve, reject) {
    const cancelMsg = typeof getCancelMessage === 'function' ? getCancelMessage() : 'Cancelled by user';
    const isBackground = Boolean(opts && opts.background);
    const aborted = () => (
      taskEpoch !== cancelEpoch
      || isCancelled()
      || (isBackground && (taskBgEpoch !== bgCancelEpoch || busyNow() || hasLiveBuffers))
    );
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
    const tracker = { reject: settleReject, epoch: taskEpoch, bgEpoch: taskBgEpoch, background: isBackground };
    if (aborted()) {
      settleReject(new CancelledError(cancelMsg));
      return;
    }
    mainPending.add(tracker);
    enqueueMainThread(async () => {
      try {
        if (settled || aborted()) {
          settleReject(new CancelledError(cancelMsg));
          return;
        }
        await nextFrame();
        if (settled || aborted()) {
          settleReject(new CancelledError(cancelMsg));
          return;
        }
        const out = runOnMainThread(method, args, opts);
        if (settled || aborted()) {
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
    if (!labWorker || workerPending.size > 0 || hasLiveBuffers) return;
    idleTimer = setTimeout(() => {
      idleTimer = null;
      if (labWorker && workerPending.size === 0 && !hasLiveBuffers) {
        const w = labWorker;
        labWorker = null;
        workerBooted = false;
        hasLiveBuffers = false;
        detachAndTerminate(w);
      }
    }, idleTerminateMs);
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
    hasLiveBuffers = false;
    if (err) rejectAllPending(err);
  }

  function fallbackPendingToMainThread(pendingEntries) {
    if (pendingEntries.some((entry) => taskKeepsBuffers(entry.method))) {
      hasLiveBuffers = true;
    }
    for (const entry of pendingEntries) {
      scheduleMainTask(
        entry.method,
        entry.args,
        entry.opts,
        entry.epoch,
        entry.bgEpoch,
        entry.resolve,
        entry.reject,
      );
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
        if (!ok && !workerBooted && bootError === true) {
          // Pre-boot WASM init failure (even a RuntimeError) inside the worker: fall back transparently to main thread.
          workerDisabled = true;
          const pending = Array.from(workerPending.values());
          workerPending.clear();
          teardownWorker(w, null);
          fallbackPendingToMainThread(pending);
          return;
        }
        if (fatal) {
          workerPending.delete(id);
          const err = new Error(error || 'WebAssembly runtime error in worker');
          teardownWorker(w, err);
          if (entry) entry.reject(err);
          return;
        }
        if (ok) {
          workerBooted = true;
          if (!entry) {
            if (ev.data && ev.data.preservedBuffers === false) {
              hasLiveBuffers = anyPendingKeepsBuffers();
            }
            scheduleIdleTermination();
            return;
          }
          workerPending.delete(id);
          const preserved = ev.data && typeof ev.data.preservedBuffers === 'boolean'
            ? ev.data.preservedBuffers
            : taskIsStatelessFree(entry.method, entry.opts);
          if (taskKeepsBuffers(entry.method)) {
            hasLiveBuffers = true;
          } else if (!preserved) {
            hasLiveBuffers = anyPendingKeepsBuffers();
          } else if (anyPendingKeepsBuffers()) {
            hasLiveBuffers = true;
          }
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
        if (!entry) {
          if (ev.data && ev.data.preservedBuffers === false) {
            hasLiveBuffers = anyPendingKeepsBuffers();
          }
          scheduleIdleTermination();
          return;
        }
        workerPending.delete(id);
        const preservedOnErr = ev.data && typeof ev.data.preservedBuffers === 'boolean'
          ? ev.data.preservedBuffers
          : taskIsStatelessFree(entry.method, entry.opts);
        if (!preservedOnErr) {
          hasLiveBuffers = anyPendingKeepsBuffers();
        } else if (anyPendingKeepsBuffers()) {
          hasLiveBuffers = true;
        }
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
      if (typeof getWasmModule === 'function') {
        const compiledMod = getWasmModule();
        if (typeof WebAssembly !== 'undefined' && compiledMod instanceof WebAssembly.Module) {
          try {
            w.postMessage({ type: 'init', module: compiledMod });
          } catch (_) { /* worker falls back to fetching the .wasm URL */ }
        }
      }
      labWorker = w;
      return w;
    } catch (_) {
      workerDisabled = true;
      return null;
    }
  }

  function cancelActiveWork() {
    cancelEpoch++;
    bgCancelEpoch++;
    clearIdleTimer();
    if (labWorker) {
      const w = labWorker;
      labWorker = null;
      workerBooted = false;
      hasLiveBuffers = false;
      detachAndTerminate(w);
    } else {
      hasLiveBuffers = false;
    }
    const msg = typeof getCancelMessage === 'function' ? getCancelMessage() : 'Cancelled by user';
    rejectAllPending(new CancelledError(msg));
    if (typeof onCancel === 'function') onCancel();
  }

  /** Silently cancels background probe tasks (terminating the Worker if no foreground work is pending). */
  function cancelBackgroundWork() {
    bgCancelEpoch++;
    const msg = typeof getCancelMessage === 'function' ? getCancelMessage() : 'Cancelled by user';
    const err = new CancelledError(msg);
    for (const entry of Array.from(mainPending)) {
      if (entry.background) {
        entry.reject(err);
      }
    }
    let hasBgWorker = false;
    let hasFgWorker = false;
    for (const entry of workerPending.values()) {
      if (entry.background) hasBgWorker = true;
      else hasFgWorker = true;
    }
    if (hasBgWorker && !hasFgWorker && !hasLiveBuffers) {
      clearIdleTimer();
      if (labWorker) {
        const w = labWorker;
        labWorker = null;
        workerBooted = false;
        hasLiveBuffers = false;
        detachAndTerminate(w);
      }
      for (const entry of workerPending.values()) {
        entry.reject(err);
      }
      workerPending.clear();
    } else if (hasBgWorker) {
      for (const [id, entry] of Array.from(workerPending.entries())) {
        if (entry.background) {
          workerPending.delete(id);
          entry.reject(err);
        }
      }
    }
  }

  function runOnMainThread(method, args = [], opts = {}) {
    const wasm = getWasm();
    if (!wasm || !wasm.memory) {
      throw new Error('WebAssembly runtime is not initialized');
    }
    const freeExports = typeof getWasmExports === 'function' ? getWasmExports() : null;
    const freeFnName = hasOwn(ALLOWED_TASKS, method) ? ALLOWED_TASKS[method].freeFn : null;
    const isStatelessFree = Boolean(
      freeFnName
      && freeExports
      && typeof freeExports[freeFnName] === 'function'
      && (!opts || opts.setup === undefined),
    );
    const u = isStatelessFree ? null : getPlLab();
    let fatal = false;
    let keepBuffers = taskKeepsBuffers(method);
    try {
      const { out, keepBuffers: keep } = executeAllowedTask(u, wasm.memory, method, args, opts, freeExports);
      keepBuffers = Boolean(keep);
      return out;
    } catch (err) {
      if (typeof WebAssembly !== 'undefined' && err instanceof WebAssembly.RuntimeError) {
        fatal = true;
        if (typeof onFatal === 'function') onFatal(err);
      }
      throw err;
    } finally {
      if (fatal) {
        hasLiveBuffers = false;
      } else if (keepBuffers) {
        hasLiveBuffers = true;
      } else if (!isStatelessFree) {
        hasLiveBuffers = false;
        resetPlLabBuffers();
      }
    }
  }

  async function runInWorker(method, args = [], opts = {}) {
    const cancelMsg = typeof getCancelMessage === 'function' ? getCancelMessage() : 'Cancelled by user';
    const isBackground = Boolean(opts && opts.background);
    if (isCancelled() || (isBackground && (busyNow() || hasLiveBuffers))) throw new CancelledError(cancelMsg);
    const taskEpoch = cancelEpoch;
    const taskBgEpoch = bgCancelEpoch;
    const w = ensureWorker();
    if (!w) {
      return new Promise((resolve, reject) => {
        scheduleMainTask(method, args, opts, taskEpoch, taskBgEpoch, resolve, reject);
      });
    }
    clearIdleTimer();
    const id = ++workerSeq;
    const workerOpts = opts && opts.setup !== undefined ? { setup: opts.setup } : {};
    const prevLiveBuffers = hasLiveBuffers;
    if (taskKeepsBuffers(method)) {
      hasLiveBuffers = true;
    }
    const result = await new Promise((resolve, reject) => {
      workerPending.set(id, {
        resolve,
        reject,
        method,
        args,
        opts,
        epoch: taskEpoch,
        bgEpoch: taskBgEpoch,
        background: isBackground,
      });
      try {
        w.postMessage({ id, method, args, opts: workerOpts });
      } catch (err) {
        workerPending.delete(id);
        hasLiveBuffers = prevLiveBuffers || anyPendingKeepsBuffers();
        scheduleIdleTermination();
        reject(err);
      }
    });
    if (taskEpoch !== cancelEpoch || isCancelled() || (isBackground && (taskBgEpoch !== bgCancelEpoch || busyNow()))) {
      throw new CancelledError(cancelMsg);
    }
    return result;
  }

  const onPageHide = () => {
    clearIdleTimer();
    if (labWorker) {
      const w = labWorker;
      labWorker = null;
      workerBooted = false;
      hasLiveBuffers = false;
      detachAndTerminate(w);
    } else {
      hasLiveBuffers = false;
    }
    if (workerPending.size > 0 || mainPending.size > 0) {
      const msg = typeof getCancelMessage === 'function' ? getCancelMessage() : 'Page unloaded';
      rejectAllPending(new CancelledError(msg));
    }
  };
  let pageHideBound = false;
  if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
    window.addEventListener('pagehide', onPageHide);
    pageHideBound = true;
  }

  function dispose() {
    if (pageHideBound && typeof window !== 'undefined' && typeof window.removeEventListener === 'function') {
      window.removeEventListener('pagehide', onPageHide);
      pageHideBound = false;
    }
    onPageHide();
  }

  return {
    runInWorker,
    cancelActiveWork,
    cancelBackgroundWork,
    dispose,
  };
}
