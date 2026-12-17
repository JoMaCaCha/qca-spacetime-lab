/**
 * Shared test harness utilities for QCA Spacetime Lab Node.js (`node:test`) suites.
 * Zero external dependencies — built purely on Node built-ins.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const WASM_PATH = path.join(ROOT, 'pkg', 'qca_spacetime_lab_bg.wasm');
export const REQUIRE_WASM = process.env.CI === 'true' || process.env.REQUIRE_WASM === '1';
export const SKIP_WASM = !fs.existsSync(WASM_PATH) && !REQUIRE_WASM;

/**
 * Verifies whether the compiled WASM artifact is present.
 * When `REQUIRE_WASM` is active (`CI=true` or `REQUIRE_WASM=1`), missing WASM
 * always throws instead of silently returning — even under `--test-name-pattern`.
 * Locally without `REQUIRE_WASM`, optionally skips `t` if provided and returns `false`.
 * @param {import('node:test').TestContext} [t]
 * @param {{ requireWasm?: boolean, wasmPath?: string }} [opts]
 * @returns {boolean}
 */
export function hasWasmOrFail(t, opts = {}) {
  const requireWasm = opts.requireWasm ?? REQUIRE_WASM;
  const wasmPath = opts.wasmPath ?? WASM_PATH;
  if (fs.existsSync(wasmPath)) return true;
  if (requireWasm) {
    throw new Error(`Missing required WASM artifact at ${wasmPath} (run: node scripts/build_wasm.mjs)`);
  }
  if (t && typeof t.skip === 'function') {
    t.skip(`WASM artifact unavailable at ${wasmPath}`);
  }
  return false;
}

let _wasmInitCache = null;

/**
 * Lazily loads and synchronously instantiates the compiled WASM module once per test run.
 * @returns {Promise<{ mod: any, wasm: any }>}
 */
export async function ensureWasmInit() {
  if (!_wasmInitCache) {
    const mod = await import('../pkg/qca_spacetime_lab.js');
    const wasm = mod.initSync({ module: fs.readFileSync(WASM_PATH) });
    _wasmInitCache = { mod, wasm };
  }
  return _wasmInitCache;
}

/**
 * Creates a lightweight 2D CanvasRenderingContext2D mock, optionally recording draw calls.
 * @param {{ ops?: Array<any>, onMoveTo?: Function, onLineTo?: Function, onStroke?: Function, charWidth?: number }} [opts]
 */
export function createMockCanvas2D(opts = {}) {
  const ops = opts.ops || null;
  const record = ops ? (name, ...args) => ops.push([name, ...args]) : () => {};
  const charWidth = opts.charWidth ?? 6;
  return {
    lineWidth: 1,
    strokeStyle: '',
    fillStyle: '',
    font: '',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    imageSmoothingEnabled: true,
    clearRect: (...a) => record('clearRect', ...a),
    strokeRect: (...a) => record('strokeRect', ...a),
    fillRect: (...a) => record('fillRect', ...a),
    fillText: (...a) => record('fillText', ...a),
    beginPath: () => record('beginPath'),
    rect: (...a) => record('rect', ...a),
    clip: () => record('clip'),
    save: () => record('save'),
    restore: () => record('restore'),
    arc: (...a) => record('arc', ...a),
    ellipse: (...a) => record('ellipse', ...a),
    fill: () => record('fill'),
    moveTo: (x, y) => {
      if (opts.onMoveTo) opts.onMoveTo(x, y);
      record('moveTo', x, y);
    },
    lineTo: (x, y) => {
      if (opts.onLineTo) opts.onLineTo(x, y);
      record('lineTo', x, y);
    },
    stroke: () => {
      if (opts.onStroke) opts.onStroke();
      record('stroke');
    },
    setLineDash: (...a) => record('setLineDash', ...a),
    measureText: (s) => ({ width: String(s).length * charWidth }),
    createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
    putImageData: (img, x, y) => record('putImageData', img?.width ?? 0, img?.height ?? 0, x, y),
    drawImage: (_img, x, y, w, h) => record('drawImage', x, y, w, h),
  };
}

/**
 * Creates a configurable mock DOM element compatible with QCA Spacetime Lab UI modules.
 * @param {string} [id]
 * @param {string} [tag]
 * @param {{ width?: number, height?: number, rectWidth?: number, rectHeight?: number, ctx?: any, ctxOpts?: any, onDispatch?: Function }} [opts]
 */
export function createMockElement(id = '', tag = 'div', opts = {}) {
  const attrs = new Map();
  const listeners = new Map();
  const classes = new Set();
  const ctx2d = opts.ctx || createMockCanvas2D(opts.ctxOpts);
  const width = opts.width ?? 300;
  const height = opts.height ?? 150;
  const rectWidth = opts.rectWidth ?? width;
  const rectHeight = opts.rectHeight ?? height;

  const el = {
    id,
    tagName: String(tag).toUpperCase(),
    width,
    height,
    hidden: false,
    disabled: false,
    checked: false,
    value: '0',
    max: '1',
    textContent: '',
    className: '',
    dataset: {},
    style: {},
    options: [],
    children: [],
    childNodes: [],
    classList: {
      add(...names) { for (const n of names) classes.add(n); },
      remove(...names) { for (const n of names) classes.delete(n); },
      toggle(name, force) {
        if (force === undefined) {
          if (classes.has(name)) { classes.delete(name); return false; }
          classes.add(name); return true;
        }
        if (force) classes.add(name); else classes.delete(name);
        return Boolean(force);
      },
      contains: (name) => classes.has(name),
    },
    setAttribute(k, v) { attrs.set(k, String(v)); },
    getAttribute(k) { return attrs.get(k) ?? null; },
    removeAttribute(k) { attrs.delete(k); },
    append(...nodes) {
      for (const n of nodes) {
        if (n && n._isFrag) this.children.push(...n.children);
        else this.children.push(n);
      }
    },
    appendChild(node) {
      this.append(node);
      return node;
    },
    replaceChildren(...nodes) {
      this.children = [];
      this.append(...nodes);
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    removeEventListener(type, fn) {
      const arr = listeners.get(type);
      if (!arr) return;
      const i = arr.indexOf(fn);
      if (i >= 0) arr.splice(i, 1);
    },
    dispatchEvent(ev) {
      if (opts.onDispatch) return opts.onDispatch(ev, el);
      for (const fn of listeners.get(ev?.type) || []) fn(ev);
      return true;
    },
    getContext: () => ctx2d,
    getBoundingClientRect: () => ({ width: rectWidth, height: rectHeight, left: 0, top: 0 }),
    querySelector: () => null,
    querySelectorAll: () => [],
    closest: () => null,
  };
  return el;
}

/**
 * Creates a mock `document` with an element registry, optional auto-creation on `getElementById`,
 * and fragment/text-node factories.
 * @param {{ autoCreate?: boolean, lang?: string, elements?: Map<string, any> | Record<string, any>, querySelector?: Function, querySelectorAll?: Function, elementOpts?: any }} [opts]
 */
export function createMockDocument(opts = {}) {
  const autoCreate = opts.autoCreate ?? true;
  const elements = new Map();
  if (opts.elements instanceof Map) {
    for (const [k, v] of opts.elements.entries()) elements.set(k, v);
  } else if (opts.elements && typeof opts.elements === 'object') {
    for (const [k, v] of Object.entries(opts.elements)) elements.set(k, v);
  }
  let anonSeq = 0;

  const makeEl = (id = '', tag = 'div', perElOpts = {}) => {
    const el = createMockElement(id, tag, { ...opts.elementOpts, ...perElOpts });
    if (id) elements.set(id, el);
    return el;
  };

  const getEl = (id, tag = 'div') => {
    if (elements.has(id)) return elements.get(id);
    return autoCreate ? makeEl(id, tag) : null;
  };

  const doc = {
    hidden: false,
    documentElement: { lang: opts.lang || 'es' },
    getElementById: (id) => getEl(id),
    querySelector: opts.querySelector || (() => null),
    querySelectorAll: opts.querySelectorAll || (() => []),
    createElement: (tag) => makeEl(`anon_${++anonSeq}`, tag),
    createDocumentFragment: () => ({
      _isFrag: true,
      children: [],
      append(...nodes) {
        for (const n of nodes) {
          if (n && n._isFrag) this.children.push(...n.children);
          else this.children.push(n);
        }
      },
    }),
    createTextNode: (t) => ({ nodeType: 3, textContent: String(t) }),
  };

  return { doc, elements, makeEl, getEl };
}

/**
 * Temporarily overrides properties on `globalThis` and guarantees restoration in `finally`.
 * @template T
 * @param {Record<string, any>} overrides
 * @param {() => T | Promise<T>} fn
 * @returns {Promise<T>}
 */
export async function withRestoredGlobals(overrides, fn) {
  const saved = [];
  for (const [k, v] of Object.entries(overrides)) {
    saved.push([k, Object.prototype.hasOwnProperty.call(globalThis, k), globalThis[k]]);
    globalThis[k] = v;
  }
  try {
    return await fn();
  } finally {
    for (let i = saved.length - 1; i >= 0; i--) {
      const [k, hadOwn, prev] = saved[i];
      if (hadOwn) globalThis[k] = prev;
      else delete globalThis[k];
    }
  }
}

export function cloneStateValue(val, seen = new WeakMap()) {
  if (val === null || typeof val !== 'object') return val;
  if (seen.has(val)) return seen.get(val);
  if (Array.isArray(val)) {
    const out = new Array(val.length);
    seen.set(val, out);
    for (let i = 0; i < val.length; i++) out[i] = cloneStateValue(val[i], seen);
    return out;
  }
  if (val instanceof Map) {
    const out = new Map();
    seen.set(val, out);
    for (const [k, v] of val.entries()) out.set(cloneStateValue(k, seen), cloneStateValue(v, seen));
    return out;
  }
  if (val instanceof Set) {
    const out = new Set();
    seen.set(val, out);
    for (const v of val.values()) out.add(cloneStateValue(v, seen));
    return out;
  }
  const proto = Object.getPrototypeOf(val);
  if (proto === Object.prototype || proto === null) {
    const out = proto === null ? Object.create(null) : {};
    seen.set(val, out);
    for (const [k, v] of Object.entries(val)) {
      out[k] = cloneStateValue(v, seen);
    }
    return out;
  }
  // Preserve WASM handles, TypedArrays, ArrayBuffers, ImageData, Workers, DOM elements by reference
  return val;
}

/**
 * Deeply snapshots collection/plain-object fields of `stateMod.S` and `stateMod.getWasm()`
 * and restores them cleanly in `finally` without leaking mutations between tests.
 * @template T
 * @param {any} stateMod
 * @param {() => T | Promise<T>} fn
 * @returns {Promise<T>}
 */
export async function withRestoredState(stateMod, fn) {
  const seen = new WeakMap();
  const prevS = {};
  for (const [k, v] of Object.entries(stateMod.S)) {
    prevS[k] = cloneStateValue(v, seen);
  }
  const prevWasm = typeof stateMod.getWasm === 'function' ? stateMod.getWasm() : undefined;
  try {
    return await fn();
  } finally {
    if (typeof stateMod.setWasm === 'function' && prevWasm !== undefined) {
      stateMod.setWasm(prevWasm);
    }
    for (const k of Object.keys(stateMod.S)) {
      if (!Object.prototype.hasOwnProperty.call(prevS, k)) {
        delete stateMod.S[k];
      }
    }
    Object.assign(stateMod.S, prevS);
  }
}
