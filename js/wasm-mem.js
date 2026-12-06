// Canonical bounds- and alignment-checked WebAssembly linear memory readers (Worker-safe, zero DOM).

export const MAX_SLICE_LEN = 10_000_000;

function validateMemRead(memBuf, ptr, len, elemBytes) {
  if (!Number.isInteger(len) || len < 0 || len > MAX_SLICE_LEN) {
    throw new RangeError(`Invalid WASM slice length: ${len}`);
  }
  if (len === 0) return false;
  if (!memBuf || typeof memBuf.byteLength !== 'number') {
    throw new TypeError('Invalid WASM memory buffer');
  }
  const bytes = len * elemBytes;
  const alignMask = elemBytes - 1;
  if (!Number.isInteger(ptr) || ptr <= 0 || (ptr & alignMask) !== 0 || ptr + bytes > memBuf.byteLength) {
    throw new RangeError(`Out-of-bounds WASM pointer read: ptr=${ptr}, bytes=${bytes}, mem=${memBuf.byteLength}`);
  }
  return true;
}

/** Bounds-checked Uint8ClampedArray view into WASM linear memory (e.g. RGBA framebuffer). */
export function readU8ClampedView(memBuf, ptr, len) {
  if (!validateMemRead(memBuf, ptr, len, 1)) return new Uint8ClampedArray(0);
  return new Uint8ClampedArray(memBuf, ptr, len);
}

/** Bounds- and 4-byte-alignment-checked Float32Array view into WASM linear memory. */
export function readF32View(memBuf, ptr, len) {
  if (!validateMemRead(memBuf, ptr, len, 4)) return new Float32Array(0);
  return new Float32Array(memBuf, ptr, len);
}

/** Bounds- and 8-byte-alignment-checked Float64Array view into WASM linear memory. */
export function readF64View(memBuf, ptr, len) {
  if (!validateMemRead(memBuf, ptr, len, 8)) return new Float64Array(0);
  return new Float64Array(memBuf, ptr, len);
}

/** Bounds- and 8-byte-alignment-checked detached Float64Array copy from WASM linear memory. */
export function readF64Slice(memBuf, ptr, len) {
  if (!validateMemRead(memBuf, ptr, len, 8)) return new Float64Array(0);
  return new Float64Array(memBuf, ptr, len).slice();
}
