#!/usr/bin/env node
// Unified reproducible WASM SIMD128 build script for local dev and CI.
// Uses `[profile.wasm-release]` from Cargo.toml (opt-level="s", lto=true,
// codegen-units=1, strip="symbols", panic="abort") and applies the exact
// `wasm-opt` flags declared in `[package.metadata.wasm-pack.profile.release]`.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CARGO_TOML = path.join(ROOT, 'Cargo.toml');
const PKG_WASM = path.join(ROOT, 'pkg', 'qca_spacetime_lab_bg.wasm');
const PKG_JS = path.join(ROOT, 'pkg', 'qca_spacetime_lab.js');

const VALID_MODES = new Set(['no-install', 'normal', 'force']);
const MIN_WASM_OPT_VERSION = 117;
const SAFE_WASM_OPT_FLAG_RE = /^--?[A-Za-z0-9][A-Za-z0-9._=-]*$/;
const FORBIDDEN_WASM_OPT_FLAGS = new Set(['-o', '--output', '-i', '--input', '-f', '--file']);

function parseArgs(argv) {
  let mode = null;
  let requireWasmOpt = false;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--require-wasm-opt') {
      requireWasmOpt = true;
    } else if (arg === '--mode') {
      if (i + 1 >= argv.length) {
        console.error('Missing value for --mode (expected: no-install, normal, or force)');
        process.exit(2);
      }
      mode = argv[++i];
    } else if (arg.startsWith('--mode=')) {
      mode = arg.slice('--mode='.length);
    } else if (arg === '--help' || arg === '-h') {
      console.log('Usage: node scripts/build_wasm.mjs [--mode no-install|normal|force] [--require-wasm-opt]');
      process.exit(0);
    } else {
      console.error(`Unknown argument: ${arg}`);
      process.exit(2);
    }
  }
  if (mode !== null && !VALID_MODES.has(mode)) {
    console.error(`Invalid --mode value: ${mode} (expected: no-install, normal, or force)`);
    process.exit(2);
  }
  return { mode, requireWasmOpt };
}

function stripTomlComment(line) {
  let quote = null;
  let escaped = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quote === '"') {
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === '"') {
        quote = null;
      }
    } else if (quote === "'") {
      if (ch === "'") quote = null;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === '#') {
      return line.slice(0, i);
    }
  }
  return line;
}

export function validateWasmOptFlags(flags) {
  if (!Array.isArray(flags) || flags.length === 0) {
    throw new Error('Empty wasm-opt flag list in Cargo.toml');
  }
  for (const flag of flags) {
    if (typeof flag !== 'string' || !SAFE_WASM_OPT_FLAG_RE.test(flag)) {
      throw new Error(`Invalid wasm-opt flag in Cargo.toml: ${JSON.stringify(flag)}`);
    }
    const flagName = flag.split('=', 1)[0];
    if (
      FORBIDDEN_WASM_OPT_FLAGS.has(flagName)
      || FORBIDDEN_WASM_OPT_FLAGS.has(flagName.toLowerCase()) && flagName.startsWith('--')
      || flag.startsWith('-o')
    ) {
      throw new Error(`Disallowed I/O wasm-opt flag in Cargo.toml: ${JSON.stringify(flag)}`);
    }
  }
  return flags;
}

function readWasmOptFlags() {
  const lines = fs.readFileSync(CARGO_TOML, 'utf8').split(/\r?\n/);
  let inSection = false;
  let collecting = false;
  let arraySrc = '';
  for (const rawLine of lines) {
    const line = stripTomlComment(rawLine).trim();
    if (!line) continue;
    if (line.startsWith('[') && !collecting) {
      inSection = line === '[package.metadata.wasm-pack.profile.release]';
      continue;
    }
    if (!inSection) continue;
    if (!collecting) {
      const m = line.match(/^wasm-opt\s*=\s*(\[.*)$/);
      if (m) {
        collecting = true;
        arraySrc = m[1];
        if (arraySrc.includes(']')) break;
      }
    } else {
      arraySrc += ` ${line}`;
      if (line.includes(']')) break;
    }
  }
  const inner = arraySrc.match(/^\[([\s\S]*?)\]/);
  if (!inner) {
    throw new Error('Could not find wasm-opt flags in [package.metadata.wasm-pack.profile.release] of Cargo.toml');
  }
  const flags = [];
  const itemRe = /"((?:\\.|[^"\\])+)"|'([^']+)'/g;
  let hit;
  while ((hit = itemRe.exec(inner[1])) !== null) {
    flags.push(hit[1] !== undefined ? hit[1].replace(/\\(.)/g, '$1') : hit[2]);
  }
  return validateWasmOptFlags(flags);
}

function probeWasmOptVersion(bin) {
  const res = spawnSync(bin, ['--version'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] });
  if (res.status !== 0) return null;
  const m = String(res.stdout || '').match(/version[_\s]+(\d+)/i);
  return m ? Number(m[1]) : 0;
}

function assertNotSymlink(targetPath) {
  let st;
  try {
    st = fs.lstatSync(targetPath);
  } catch (err) {
    if (err && err.code === 'ENOENT') return;
    throw err;
  }
  if (st.isSymbolicLink()) {
    throw new Error(`Refusing to overwrite symlink destination: ${targetPath}`);
  }
}

export function selectBestWasmOptCandidate(candidates) {
  if (!Array.isArray(candidates) || candidates.length === 0) return null;
  const sorted = [...candidates].sort((a, b) => {
    const aOk = a.ver >= MIN_WASM_OPT_VERSION ? 1 : 0;
    const bOk = b.ver >= MIN_WASM_OPT_VERSION ? 1 : 0;
    const aPath = a.fromPath ? 1 : 0;
    const bPath = b.fromPath ? 1 : 0;
    return (bOk - aOk) || (bPath - aPath) || (b.ver - a.ver) || (b.mtimeMs - a.mtimeMs);
  });
  return sorted[0];
}

function isRegularNonSymlink(targetPath, expectDir = false) {
  let st;
  try {
    st = fs.lstatSync(targetPath);
  } catch (_) {
    return false;
  }
  if (st.isSymbolicLink()) return false;
  return expectDir ? st.isDirectory() : st.isFile();
}

function findWasmOpt() {
  const exe = process.platform === 'win32' ? 'wasm-opt.exe' : 'wasm-opt';
  const candidates = [];
  const pathVer = probeWasmOptVersion(exe);
  if (pathVer !== null) {
    const pathCand = { cand: exe, ver: pathVer, mtimeMs: Number.MAX_SAFE_INTEGER, fromPath: true };
    if (pathVer >= MIN_WASM_OPT_VERSION) {
      // Honor explicit PATH binary (e.g. SHA-256-verified Binaryen in CI) without probing cache dirs.
      return pathCand;
    }
    candidates.push(pathCand);
  }

  const cacheRoots = [];
  if (process.env.LOCALAPPDATA) cacheRoots.push(path.join(process.env.LOCALAPPDATA, '.wasm-pack'));
  if (process.env.XDG_CACHE_HOME) cacheRoots.push(path.join(process.env.XDG_CACHE_HOME, '.wasm-pack'));
  cacheRoots.push(path.join(os.homedir(), '.cache', '.wasm-pack'));
  cacheRoots.push(path.join(os.homedir(), 'Library', 'Caches', '.wasm-pack'));

  const seen = new Set();
  for (const dir of cacheRoots) {
    const resolved = path.resolve(dir);
    if (seen.has(resolved) || !isRegularNonSymlink(resolved, true)) continue;
    seen.add(resolved);
    let entries;
    try {
      entries = fs.readdirSync(resolved);
    } catch (_) {
      continue;
    }
    for (const entry of entries) {
      if (!entry.startsWith('wasm-opt-')) continue;
      const entryDir = path.join(resolved, entry);
      const binDir = path.join(entryDir, 'bin');
      const cand = path.join(binDir, exe);
      if (
        !isRegularNonSymlink(entryDir, true)
        || !isRegularNonSymlink(binDir, true)
        || !isRegularNonSymlink(cand, false)
      ) {
        continue;
      }
      const ver = probeWasmOptVersion(cand);
      if (ver === null) continue;
      let mtimeMs = 0;
      try { mtimeMs = fs.lstatSync(cand).mtimeMs; } catch (_) { /* ignore */ }
      candidates.push({ cand, ver, mtimeMs, fromPath: false });
    }
  }
  return selectBestWasmOptCandidate(candidates);
}

function sleepMs(ms) {
  const sab = new SharedArrayBuffer(4);
  Atomics.wait(new Int32Array(sab), 0, 0, ms);
}

function renameWithRetry(src, dst) {
  const transient = new Set(['EPERM', 'EBUSY', 'EACCES']);
  for (let attempt = 0; attempt < 5; attempt++) {
    try {
      fs.renameSync(src, dst);
      return;
    } catch (err) {
      if (!err || !transient.has(err.code) || attempt === 4) throw err;
      sleepMs(40 * (1 << attempt));
    }
  }
}

function runStep(cmd, args) {
  const res = spawnSync(cmd, args, { cwd: ROOT, stdio: 'inherit' });
  if (res.error) {
    const err = new Error(`Failed to launch ${cmd}: ${res.error.message}`);
    err.exitCode = 1;
    throw err;
  }
  if (res.signal) {
    const err = new Error(`${cmd} terminated by signal ${res.signal}`);
    err.exitCode = 1;
    throw err;
  }
  if (res.status !== 0) {
    const err = new Error(`${cmd} exited with status ${res.status ?? 1}`);
    err.exitCode = res.status ?? 1;
    err.quiet = true;
    throw err;
  }
}

function main() {
  try {
    const { mode, requireWasmOpt } = parseArgs(process.argv.slice(2));
    const wpArgs = ['build', '--target', 'web', '--profile', 'wasm-release', '--no-opt'];
    if (mode) wpArgs.push('--mode', mode);
    wpArgs.push('--', '--locked');

    // Refuse symlink destinations BEFORE invoking wasm-pack so output files cannot escape pkg/
    assertNotSymlink(path.dirname(PKG_WASM));
    assertNotSymlink(PKG_WASM);
    assertNotSymlink(PKG_JS);

    console.log(`[build_wasm] wasm-pack ${wpArgs.join(' ')}`);
    runStep('wasm-pack', wpArgs);

    const wasmOptFlags = readWasmOptFlags();
    const wasmOptInfo = findWasmOpt();
    if (wasmOptInfo && wasmOptInfo.ver >= MIN_WASM_OPT_VERSION) {
      assertNotSymlink(PKG_WASM);
      const tmpDir = fs.mkdtempSync(path.join(path.dirname(PKG_WASM), '.wasm-opt-'));
      const tmpOut = path.join(tmpDir, 'out.wasm');
      console.log(`[build_wasm] ${wasmOptInfo.cand} (v${wasmOptInfo.ver}) ${wasmOptFlags.join(' ')} ${path.relative(ROOT, PKG_WASM)}`);
      try {
        runStep(wasmOptInfo.cand, [...wasmOptFlags, PKG_WASM, '-o', tmpOut]);
        renameWithRetry(tmpOut, PKG_WASM);
      } finally {
        try { fs.rmSync(tmpDir, { recursive: true, force: true }); } catch (_) { /* ignore */ }
      }
    } else if (requireWasmOpt) {
      const foundDesc = wasmOptInfo ? `found version ${wasmOptInfo.ver} < ${MIN_WASM_OPT_VERSION}` : 'not found';
      const err = new Error(`[build_wasm] ERROR: wasm-opt >= ${MIN_WASM_OPT_VERSION} required (${foundDesc})`);
      err.exitCode = 1;
      throw err;
    } else if (wasmOptInfo) {
      console.warn(`[build_wasm] WARN: wasm-opt version ${wasmOptInfo.ver} < ${MIN_WASM_OPT_VERSION}; skipping binaryen pass.`);
    } else {
      console.warn('[build_wasm] WARN: wasm-opt not found on PATH or wasm-pack cache; skipping binaryen pass.');
    }

    runStep(process.execPath, ['--check', PKG_JS]);
    const wasmBytes = fs.readFileSync(PKG_WASM);
    if (!WebAssembly.validate(wasmBytes)) {
      const err = new Error(`[build_wasm] ERROR: ${path.relative(ROOT, PKG_WASM)} failed WebAssembly.validate()`);
      err.exitCode = 1;
      throw err;
    }
    console.log(`[build_wasm] OK: ${path.relative(ROOT, PKG_WASM)} (${(wasmBytes.length / 1024).toFixed(1)} KiB, valid=true)`);
  } catch (err) {
    if (!err || !err.quiet) {
      console.error(err && err.message ? err.message : err);
    }
    process.exit(err && Number.isInteger(err.exitCode) ? err.exitCode : 1);
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  main();
}
