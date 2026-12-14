#!/usr/bin/env node
// Unified reproducible WASM SIMD128 build script for local dev and CI.
// Uses `[profile.wasm-release]` from Cargo.toml (opt-level="s", lto=true,
// codegen-units=1, strip="symbols", panic="abort") and applies the exact
// `wasm-opt` flags declared in `[package.metadata.wasm-pack.profile.release]`.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CARGO_TOML = path.join(ROOT, 'Cargo.toml');
const PKG_WASM = path.join(ROOT, 'pkg', 'qca_spacetime_lab_bg.wasm');
const PKG_JS = path.join(ROOT, 'pkg', 'qca_spacetime_lab.js');

const VALID_MODES = new Set(['no-install', 'normal', 'force']);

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

function readWasmOptFlags() {
  const txt = fs.readFileSync(CARGO_TOML, 'utf8');
  const secMatch = txt.match(/\[package\.metadata\.wasm-pack\.profile\.release\]([\s\S]*?)(?=\r?\n\[|$)/);
  const m = secMatch && secMatch[1].match(/wasm-opt\s*=\s*\[([^\]]*)\]/);
  if (!m) {
    throw new Error('Could not find wasm-opt flags in [package.metadata.wasm-pack.profile.release] of Cargo.toml');
  }
  const flags = [];
  const itemRe = /"([^"]+)"/g;
  let hit;
  while ((hit = itemRe.exec(m[1])) !== null) {
    flags.push(hit[1]);
  }
  if (flags.length === 0) {
    throw new Error('Empty wasm-opt flag list in Cargo.toml');
  }
  return flags;
}

function findWasmOpt() {
  const exe = process.platform === 'win32' ? 'wasm-opt.exe' : 'wasm-opt';
  const probe = spawnSync(exe, ['--version'], { stdio: 'ignore' });
  if (probe.status === 0) return exe;

  const cacheRoots = [];
  if (process.env.LOCALAPPDATA) cacheRoots.push(path.join(process.env.LOCALAPPDATA, '.wasm-pack'));
  cacheRoots.push(path.join(os.homedir(), '.cache', '.wasm-pack'));
  cacheRoots.push(path.join(os.homedir(), 'Library', 'Caches', '.wasm-pack'));

  for (const dir of cacheRoots) {
    if (!fs.existsSync(dir)) continue;
    const entries = fs
      .readdirSync(dir)
      .filter((entry) => entry.startsWith('wasm-opt-'))
      .sort((a, b) => b.localeCompare(a, undefined, { numeric: true }));
    for (const entry of entries) {
      const cand = path.join(dir, entry, 'bin', exe);
      if (fs.existsSync(cand) && spawnSync(cand, ['--version'], { stdio: 'ignore' }).status === 0) {
        return cand;
      }
    }
  }
  return null;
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

try {
  const { mode, requireWasmOpt } = parseArgs(process.argv.slice(2));
  const wpArgs = ['build', '--target', 'web', '--profile', 'wasm-release', '--no-opt'];
  if (mode) wpArgs.push('--mode', mode);
  wpArgs.push('--', '--locked');

  console.log(`[build_wasm] wasm-pack ${wpArgs.join(' ')}`);
  runStep('wasm-pack', wpArgs);

  const wasmOptFlags = readWasmOptFlags();
  const wasmOptBin = findWasmOpt();
  if (wasmOptBin) {
    const tmpOut = `${PKG_WASM}.opt.${process.pid}.${Date.now()}.tmp`;
    console.log(`[build_wasm] ${wasmOptBin} ${wasmOptFlags.join(' ')} ${path.relative(ROOT, PKG_WASM)}`);
    try {
      runStep(wasmOptBin, [...wasmOptFlags, PKG_WASM, '-o', tmpOut]);
      fs.renameSync(tmpOut, PKG_WASM);
    } finally {
      try { fs.rmSync(tmpOut, { force: true }); } catch (_) { /* ignore */ }
    }
  } else if (requireWasmOpt) {
    const err = new Error('[build_wasm] ERROR: wasm-opt not found (required by --require-wasm-opt)');
    err.exitCode = 1;
    throw err;
  } else {
    console.warn('[build_wasm] WARN: wasm-opt not found on PATH or wasm-pack cache; skipping binaryen pass.');
  }

  runStep(process.execPath, ['--check', PKG_JS]);
  const bytes = fs.statSync(PKG_WASM).size;
  console.log(`[build_wasm] OK: ${path.relative(ROOT, PKG_WASM)} (${(bytes / 1024).toFixed(1)} KiB)`);
} catch (err) {
  if (!err || !err.quiet) {
    console.error(err && err.message ? err.message : err);
  }
  process.exit(err && Number.isInteger(err.exitCode) ? err.exitCode : 1);
}
