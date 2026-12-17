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
export const MAX_WASM_BUDGET_BYTES = 2600 * 1024; // 2.54 MiB soft/CI size budget for optimized SIMD128 binary
const ALLOWED_OPT_LEVEL_RE = /^-O[0-4sz]?$/;
const ALLOWED_FEATURE_FLAG_RE = /^--(?:enable|disable)-[a-z0-9-]+$/;
const ALLOWED_NUMERIC_TUNING_RE = /^--(?:shrink-level|optimize-level)=[0-4]$/;
const ALLOWED_WASM_OPT_FLAGS = new Set([
  '--strip-debug',
  '--strip-dwarf',
  '--strip-producers',
  '--strip-target-features',
  '--vacuum',
  '--dce',
  '--inlining',
  '--inlining-optimizing',
  '--converge',
  '--low-memory-unused',
  '--zero-filled-memory',
  '--fast-math',
  '--traps-never-happen',
  '--debuginfo',
  '-g',
  '--all-features',
  '--mvp-features',
]);
const PKG_OUTPUT_FILES = [
  'qca_spacetime_lab_bg.wasm',
  'qca_spacetime_lab.js',
  'qca_spacetime_lab.d.ts',
  'qca_spacetime_lab_bg.wasm.d.ts',
  'package.json',
  'README.md',
  'LICENSE',
  '.gitignore',
];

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
    if (typeof flag !== 'string' || flag.length === 0) {
      throw new Error(`Invalid wasm-opt flag in Cargo.toml: ${JSON.stringify(flag)}`);
    }
    const allowed = ALLOWED_OPT_LEVEL_RE.test(flag)
      || ALLOWED_FEATURE_FLAG_RE.test(flag)
      || ALLOWED_NUMERIC_TUNING_RE.test(flag)
      || ALLOWED_WASM_OPT_FLAGS.has(flag);
    if (!allowed) {
      throw new Error(`Disallowed wasm-opt flag in Cargo.toml (not in allowlist): ${JSON.stringify(flag)}`);
    }
  }
  return flags;
}

function parseTomlStringArray(src) {
  const s = src.trim();
  if (!s.startsWith('[')) {
    throw new Error('Expected TOML array starting with "["');
  }
  const items = [];
  let i = 1;
  const n = s.length;
  const skipWs = () => {
    while (i < n && /\s/.test(s[i])) i++;
  };
  let expectItemOrEnd = true;
  while (i < n) {
    skipWs();
    if (i >= n) {
      throw new Error('Unterminated TOML array in Cargo.toml');
    }
    const ch = s[i];
    if (ch === ']') {
      i++;
      skipWs();
      if (i !== n) {
        throw new Error(`Unexpected trailing tokens after TOML array: ${JSON.stringify(s.slice(i))}`);
      }
      return items;
    }
    if (!expectItemOrEnd) {
      if (ch !== ',') {
        throw new Error(`Expected "," or "]" in TOML array at offset ${i}`);
      }
      i++;
      expectItemOrEnd = true;
      continue;
    }
    if (ch === '"') {
      i++;
      let val = '';
      let closed = false;
      while (i < n) {
        const c = s[i++];
        if (c === '\\') {
          if (i >= n) throw new Error('Unterminated escape in TOML string');
          val += s[i++];
        } else if (c === '"') {
          closed = true;
          break;
        } else {
          val += c;
        }
      }
      if (!closed) throw new Error('Unterminated double-quoted string in TOML array');
      items.push(val);
      expectItemOrEnd = false;
    } else if (ch === "'") {
      i++;
      let val = '';
      let closed = false;
      while (i < n) {
        const c = s[i++];
        if (c === "'") {
          closed = true;
          break;
        }
        val += c;
      }
      if (!closed) throw new Error('Unterminated single-quoted string in TOML array');
      items.push(val);
      expectItemOrEnd = false;
    } else {
      throw new Error(`Expected quoted string in TOML wasm-opt array at offset ${i}: ${JSON.stringify(s.slice(i, i + 16))}`);
    }
  }
  throw new Error('Unterminated TOML array in Cargo.toml');
}

function hasUnquotedClosingBracket(src) {
  let quote = null;
  let escaped = false;
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (quote === '"') {
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === '"') quote = null;
    } else if (quote === "'") {
      if (ch === "'") quote = null;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === ']') {
      return true;
    }
  }
  return false;
}

export function parseTomlWasmOptFlags(tomlText) {
  const lines = String(tomlText).split(/\r?\n/);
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
        if (hasUnquotedClosingBracket(arraySrc)) break;
      }
    } else {
      arraySrc += ` ${line}`;
      if (hasUnquotedClosingBracket(arraySrc)) break;
    }
  }
  if (!collecting) {
    throw new Error('Could not find wasm-opt flags in [package.metadata.wasm-pack.profile.release] of Cargo.toml');
  }
  return validateWasmOptFlags(parseTomlStringArray(arraySrc));
}

function readWasmOptFlags() {
  return parseTomlWasmOptFlags(fs.readFileSync(CARGO_TOML, 'utf8'));
}

const WIN_CMD_SCRIPT_RE = /\.(?:cmd|bat)$/i;
const WIN_CMD_UNSAFE_RE = /[&|<>^%!"\x00-\x1f\x7f]/;

/**
 * Prepares a safe `spawnSync` invocation across platforms.
 * On Windows (Node >= 18.20.2 / CVE-2024-27980), launching `.cmd`/`.bat` directly via
 * `spawnSync` without a shell fails with `EINVAL`. Prefer a sibling `.exe` when present;
 * otherwise validate every token against `cmd.exe` metacharacters and invoke `ComSpec`
 * with `/d /s /c` and `windowsVerbatimArguments: true` (never blind `shell: true`).
 */
export function prepareSpawnInvocation(cmd, args = [], opts = {}) {
  const {
    platform = process.platform,
    env = process.env,
    existsSync = fs.existsSync,
  } = opts;
  if (typeof cmd !== 'string' || !cmd.length) {
    throw new Error('Refusing empty command for spawn');
  }
  const argList = Array.from(args, (a) => String(a));
  if (platform === 'win32' && WIN_CMD_SCRIPT_RE.test(cmd)) {
    const siblingExe = cmd.replace(WIN_CMD_SCRIPT_RE, '.exe');
    const hasDirSep = path.isAbsolute(siblingExe) || siblingExe.includes('\\') || siblingExe.includes('/');
    if (hasDirSep && siblingExe !== cmd && existsSync(siblingExe)) {
      return { command: siblingExe, args: argList, options: {} };
    }
    const tokens = [cmd, ...argList];
    const quoted = tokens.map((tok) => {
      if (WIN_CMD_UNSAFE_RE.test(tok)) {
        throw new Error(`Refusing unsafe cmd.exe metacharacter in argument: ${tok}`);
      }
      if (tok.length === 0) return '""';
      if (/[\s(),;=]/.test(tok)) {
        if (tok.endsWith('\\')) {
          throw new Error(`Refusing unsafe trailing backslash in Windows cmd argument: ${tok}`);
        }
        return `"${tok}"`;
      }
      return tok;
    });
    const comspec = env.ComSpec || env.COMSPEC || 'cmd.exe';
    return {
      command: comspec,
      args: ['/d', '/s', '/c', `"${quoted.join(' ')}"`],
      options: { windowsVerbatimArguments: true },
    };
  }
  return { command: cmd, args: argList, options: {} };
}

function spawnSafe(cmd, args, spawnOpts) {
  const inv = prepareSpawnInvocation(cmd, args);
  return spawnSync(inv.command, inv.args, { ...spawnOpts, ...inv.options });
}

function probeWasmOptVersion(bin) {
  let res;
  try {
    res = spawnSafe(bin, ['--version'], { cwd: ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] });
  } catch (_) {
    return null;
  }
  if (res.error || res.status !== 0) return null;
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

export function isExistingRegularFile(targetPath) {
  let st;
  try {
    st = fs.statSync(targetPath);
  } catch (_) {
    return false;
  }
  return st.isFile();
}

export function findWasmOpt() {
  const candidates = [];
  const envBin = process.env.WASM_OPT ? String(process.env.WASM_OPT).trim() : '';
  // Use fs.statSync (follows symlinks) for explicit input WASM_OPT paths so Homebrew/Nix/Scoop/WinGet
  // shims work, while output destinations (pkg/) still strictly enforce fs.lstatSync via assertNotSymlink.
  if (envBin && isExistingRegularFile(envBin)) {
    const envVer = probeWasmOptVersion(envBin);
    if (envVer !== null) {
      const envCand = { cand: envBin, ver: envVer, mtimeMs: Number.MAX_SAFE_INTEGER, fromPath: true };
      if (envVer >= MIN_WASM_OPT_VERSION) return envCand;
      candidates.push(envCand);
    }
  }
  const pathExes = process.platform === 'win32' ? ['wasm-opt.exe', 'wasm-opt.cmd'] : ['wasm-opt'];
  for (const exe of pathExes) {
    const pathVer = probeWasmOptVersion(exe);
    if (pathVer !== null) {
      const pathCand = { cand: exe, ver: pathVer, mtimeMs: Number.MAX_SAFE_INTEGER, fromPath: true };
      if (pathVer >= MIN_WASM_OPT_VERSION) {
        // Honor explicit PATH binary (e.g. SHA-256-verified Binaryen in CI) without probing cache dirs.
        return pathCand;
      }
      candidates.push(pathCand);
    }
  }
  const exe = process.platform === 'win32' ? 'wasm-opt.exe' : 'wasm-opt';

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

function writeAtomicText(targetPath, content) {
  assertNotSymlink(targetPath);
  const tmpDir = fs.mkdtempSync(path.join(path.dirname(targetPath), '.wasm-js-'));
  const tmpOut = path.join(tmpDir, path.basename(targetPath));
  try {
    fs.writeFileSync(tmpOut, content, 'utf8');
    renameWithRetry(tmpOut, targetPath);
  } finally {
    try { fs.rmSync(tmpDir, { recursive: true, force: true }); } catch (_) { /* ignore */ }
  }
}

/**
 * Injects deterministic use-after-free (`__wbg_ptr === 0`) and self-aliasing guards into
 * wasm-bindgen's generated JS glue for cross-Universe methods (`copy_field_from`,
 * `copy_em_from`, `copy_gauge_from`, `add_field_from`, and read-only distance methods).
 * Prevents `WasmRefCell::borrow_mut()` / `RefFromWasmAbi::assert_not_null` panics from
 * permanently bricking the WASM module under `panic = "abort"`.
 */
export function patchWasmSelfAliasGuards(jsSrc) {
  if (typeof jsSrc !== 'string' || !jsSrc.length) {
    throw new Error('Empty wasm-bindgen JS glue source');
  }
  let out = jsSrc;
  const uafGuard = `if (this.__wbg_ptr === 0 || other.__wbg_ptr === 0) throw new Error('Use-after-free on QuantumSpacetimeUniverse handle');`;
  const noopMethods = ['copy_field_from', 'copy_em_from', 'copy_gauge_from'];
  for (const name of noopMethods) {
    const re = new RegExp(
      `(${name}\\(other\\) \\{\\r?\\n)(\\s*)_assertClass\\(other, QuantumSpacetimeUniverse\\);(\\r?\\n)(\\s*wasm\\.quantumspacetimeuniverse_${name}\\(this\\.__wbg_ptr, other\\.__wbg_ptr\\);)`,
    );
    const alreadyRe = new RegExp(`${name}\\(other\\)[\\s\\S]{0,360}other\\.__wbg_ptr === this\\.__wbg_ptr`);
    if (alreadyRe.test(out)) continue;
    if (!re.test(out)) {
      throw new Error(`Could not locate wasm-bindgen shim for ${name} to inject self-alias guard`);
    }
    const guardMarker = `if (other === this || other.__wbg_ptr === this.__wbg_ptr) return;`;
    out = out.replace(
      re,
      `$1$2_assertClass(other, QuantumSpacetimeUniverse);$3$2${uafGuard}$3$2${guardMarker}$3$4`,
    );
  }

  const addRe = /(add_field_from\(other, dx, dy, dz, phase\) \{\r?\n)(\s*)_assertClass\(other, QuantumSpacetimeUniverse\);(\r?\n)(\s*wasm\.quantumspacetimeuniverse_add_field_from\(this\.__wbg_ptr, other\.__wbg_ptr, dx, dy, dz, phase\);)/;
  const alreadyAddRe = /add_field_from\(other, dx, dy, dz, phase\)[\s\S]{0,420}quantumspacetimeuniverse_add_self_shifted/;
  if (!alreadyAddRe.test(out)) {
    if (!addRe.test(out)) {
      throw new Error('Could not locate wasm-bindgen shim for add_field_from to inject self-alias guard');
    }
    out = out.replace(
      addRe,
      `$1$2_assertClass(other, QuantumSpacetimeUniverse);$3$2${uafGuard}$3$2if (other === this || other.__wbg_ptr === this.__wbg_ptr) {$3$2    wasm.quantumspacetimeuniverse_add_self_shifted(this.__wbg_ptr, dx, dy, dz, phase);$3$2    return;$3$2}$3$4`,
    );
  }

  // Defense-in-depth UAF guard on read-only cross-Universe distance methods when present in full glue.
  const roCrossMethods = [
    'plaquette_distance',
    'sm_density_distance',
    'spinor_density_distance',
  ];
  for (const name of roCrossMethods) {
    const alreadyRoRe = new RegExp(`${name}\\(other\\)[\\s\\S]{0,280}other\\.__wbg_ptr === 0`);
    if (alreadyRoRe.test(out)) continue;
    const roRe = new RegExp(
      `(${name}\\(other\\) \\{\\r?\\n)(\\s*)_assertClass\\(other, QuantumSpacetimeUniverse\\);(\\r?\\n)(\\s*const ret = wasm\\.quantumspacetimeuniverse_${name}\\(this\\.__wbg_ptr, other\\.__wbg_ptr\\);)`,
    );
    if (roRe.test(out)) {
      out = out.replace(
        roRe,
        `$1$2_assertClass(other, QuantumSpacetimeUniverse);$3$2${uafGuard}$3$4`,
      );
    }
  }
  return out;
}

/**
 * Atomically promotes `stageDir` into `targetDir` via a sibling `backupDir`.
 * Removes `backupDir` ONLY after `stageDir` has been promoted into `targetDir`.
 * If promotion fails and rollback of `backupDir -> targetDir` also fails, `backupDir`
 * is intentionally preserved on disk so the previous working `pkg/` is never destroyed.
 */
export function swapDirectoriesAtomic(stageDir, targetDir, opts = {}) {
  const {
    backupDir = path.join(path.dirname(targetDir), `.pkg-backup-${process.pid}-${Date.now()}`),
    existsSync = fs.existsSync,
    renameFn = renameWithRetry,
    rmFn = (p) => fs.rmSync(p, { recursive: true, force: true }),
    onRollbackFailed = null,
  } = opts;
  let activeBackup = null;
  let promoted = false;
  if (existsSync(targetDir)) {
    renameFn(targetDir, backupDir);
    activeBackup = backupDir;
  }
  try {
    renameFn(stageDir, targetDir);
    promoted = true;
  } catch (swapErr) {
    if (activeBackup && existsSync(activeBackup) && !existsSync(targetDir)) {
      try {
        renameFn(activeBackup, targetDir);
        activeBackup = null;
      } catch (rollbackErr) {
        swapErr.preservedBackupDir = activeBackup;
        swapErr.rollbackError = rollbackErr;
        if (typeof onRollbackFailed === 'function') {
          onRollbackFailed(activeBackup, rollbackErr);
        }
      }
    }
    throw swapErr;
  } finally {
    if (promoted && activeBackup) {
      try { rmFn(activeBackup); } catch (_) { /* ignore */ }
    }
  }
  return { promoted, backupDir: activeBackup };
}

export function runStep(cmd, args, opts = {}) {
  const spawnOpts = { cwd: opts.cwd || ROOT, stdio: opts.stdio || 'inherit' };
  let res = spawnSafe(cmd, args, spawnOpts);
  if (
    res.error
    && res.error.code === 'ENOENT'
    && process.platform === 'win32'
    && !/\.[a-z0-9]+$/i.test(cmd)
    && ((!cmd.includes('/') && !cmd.includes('\\')) || isExistingRegularFile(`${cmd}.cmd`))
  ) {
    res = spawnSafe(`${cmd}.cmd`, args, spawnOpts);
  }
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
  let stageDir = null;
  let backupDir = null;
  let promoted = false;
  try {
    const { mode, requireWasmOpt } = parseArgs(process.argv.slice(2));
    // Validate Cargo.toml flags and resolve wasm-opt BEFORE compiling so bad configs fail fast
    // without touching pkg/ or wasting a full release build.
    const wasmOptFlags = readWasmOptFlags();
    const wasmOptInfo = findWasmOpt();
    const canOptimize = Boolean(wasmOptInfo && wasmOptInfo.ver >= MIN_WASM_OPT_VERSION);
    if (requireWasmOpt && !canOptimize) {
      const foundDesc = wasmOptInfo ? `found version ${wasmOptInfo.ver} < ${MIN_WASM_OPT_VERSION}` : 'not found';
      const err = new Error(`[build_wasm] ERROR: wasm-opt >= ${MIN_WASM_OPT_VERSION} required (${foundDesc})`);
      err.exitCode = 1;
      throw err;
    }

    // Refuse symlink/junction destinations BEFORE invoking wasm-pack so no output file can escape pkg/
    const pkgDir = path.dirname(PKG_WASM);
    assertNotSymlink(path.dirname(PKG_WASM));
    for (const fileName of PKG_OUTPUT_FILES) {
      assertNotSymlink(path.join(pkgDir, fileName));
    }

    // Stage the entire build outside pkg/ on the same filesystem so any failure leaves pkg/ intact.
    stageDir = fs.mkdtempSync(path.join(ROOT, '.pkg-stage-'));
    const wpArgs = ['build', '--target', 'web', '--profile', 'wasm-release', '--no-opt', '--out-dir', stageDir];
    if (mode) wpArgs.push('--mode', mode);
    wpArgs.push('--', '--locked');

    console.log(`[build_wasm] wasm-pack ${wpArgs.join(' ')}`);
    runStep('wasm-pack', wpArgs);

    const stagedWasm = path.join(stageDir, path.basename(PKG_WASM));
    const stagedJs = path.join(stageDir, path.basename(PKG_JS));

    const rawJs = fs.readFileSync(stagedJs, 'utf8');
    const patchedJs = patchWasmSelfAliasGuards(rawJs);
    if (patchedJs !== rawJs) {
      writeAtomicText(stagedJs, patchedJs);
    }

    if (canOptimize) {
      assertNotSymlink(stagedWasm);
      const tmpDir = fs.mkdtempSync(path.join(stageDir, '.wasm-opt-'));
      const tmpOut = path.join(tmpDir, 'out.wasm');
      console.log(`[build_wasm] ${wasmOptInfo.cand} (v${wasmOptInfo.ver}) ${wasmOptFlags.join(' ')} ${path.relative(ROOT, stagedWasm)}`);
      try {
        runStep(wasmOptInfo.cand, [...wasmOptFlags, stagedWasm, '-o', tmpOut]);
        renameWithRetry(tmpOut, stagedWasm);
      } finally {
        try { fs.rmSync(tmpDir, { recursive: true, force: true }); } catch (_) { /* ignore */ }
      }
    } else if (wasmOptInfo) {
      console.warn(`[build_wasm] WARN: wasm-opt version ${wasmOptInfo.ver} < ${MIN_WASM_OPT_VERSION}; skipping binaryen pass.`);
    } else {
      console.warn('[build_wasm] WARN: wasm-opt not found on PATH or wasm-pack cache; skipping binaryen pass.');
    }

    runStep(process.execPath, ['--check', stagedJs]);
    const wasmBytes = fs.readFileSync(stagedWasm);
    if (!WebAssembly.validate(wasmBytes)) {
      const err = new Error(`[build_wasm] ERROR: ${path.relative(ROOT, stagedWasm)} failed WebAssembly.validate()`);
      err.exitCode = 1;
      throw err;
    }
    if ((canOptimize || requireWasmOpt) && wasmBytes.length > MAX_WASM_BUDGET_BYTES) {
      const err = new Error(
        `[build_wasm] ERROR: ${path.relative(ROOT, PKG_WASM)} (${(wasmBytes.length / 1024).toFixed(1)} KiB) exceeds size budget (${(MAX_WASM_BUDGET_BYTES / 1024).toFixed(1)} KiB)`,
      );
      err.exitCode = 1;
      throw err;
    }

    // Promote the entire validated staging directory atomically into pkg/ so consumers never observe
    // a mixed old .wasm + new .js pair. Preserve backupDir on failed rollback instead of deleting it.
    assertNotSymlink(pkgDir);
    backupDir = path.join(ROOT, `.pkg-backup-${process.pid}-${Date.now()}`);
    swapDirectoriesAtomic(stageDir, pkgDir, {
      backupDir,
      onRollbackFailed(preservedPath, rollbackErr) {
        console.error(
          `[build_wasm] ERROR: Failed to roll back ${path.relative(ROOT, preservedPath)} -> pkg/: ${rollbackErr?.message || rollbackErr}. `
          + `Preserving backup at ${preservedPath} for manual recovery.`,
        );
      },
    });
    stageDir = null;
    promoted = true;

    console.log(
      `[build_wasm] OK: ${path.relative(ROOT, PKG_WASM)} (${(wasmBytes.length / 1024).toFixed(1)} / ${(MAX_WASM_BUDGET_BYTES / 1024).toFixed(1)} KiB budget, valid=true)`,
    );
  } catch (err) {
    if (!err || !err.quiet) {
      console.error(err && err.message ? err.message : err);
    }
    process.exitCode = err && Number.isInteger(err.exitCode) ? err.exitCode : 1;
  } finally {
    if (stageDir) {
      try { fs.rmSync(stageDir, { recursive: true, force: true }); } catch (_) { /* ignore */ }
    }
    if (promoted && backupDir) {
      try { fs.rmSync(backupDir, { recursive: true, force: true }); } catch (_) { /* ignore */ }
    }
  }
}

function isDirectEntry() {
  if (!process.argv[1]) return false;
  try {
    return fs.realpathSync(fileURLToPath(import.meta.url)) === fs.realpathSync(path.resolve(process.argv[1]));
  } catch (_) {
    return import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;
  }
}

if (isDirectEntry()) {
  main();
}
