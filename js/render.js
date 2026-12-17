// Layer 5: Canvas rendering, diagnostic charts, vector overlays, and main animation loop.

import {
  safeDpr,
} from './utils.js';
import {
  bi,
  tr,
} from './i18n.js';
import {
  drawAxes,
  drawAutoSpec,
} from './plots.js';
import {
  S,
  vctx,
  overlay,
  octx,
  diag,
  dctx,
  markDirty,
  markLiveDirty,
  registerFrameWake,
  isBusy,
  f32view,
  haltWithFatalError,
  ensureViews,
  resizeDiag,
  applyPointer,
  drawVortexRings,
} from './state.js';
import {
  phase9Frame,
  phase9Diag,
} from './pair-lab.js';
import {
  phase7Overlay,
  phase7Frame,
  phase11Diag,
  phase11Overlay,
} from './phases.js';
import {
  refreshAnalysis,
  updateHUD,
  updateInspector,
  updatePopulation,
} from './hud.js';

export function drawDiag() {
  if (!S.u || !diag || !dctx) return;
  if (!(diag.width > 0 && diag.height > 0)) {
    resizeDiag();
    if (!(diag.width > 0 && diag.height > 0)) return;
  }
  const W = diag.width;
  const H = diag.height;
  const dpr = safeDpr();
  dctx.clearRect(0, 0, W, H);
  dctx.font = `${11 * dpr}px system-ui`;
  const pad = 8 * dpr;
  const half = Math.max(10, (W - 3 * pad) / 2);
  const ph = Math.max(10, H - 2 * pad);
  const topBand = 34 * dpr;
  const plotH = Math.max(10, ph - topBand);

  drawAxes(dctx, pad, pad, half, ph, tr('diag_ipr_title'));
  if (S.hist.length > 1) {
    let imaxRaw = 2;
    let nmaxRaw = 1;
    for (const h of S.hist) {
      if (Number.isFinite(h.ipr) && h.ipr > imaxRaw) imaxRaw = h.ipr;
      if (Number.isFinite(h.n) && h.n > nmaxRaw) nmaxRaw = h.n;
    }
    const imax = imaxRaw * 1.1;
    const nmax = nmaxRaw * 1.1;
    const X = (i) => pad + i / (S.hist.length - 1) * half;
    dctx.strokeStyle = '#6cb6ff';
    dctx.lineWidth = 1.5 * dpr;
    dctx.beginPath();
    let penDown = false;
    for (let i = 0; i < S.hist.length; i++) {
      const v = S.hist[i].ipr;
      if (!Number.isFinite(v)) {
        penDown = false;
        continue;
      }
      const y = pad + topBand + (1 - v / imax) * plotH;
      if (penDown) dctx.lineTo(X(i), y);
      else {
        dctx.moveTo(X(i), y);
        penDown = true;
      }
    }
    dctx.stroke();
    dctx.strokeStyle = '#f0883e';
    dctx.beginPath();
    penDown = false;
    for (let i = 0; i < S.hist.length; i++) {
      const v = S.hist[i].n;
      if (!Number.isFinite(v)) {
        penDown = false;
        continue;
      }
      const y = pad + topBand + (1 - v / nmax) * plotH;
      if (penDown) dctx.lineTo(X(i), y);
      else {
        dctx.moveTo(X(i), y);
        penDown = true;
      }
    }
    dctx.stroke();
    const iy = pad + topBand + (1 - (1 + 1 / S.nc) / imax) * plotH;
    dctx.setLineDash([4 * dpr, 4 * dpr]);
    dctx.strokeStyle = '#7d8796';
    dctx.beginPath();
    dctx.moveTo(pad, iy);
    dctx.lineTo(pad + half, iy);
    dctx.stroke();
    dctx.setLineDash([]);
    const iprLbl = tr('ipr_max') + imax.toFixed(1);
    const solLbl = tr('sol_max') + Math.round(nmax / 1.1);
    dctx.fillStyle = '#6cb6ff';
    dctx.fillText(iprLbl, pad + 6 * dpr, pad + 28 * dpr);
    const solX = pad + 18 * dpr + dctx.measureText(iprLbl).width;
    dctx.fillStyle = '#f0883e';
    if (solX + dctx.measureText(solLbl).width <= pad + half - 4 * dpr) {
      dctx.fillText(solLbl, solX, pad + 28 * dpr);
    } else {
      dctx.fillText(solLbl, pad + 6 * dpr, pad + 42 * dpr);
    }
  }

  const x1 = 2 * pad + half;
  if (phase11Diag(x1, pad, half, ph)) return;
  if (phase9Diag(x1, pad, half, ph)) return;
  if (S.autoSpec) {
    drawAutoSpec(dctx, x1, pad, half, ph, S.autoSpec);
    return;
  }
  drawAxes(dctx, x1, pad, half, ph, tr('diag_pk_title'));
  const supportsPowerSpectrum = S.scenario === 0 || S.scenario === 1
    || (S.scenario === 10 && (!S.an || S.an.setup === 2 || S.an.setup === 3));
  if (!supportsPowerSpectrum) {
    dctx.fillStyle = '#8b95a7';
    dctx.fillText(bi('— (no aplica en este escenario)', '— (N/A in this scenario)'), x1 + 6 * dpr, pad + 28 * dpr);
    return;
  }
  const specStep = S.u.time_step();
  if (S.spectrumDirty || specStep !== S.lastSpectrumStep) {
    S.u.compute_power_spectrum();
    S.lastSpectrumStep = specStep;
    S.spectrumDirty = false;
  }
  const len = S.u.spectrum_len();
  if (len > 1) {
    const sp = f32view(S.u.spectrum_ptr(), len);
    const dk = S.u.spectrum_dk();
    const kmax = len * dk;
    let lmin = Infinity;
    let lmax = -Infinity;
    const logs = [];
    for (let b = 1; b < len; b++) {
      const v = sp[b] > 0 ? Math.log10(sp[b]) : NaN;
      logs.push(v);
      if (Number.isFinite(v)) {
        lmin = Math.min(lmin, v);
        lmax = Math.max(lmax, v);
      }
    }
    if (Number.isFinite(lmin) && kmax > 0) {
      if (lmax - lmin < 1) lmax = lmin + 1;
      dctx.strokeStyle = '#c3e88d';
      dctx.lineWidth = 1.5 * dpr;
      dctx.beginPath();
      let started = false;
      logs.forEach((v, i) => {
        if (!Number.isFinite(v)) {
          started = false;
          return;
        }
        const x = x1 + (i + 1) * dk / kmax * half;
        const y = pad + ph - (v - lmin) / (lmax - lmin) * Math.max(1, ph - 20 * dpr);
        if (started) dctx.lineTo(x, y);
        else { dctx.moveTo(x, y); started = true; }
      });
      dctx.stroke();
    }
    const rho = S.u.total_norm() / (S.W * S.H * S.D);
    const gVal = S.u.g();
    const emax = S.u.e_max();
    if (gVal > 0 && rho > 0 && kmax > 0) {
      const ks = Math.sqrt(2 * S.u.effective_mass() * rho * gVal) / (1 + rho / emax);
      if (Number.isFinite(ks) && ks >= 0 && ks <= kmax) {
        const x = x1 + ks / kmax * half;
        dctx.save();
        dctx.beginPath();
        dctx.rect(x1, pad, half, ph);
        dctx.clip();
        dctx.strokeStyle = '#ff7b72';
        dctx.lineWidth = 1 * dpr;
        dctx.beginPath();
        dctx.moveTo(x, pad + 18 * dpr);
        dctx.lineTo(x, pad + ph);
        dctx.stroke();
        const kLbl = `k* = ${ks.toFixed(3)}`;
        const lw = dctx.measureText(kLbl).width;
        const tx = (x + 4 * dpr + lw > x1 + half - 2 * dpr) ? Math.max(x1 + 2 * dpr, x - lw - 4 * dpr) : x + 4 * dpr;
        dctx.fillStyle = '#ff7b72';
        dctx.fillText(kLbl, tx, pad + 30 * dpr);
        dctx.restore();
      }
    }
    dctx.fillStyle = '#8b95a7';
    dctx.fillText(`k (0 … ${kmax.toFixed(2)})`, x1 + half - 90 * dpr, pad + ph - 4 * dpr);
  }
}

export function drawOverlay() {
  if (!S.u || !overlay || !octx) return;
  const W = overlay.width;
  const H = overlay.height;
  if (!(W > 0 && H > 0)) return;
  const dpr = safeDpr();
  octx.clearRect(0, 0, W, H);
  const sx = W / S.W;
  const sy = H / S.H;
  if (S.inspectId !== null) {
    const s = S.sol.find((o) => o.id === S.inspectId);
    if (s) {
      const rad = Math.max(6, 2 * s.rg + 2);
      octx.strokeStyle = '#ffffff';
      octx.lineWidth = 2 * dpr;
      octx.beginPath();
      octx.ellipse((s.x + 0.5) * sx, (s.y + 0.5) * sy, rad * sx, rad * sy, 0, 0, 2 * Math.PI);
      octx.stroke();
    }
  }
  if (S.u.em_mode() !== 0 && S.u.em_markers_len() > 0) {
    const nm = S.u.em_markers_len();
    const mk = f32view(S.u.em_markers_ptr(), 3 * nm);
    for (let k = 0; k < nm; k++) {
      const x = mk[3 * k];
      const y = mk[3 * k + 1];
      const t = mk[3 * k + 2];
      octx.lineWidth = 2 * dpr;
      octx.strokeStyle = Math.abs(t) === 2 ? (t > 0 ? '#ff7b72' : '#6cb6ff') : (t > 0 ? '#f2cc60' : '#8b95a7');
      octx.beginPath();
      octx.arc(x * sx, y * sy, 6 * dpr, 0, 2 * Math.PI);
      octx.stroke();
    }
  }
  if (S.u.higgs_mode() === 1 && S.hvort) {
    drawVortexRings(octx, S.hvort, sx, sy, dpr);
  }
  if (S.scenario === 1) {
    drawVortexRings(octx, S.vort, sx, sy, dpr);
  }
  phase7Overlay(sx, sy, dpr);
  phase11Overlay(sx, sy, dpr);
  if (S.shiftDrag) {
    const d = S.shiftDrag;
    octx.strokeStyle = '#f2cc60';
    octx.lineWidth = 2 * dpr;
    octx.beginPath();
    octx.moveTo(d.x0 * sx, d.y0 * sy);
    octx.lineTo(d.x1 * sx, d.y1 * sy);
    octx.stroke();
  }
}


// ---------------------------------------------------------------- main animation loop (H-3, H-4, M-13)
function isStaticBatchEngine() {
  return Boolean(S.scenario === 10 && S.an && (S.an.setup === 1 || S.an.setup === 4));
}

export function shouldKeepLoopRunning() {
  if (S.crashed || !S.u) return false;
  if (typeof document !== 'undefined' && document.hidden) return false;
  if (isBusy()) return Boolean(S.dirty || S.overlayDirty);
  const activeRun = !S.paused && !isStaticBatchEngine();
  return Boolean(activeRun || S.pointer || S.dirty || S.overlayDirty || S.diagDirty || S.diagPending || S.spectrumPending);
}

export function scheduleFrame() {
  if (S.rafId !== null || S.crashed || !S.u) return;
  if (typeof document !== 'undefined' && document.hidden) return;
  if (typeof requestAnimationFrame !== 'function') return;
  if (!shouldKeepLoopRunning()) return;
  S.lastT = performance.now();
  S.rafId = requestAnimationFrame(frame);
}

registerFrameWake(scheduleFrame);

/** Advances the simulation by `steps` steps, updating relaxation countdown and phase frame hooks. */
export function stepSimulation(steps = 1) {
  if (!S.u || S.crashed) return false;
  const n = Math.max(1, Math.floor(steps));
  const r = typeof S.u.step_n === 'function' ? S.u.step_n(n) : (S.u.step(), 1);
  const ran = (typeof r === 'number' && Number.isFinite(r) && r >= 0) ? r : n;
  const advanced = ran > 0;
  if (S.relaxLeft > 0 && ran > 0) {
    S.relaxLeft -= ran;
    if (S.relaxLeft <= 0) {
      S.relaxLeft = 0;
      if (typeof S.u.set_relaxation === 'function') S.u.set_relaxation(0);
    }
  }
  phase7Frame(advanced);
  phase9Frame();
  return advanced;
}

export function frame(now) {
  S.rafId = null;
  if (S.crashed) return;
  try {
    if (!S.u) return;
    const dt = now - S.lastT;
    S.lastT = now;

    let advanced = false;
    if (!isBusy()) {
      if (applyPointer()) markLiveDirty();
      if (!S.paused && !isStaticBatchEngine()) {
        advanced = stepSimulation(S.spf);
      } else {
        phase7Frame(false);
        phase9Frame();
      }
    }

    if (advanced && dt >= 0 && dt < 2000) {
      S.fpsAcc += dt;
      S.fpsFrames++;
      if (S.fpsAcc > 500) {
        S.fps = 1000 * S.fpsFrames / S.fpsAcc;
        S.fpsAcc = 0;
        S.fpsFrames = 0;
      }
    } else if (!advanced) {
      S.fpsAcc = 0;
      S.fpsFrames = 0;
    }

    const wasDirty = S.dirty;
    if (advanced || wasDirty) {
      S.u.render_rgba();
      ensureViews();
      if (vctx && S.imageData) vctx.putImageData(S.imageData, 0, 0);
      drawOverlay();
      S.dirty = false;
      S.overlayDirty = false;
    } else if (S.overlayDirty) {
      drawOverlay();
      S.overlayDirty = false;
    }

    S.frame++;
    if (!isBusy()) {
      if (advanced || S.diagDirty || S.diagPending || S.spectrumPending) {
        // When paused or on a static batch engine and no longer receiving live input
        // (`!wasDirty && !S.pointer`), flush pending diagnostics immediately on the idle frame
        // instead of spinning up to 29 empty rAF frames.
        const flushPausedIdle = Boolean((S.paused || isStaticBatchEngine()) && !wasDirty && !S.pointer && (S.diagPending || S.spectrumPending));
        if (S.diagDirty || flushPausedIdle || S.frame % 10 === 0) {
          const changed = refreshAnalysis();
          updateHUD();
          if (changed) updateInspector();
        }
        if (S.diagDirty || flushPausedIdle || S.frame % 30 === 0) {
          const step = S.u.time_step();
          if (step !== S.lastDiagStep || S.diagDirty || S.diagPending || S.spectrumPending) {
            if (S.spectrumPending) {
              S.spectrumDirty = true;
              S.spectrumPending = false;
            }
            drawDiag();
            S.lastDiagStep = step;
            S.diagDirty = false;
            S.diagPending = false;
          }
          updatePopulation();
        }
      }
    }
  } catch (err) {
    console.error('Simulation frame error:', err);
    haltWithFatalError(err);
    return;
  }

  if (shouldKeepLoopRunning() && typeof requestAnimationFrame === 'function') {
    S.rafId = requestAnimationFrame(frame);
  }
}

let visibilityBoundDoc = null;

export function bindVisibilityHandler() {
  if (typeof document === 'undefined') return;
  if (visibilityBoundDoc === document) return;
  visibilityBoundDoc = document;
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      if (S.rafId !== null) {
        cancelAnimationFrame(S.rafId);
        S.rafId = null;
      }
    } else if (!S.crashed && S.u) {
      S.lastT = performance.now();
      S.fpsAcc = 0;
      S.fpsFrames = 0;
      markDirty();
    }
  });
}
