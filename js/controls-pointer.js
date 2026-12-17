// Layer 6.5: Canvas #view pointer, keyboard, pause toggle, and coalesced resize controls.

import {
  $,
  readFinite,
  readInt,
} from './utils.js';
import { bi } from './i18n.js';
import { redrawCachedCanvas } from './plots.js';
import {
  S,
  viewCanvas,
  diag,
  markDirty,
  markLiveDirty,
  markRenderDirty,
  markOverlayDirty,
  isBusy,
  readHiggsVortices,
  showToast,
  resizeDiag,
  resizeOverlay,
  cellOf,
  depthAt,
  resetPointerState,
  paintBarrier,
  applyPointer,
} from './state.js';
import { imprintNeutral } from './universe.js';
import {
  phase7Click,
  phase7Drag,
  phase8Click,
  phase8Drag,
  phase10Click,
  phase11Click,
} from './phases.js';
import {
  refreshAnalysis,
  updateHUD,
  updateInspector,
} from './hud.js';
import { drawDiag } from './render.js';
import {
  redrawVisibleExperimentPlots,
  updatePauseLabel,
} from './lab-ui.js';

export function togglePause() {
  if (!S.u || S.crashed || isBusy()) return;
  S.paused = !S.paused;
  if (S.paused) {
    S.fps = 0;
    S.fpsAcc = 0;
    S.fpsFrames = 0;
  }
  updatePauseLabel();
  updateHUD();
  markOverlayDirty();
}

function redrawSecondaryCanvases() {
  redrawCachedCanvas($('hist'));
  redrawCachedCanvas($('pl-canvas'));
  redrawCachedCanvas($('an-canvas'));
}

/**
 * Watches `window.devicePixelRatio` changes (zoom / HiDPI monitor moves) via
 * `matchMedia('(resolution: <dpr>dppx)')` and invokes `onChange` cleanly on every change.
 */
export function watchDevicePixelRatio(onChange, win = typeof window !== 'undefined' ? window : null) {
  if (!win || typeof win.matchMedia !== 'function' || typeof onChange !== 'function') {
    return () => {};
  }
  let stopped = false;
  let currentMq = null;
  let currentHandler = null;
  const detach = () => {
    if (currentMq && currentHandler) {
      if (typeof currentMq.removeEventListener === 'function') {
        currentMq.removeEventListener('change', currentHandler);
      } else if (typeof currentMq.removeListener === 'function') {
        currentMq.removeListener(currentHandler);
      }
    }
    currentMq = null;
    currentHandler = null;
  };
  const arm = () => {
    detach();
    if (stopped) return;
    const rawDpr = Number(win.devicePixelRatio);
    const dpr = Number.isFinite(rawDpr) && rawDpr > 0 ? rawDpr : 1;
    currentMq = win.matchMedia(`(resolution: ${dpr}dppx)`);
    if (!currentMq) return;
    currentHandler = () => {
      if (stopped) return;
      onChange();
      arm();
    };
    if (typeof currentMq.addEventListener === 'function') {
      currentMq.addEventListener('change', currentHandler, { once: true });
    } else if (typeof currentMq.addListener === 'function') {
      currentMq.addListener(currentHandler);
    }
  };
  arm();
  return () => {
    stopped = true;
    detach();
  };
}

export function bindPointerAndResizeControls(setPlacement) {
  const releaseCapture = (pointerId) => {
    if (pointerId === null || pointerId === undefined) return;
    if (typeof viewCanvas.hasPointerCapture === 'function' && viewCanvas.hasPointerCapture(pointerId)) {
      try { viewCanvas.releasePointerCapture(pointerId); } catch (_) { /* ignore */ }
    }
  };
  let windowDragBound = false;
  const unbindWindowDrag = () => {
    if (!windowDragBound) return;
    windowDragBound = false;
    if (typeof window !== 'undefined' && typeof window.removeEventListener === 'function') {
      window.removeEventListener('pointerup', onPointerUp);
      window.removeEventListener('pointercancel', onPointerCancel);
      window.removeEventListener('blur', onWindowBlur);
    }
  };
  const bindWindowDrag = () => {
    if (windowDragBound) return;
    if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
      window.addEventListener('pointerup', onPointerUp);
      window.addEventListener('pointercancel', onPointerCancel);
      window.addEventListener('blur', onWindowBlur);
      windowDragBound = true;
    }
  };
  const onPointerCancel = (e) => {
    if (S.pointerId !== null && e && e.pointerId !== undefined && e.pointerId !== S.pointerId) return;
    unbindWindowDrag();
    releaseCapture(e && e.pointerId !== undefined ? e.pointerId : S.pointerId);
    resetPointerState();
  };
  const onWindowBlur = () => {
    if (S.pointerId === null && !S.shiftDrag && !S.rightDown && !S.pointer) {
      unbindWindowDrag();
      return;
    }
    const hadLiveDraw = Boolean(S.pointer || S.rightDown);
    const pid = S.pointerId;
    unbindWindowDrag();
    releaseCapture(pid);
    resetPointerState();
    if (hadLiveDraw && S.u && !S.crashed && !isBusy()) markDirty();
  };
  const onPointerUp = (e) => {
    if (S.pointerId !== null && e && e.pointerId !== undefined && e.pointerId !== S.pointerId) return;
    if (S.pointerId === null && !S.shiftDrag && !S.rightDown && !S.pointer) {
      unbindWindowDrag();
      return;
    }
    unbindWindowDrag();
    releaseCapture(e && e.pointerId !== undefined ? e.pointerId : S.pointerId);
    if (!S.u || S.crashed || isBusy()) {
      resetPointerState();
      return;
    }
    if (S.shiftDrag) {
      const d = S.shiftDrag;
      S.shiftDrag = null;
      let kx = (d.x1 - d.x0) * 0.02;
      let ky = (d.y1 - d.y0) * 0.02;
      const k = Math.hypot(kx, ky);
      if (k > 0.6) { kx *= 0.6 / k; ky *= 0.6 / k; }
      const x = Math.floor(d.x0);
      const y = Math.floor(d.y0);
      if (phase8Drag(d, kx, ky) || phase7Drag(d, kx, ky)) {
        resetPointerState();
        markDirty();
        return;
      }
      if (S.scenario === 2 && S.u.gauge_group() > 1) S.u.inject_dirac_colour_packet(d.x0, d.y0, readFinite('s-dsig', 12, 3, 60), kx, ky, readInt('inj-colour', 0, 0, 2));
      else if (S.scenario === 2) S.u.inject_dirac_packet(d.x0, d.y0, readFinite('s-dsig', 12, 3, 60), kx, ky, readInt('dirac-band', 1, -1, 1));
      else if (S.scenario === 0 && S.u.gauge_group() > 1) S.u.inject_colour_wavepacket(x, y, depthAt(x, y), readFinite('s-br', 6, 2, 20), readFinite('s-ba', 20, 1, 200) * 10, kx, ky, 0, readInt('inj-colour', 0, 0, 2));
      else if (S.scenario === 0) S.u.inject_wavepacket(x, y, depthAt(x, y), readFinite('s-br', 6, 2, 20), readFinite('s-ba', 20, 1, 200) * 10, kx, ky, 0, 0);
      markDirty();
    }
    const hadLiveDraw = Boolean(S.pointer || S.rightDown);
    resetPointerState();
    if (hadLiveDraw) markDirty();
  };
  const captureIfDragging = (pointerId) => {
    if (S.rightDown || S.shiftDrag || S.pointer) {
      S.pointerId = pointerId;
      bindWindowDrag();
      try { viewCanvas.setPointerCapture(pointerId); } catch (_) { /* ignore */ }
    } else {
      S.pointerId = null;
    }
  };

  // Canvas pointer events
  viewCanvas.addEventListener('contextmenu', (e) => e.preventDefault());
  viewCanvas.addEventListener('pointercancel', onPointerCancel);
  viewCanvas.addEventListener('lostpointercapture', (e) => {
    if (S.pointerId !== null && e.pointerId !== S.pointerId) return;
    unbindWindowDrag();
    const hadLiveDraw = Boolean(S.pointer || S.rightDown);
    resetPointerState();
    if (hadLiveDraw && S.u && !S.crashed && !isBusy()) markDirty();
  });
  const triggerPrimaryCanvasAction = (c, shiftKey, fromKeyboard = false) => {
    if (S.place) {
      const z = depthAt(c.x, c.y);
      const maxGen = S.ncol === 2 ? 3 : 8;
      if (S.place === 'tube') S.u.add_flux_tube(c.x, c.y, readFinite('s-phi', Math.PI, 0, 2 * Math.PI));
      else if (S.place === 'quark') S.u.add_static_colour_charge(c.x, c.y, z, readFinite('qamt', 600, -1e6, 1e6), readInt('inj-colour', 0, 0, 2));
      else if (S.place === 'ctube') S.u.set_colour_flux_tube(c.x, c.y, readFinite('s-ctheta', 2 * Math.PI, 0, 4 * Math.PI), readInt('cgen', 3, 1, maxGen) - 1);
      else S.u.add_static_charge(c.x, c.y, z, readFinite('chg', 10, -1e6, 1e6), 2);
      setPlacement(null);
      S.pointerId = null;
      markDirty();
      return;
    }
    if (S.scenario === 1) {
      imprintNeutral(c.fx, c.fy, shiftKey ? -1 : 1);
      showToast(bi(
        'Se ha añadido la carga opuesta en el punto antípoda: la carga total en el toro debe ser 0.',
        'Added the opposite charge at the antipodal point: total topological charge on the torus must be 0.',
      ));
      S.pointerId = null;
      return;
    }
    const allowShiftDrag = !fromKeyboard
      && shiftKey
      && S.scenario <= 6
      && S.scenario !== 5
      && !(S.scenario === 0 && S.tool === 'inspect');
    if (allowShiftDrag) {
      S.shiftDrag = { x0: c.fx, y0: c.fy, x1: c.fx, y1: c.fy };
      markOverlayDirty();
      return;
    }
    if (phase11Click(c)) { S.pointerId = null; markDirty(); return; }
    if (phase10Click(c)) { S.pointerId = null; markDirty(); return; }
    if (phase8Click(c)) { S.pointerId = null; markDirty(); return; }
    if (phase7Click(c)) { S.pointerId = null; markDirty(); return; }
    if (S.scenario === 2) {
      if (S.u.gauge_group() > 1) S.u.inject_dirac_colour_packet(c.fx, c.fy, readFinite('s-dsig', 12, 3, 60), 0, 0, readInt('inj-colour', 0, 0, 2));
      else S.u.inject_dirac_packet(c.fx, c.fy, readFinite('s-dsig', 12, 3, 60), 0, 0, readInt('dirac-band', 1, -1, 1));
      S.pointerId = null;
      markDirty();
      return;
    }
    if (S.tool === 'inspect') {
      const z = depthAt(c.x, c.y);
      if (S.solCount === 0) refreshAnalysis(true);
      const idx = S.u.soliton_at(c.x, c.y, z);
      const nextId = idx >= 0 && S.sol[idx] ? S.sol[idx].id : null;
      if (nextId !== S.inspectId) {
        S.inspectId = nextId;
        updateInspector();
        markOverlayDirty();
      }
      S.pointerId = null;
      return;
    }
    if (fromKeyboard) {
      S.pointer = c;
      applyPointer();
      S.pointer = null;
      markDirty();
      return;
    }
    S.pointer = c;
    markLiveDirty();
  };

  viewCanvas.addEventListener('pointerdown', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.pointerId !== null || S.shiftDrag || S.rightDown || S.pointer) return;
    if (e.button !== 0 && e.button !== 2) return;
    const c = cellOf(e);
    if (e.button === 2 || (e.button === 0 && e.altKey)) {
      S.rightDown = true;
      paintBarrier(c);
      captureIfDragging(e.pointerId);
      markLiveDirty();
      return;
    }
    triggerPrimaryCanvasAction(c, e.shiftKey, false);
    captureIfDragging(e.pointerId);
  });

  // Keyboard accessibility on #view (Enter/Space act at center, ArrowUp/ArrowDown change 3D slice, P toggles pause)
  viewCanvas.addEventListener('keydown', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      const cx = Math.floor(S.W / 2);
      const cy = Math.floor(S.H / 2);
      triggerPrimaryCanvasAction({ x: cx, y: cy, fx: S.W / 2, fy: S.H / 2 }, e.shiftKey, true);
    } else if (S.dim === 3 && (e.key === 'ArrowUp' || e.key === 'ArrowDown')) {
      e.preventDefault();
      const delta = e.key === 'ArrowUp' ? 1 : -1;
      S.slice = Math.max(0, Math.min(S.D - 1, S.slice + delta));
      if ($('s-slice')) $('s-slice').value = String(S.slice);
      if ($('o-slice')) $('o-slice').textContent = String(S.slice);
      S.u.set_view(S.view, S.slice);
      if (S.u.higgs_mode() === 1) S.hvort = readHiggsVortices();
      markRenderDirty();
    } else if (e.key === 'p' || e.key === 'P') {
      e.preventDefault();
      togglePause();
    }
  });
  viewCanvas.addEventListener('pointermove', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.pointerId !== null && e.pointerId !== S.pointerId) return;
    if (!S.shiftDrag && !S.rightDown && !S.pointer) return;
    const c = cellOf(e);
    if (S.shiftDrag) { S.shiftDrag.x1 = c.fx; S.shiftDrag.y1 = c.fy; markOverlayDirty(); return; }
    if (S.rightDown) { paintBarrier(c); markLiveDirty(); return; }
    if (S.pointer) { S.pointer = c; markLiveDirty(); }
  });
  viewCanvas.addEventListener('pointerup', onPointerUp);

  // ResizeObserver for canvas container and diagnostics canvas coalesced into a single rAF (M-6)
  if (typeof ResizeObserver !== 'undefined') {
    let pendingWrap = false;
    let pendingDiag = false;
    let roRaf = null;
    const flushResize = () => {
      roRaf = null;
      if (pendingWrap) {
        pendingWrap = false;
        resizeOverlay();
        markOverlayDirty();
      }
      if (pendingDiag) {
        pendingDiag = false;
        resizeDiag();
        if (S.u && !S.crashed && !isBusy()) drawDiag();
        redrawVisibleExperimentPlots();
        redrawSecondaryCanvases();
      }
    };
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.target === $('canvas-wrap')) pendingWrap = true;
        else if (entry.target === diag) pendingDiag = true;
      }
      if (roRaf === null) {
        roRaf = typeof requestAnimationFrame === 'function'
          ? requestAnimationFrame(flushResize)
          : setTimeout(flushResize, 16);
      }
    });
    if ($('canvas-wrap')) ro.observe($('canvas-wrap'));
    if (diag) ro.observe(diag);
  } else {
    window.addEventListener('resize', () => {
      resizeDiag();
      redrawVisibleExperimentPlots();
      redrawSecondaryCanvases();
      resizeOverlay();
      if (S.u && !S.crashed && !isBusy()) drawDiag();
      markOverlayDirty();
    });
  }
  watchDevicePixelRatio(() => {
    resizeOverlay();
    resizeDiag();
    if (S.u && !S.crashed && !isBusy()) drawDiag();
    redrawVisibleExperimentPlots();
    redrawSecondaryCanvases();
    markOverlayDirty();
  });
}
