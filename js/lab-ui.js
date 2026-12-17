// Layer 6: Experiment registry, filter/search UI, result tables, runner, and EN/ES language switching.

import {
  $,
  hasOwn,
  setSafeRichText,
  CancelledError,
  setSegActive,
  nextFrame,
} from './utils.js';
import {
  I18N_EN,
  I18N_RICH_EN,
  I18N_ARIA_EN,
  I18N_TITLE_EN,
  HEADER_SUB_TEXT,
  EXP_EN,
  getLang,
  setLangState,
  tr,
  bi,
} from './i18n.js';
import {
  drawPlot,
  redrawCachedCanvas,
} from './plots.js';
import {
  Universe,
  SM_SPECIES,
  S,
  markDirty,
  isBusy,
  haltWithFatalError,
  resetPlLabBuffers,
  resetUiCaches,
  plLab,
  f32view,
  f64view,
  readHiggsVortices,
  yieldFrame,
  runInWorker,
  unitsHint,
  updateSeedPlaceholder,
} from './state.js';
import {
  sliderSet,
  colourOptions,
  applyGroupUI,
  setGravUI,
  updateEmHint,
  weylWarning,
  syncEmControlsFromUniverse,
  syncControlsFromUniverse,
  setBusy,
  createUniverse,
  scenarioUniverse,
} from './universe.js';
import {
  nodeLabel,
  nodeOdd,
  schPred,
  higgsPred,
  wPred,
  zPred,
  decayRate,
  colourDir,
  cubicInv,
  shellPower,
  resonantShells,
} from './pair-lab.js';
import {
  analogConfigure,
  getAnalogHelp,
} from './phases.js';
import {
  updateHUD,
  updateInspector,
  updatePopulation,
} from './hud.js';
import {
  drawDiag,
} from './render.js';

// ---------------------------------------------------------------- experiments registry & UI
export const EXP = [];
export const MAX_CACHED_EXP_RESULTS = 24;
let expFilter = 'all';

export function cacheExperimentResult(id, out) {
  S.lastExpResults.delete(id);
  S.lastExpResults.set(id, out);
  while (S.lastExpResults.size > MAX_CACHED_EXP_RESULTS) {
    const oldest = S.lastExpResults.keys().next().value;
    S.lastExpResults.delete(oldest);
  }
}
export const EXP_GROUPS = {
  research: new Set([128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143]),
  lorentz: new Set([109, 117, 119, 121, 126, 127, 129, 131, 134, 137, 142]),
  gravity: new Set([7, 8, 9, 10, 11, 12, 49, 50, 52, 62, 77, 101, 102, 103, 104, 105, 106, 107, 118, 124, 125, 130, 132, 135, 138, 141, 142]),
  qft: new Set([81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 110, 111, 112, 114, 115, 116, 122, 123, 128, 133, 136, 139, 140, 141, 143]),
};

export function addExperiment(def) {
  EXP.push(def);
}

export function redrawVisibleExperimentPlots() {
  for (const [id, out] of S.lastExpResults.entries()) {
    if (!out || !out.plot) continue;
    const card = $('exp-' + id);
    if (!card || card.hidden) continue;
    drawPlot($('plot-' + id), out.plot);
  }
}

export function applyExperimentFilter() {
  const q = ($('exp-search')?.value || '').trim().toLowerCase();
  let shown = 0;
  for (const e of EXP) {
    const card = $('exp-' + e.id);
    if (!card) continue;
    const inGroup = expFilter === 'all' || (hasOwn(EXP_GROUPS, expFilter) && EXP_GROUPS[expFilter].has(e.id));
    if (typeof e._hay !== 'string') {
      const en = hasOwn(EXP_EN, e.id) ? EXP_EN[e.id] : null;
      e._hay = `${e.id} ${e.title} ${e.desc} ${en ? en.title + ' ' + en.desc : ''}`.toLowerCase();
    }
    const inSearch = !q || e._hay.includes(q);
    const vis = inGroup && inSearch;
    const wasHidden = card.hidden;
    card.hidden = !vis;
    if (vis) {
      shown++;
      if (wasHidden) {
        const prev = S.lastExpResults.get(e.id);
        if (prev && prev.plot) drawPlot($('plot-' + e.id), prev.plot);
      }
    }
  }
  const countEl = $('exp-count');
  if (countEl) countEl.textContent = EXP.length > 0 ? tr('showing', shown, EXP.length) : '';
}

export function setExperimentFilter(name) {
  expFilter = name;
  setSegActive(document.querySelectorAll('#exp-toolbar .filter-btn'), (b) => b.dataset.filter === name);
  applyExperimentFilter();
}

let lastRenderedExpLang = null;

export function renderExperiments() {
  const container = $('exps');
  if (!container) return;
  const cur = getLang();
  const frag = document.createDocumentFragment();
  for (const e of EXP) {
    const en = cur === 'en' && hasOwn(EXP_EN, e.id) ? EXP_EN[e.id] : null;
    const card = document.createElement('div');
    card.className = 'exp';
    card.id = `exp-${e.id}`;

    const h3 = document.createElement('h3');
    h3.textContent = `${e.id}. ${en ? en.title : e.title}`;

    const desc = document.createElement('div');
    desc.className = 'desc';
    setSafeRichText(desc, en ? en.desc : e.desc);

    const row = document.createElement('div');
    row.className = 'row';
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.dataset.exp = String(e.id);
    btn.className = 'primary';
    btn.textContent = tr('exp_run');
    const st = document.createElement('span');
    st.className = 'hint';
    st.id = `exp-st-${e.id}`;
    st.setAttribute('role', 'status');
    st.setAttribute('aria-live', 'polite');
    row.append(btn, st);

    const pr = document.createElement('progress');
    pr.className = 'progress';
    pr.id = `exp-pr-${e.id}`;
    pr.value = 0;
    pr.max = 100;
    pr.setAttribute('aria-label', tr('exp_progress_aria', e.id));

    const res = document.createElement('div');
    res.className = 'res';
    res.id = `exp-res-${e.id}`;

    card.append(h3, desc, row, pr, res);
    frag.append(card);
  }
  container.replaceChildren(frag);
  lastRenderedExpLang = cur;
  if (container.dataset.expDelegated !== '1') {
    container.dataset.expDelegated = '1';
    container.addEventListener('click', (ev) => {
      const btn = ev.target && typeof ev.target.closest === 'function'
        ? ev.target.closest('button[data-exp]')
        : null;
      if (!btn || btn.disabled) return;
      const id = parseInt(btn.dataset.exp, 10);
      if (Number.isInteger(id)) runExperiment(id);
    });
  }
}

export function renderResult(container, out) {
  const table = document.createElement('table');
  const thead = document.createElement('thead');
  const htr = document.createElement('tr');
  for (const hKey of ['th_qty', 'th_pred', 'th_meas', 'th_verdict']) {
    const th = document.createElement('th');
    th.scope = 'col';
    th.textContent = tr(hKey);
    htr.append(th);
  }
  thead.append(htr);

  const tbody = document.createElement('tbody');
  for (const r of out.rows || []) {
    const trEl = document.createElement('tr');
    for (const val of [r.label, r.pred, r.meas]) {
      const td = document.createElement('td');
      td.textContent = String(val ?? '—');
      trEl.append(td);
    }
    const vtd = document.createElement('td');
    const span = document.createElement('span');
    if (r.ok === null || r.ok === undefined) {
      span.className = 'na';
      span.textContent = tr('verdict_na');
    } else if (r.ok) {
      span.className = 'ok';
      span.textContent = tr('verdict_ok');
    } else {
      span.className = 'ko';
      span.textContent = tr('verdict_ko');
    }
    vtd.append(span);
    trEl.append(vtd);
    tbody.append(trEl);
  }
  table.append(thead, tbody);

  const frag = document.createDocumentFragment();
  frag.append(table);

  if (out.plot) {
    const canvas = document.createElement('canvas');
    canvas.className = 'plot';
    canvas.id = `plot-${out.id}`;
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', tr('plot_aria', out.id));
    frag.append(canvas);
  }
  if (out.note) {
    const note = document.createElement('div');
    note.className = 'hint mt-4';
    setSafeRichText(note, out.note);
    frag.append(note);
  }
  container.replaceChildren(frag);
}

export async function runExperiment(id) {
  if (!S.u || S.crashed || isBusy()) return;
  const e = EXP.find((x) => x.id === id);
  if (!e) return;
  S.labRunning = true;
  S.activeExpId = id;
  S.cancelRequested = false;
  setBusy(true, 'exp');

  const st = $('exp-st-' + id);
  const pr = $('exp-pr-' + id);
  const res = $('exp-res-' + id);
  S.lastExpResults.delete(id);
  res.replaceChildren();
  pr.value = 0;
  if (st.dataset) {
    delete st.dataset.statusKey;
    delete st.dataset.statusDetail;
  }
  st.textContent = tr('exp_running');

  const ctx = {
    progress(f, text) {
      if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
      pr.value = Math.min(100, Math.max(0, 100 * f));
      if (text) st.textContent = text;
    },
    universe(grid) {
      if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
      createUniverse(grid, { strict: true });
      S.u.set_neighbor_coupling(0);
      S.u.set_capacity(0);
      sliderSet('s-alpha', 0);
      sliderSet('s-cap', 0);
      return S.u;
    },
    async run(n, per = 8, each) {
      let done = 0;
      let k = per;
      if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
      while (done < n) {
        if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
        const t0 = performance.now();
        const kk = Math.min(k, n - done);
        let ran = 0;
        if (each) {
          for (let i = 0; i < kk; i++) {
            S.u.step();
            done++;
            ran++;
            each(done);
          }
        } else {
          const r = S.u.step_n(kk);
          ran = (typeof r === 'number' && Number.isFinite(r) && r >= 0) ? r : kk;
          done += ran;
        }
        if (ran === 0) break;
        const dt = performance.now() - t0;
        if (dt > 0) k = Math.max(1, Math.min(4 * per + 64, Math.round(ran * 40 / dt)));
        markDirty();
        await nextFrame();
        if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
      }
    },
  };

  try {
    const out = await e.run(ctx);
    if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
    cacheExperimentResult(id, out);
    renderResult(res, out);
    if (st.dataset) {
      st.dataset.statusKey = 'exp_done';
      delete st.dataset.statusDetail;
    }
    st.textContent = tr('exp_done');
    pr.value = 100;
    if (out.plot) drawPlot($('plot-' + id), out.plot);
  } catch (err) {
    if (err instanceof CancelledError) {
      if (st.dataset) {
        st.dataset.statusKey = 'exp_cancelled';
        delete st.dataset.statusDetail;
      }
      st.textContent = tr('exp_cancelled');
      pr.value = 0;
    } else {
      console.error(err);
      const detail = String(err && err.message ? err.message : err);
      if (st.dataset) {
        st.dataset.statusKey = 'exp_error';
        st.dataset.statusDetail = detail;
      }
      st.textContent = `${tr('exp_error')} ${detail}`;
      if (typeof WebAssembly !== 'undefined' && err instanceof WebAssembly.RuntimeError) {
        haltWithFatalError(err);
      }
    }
  } finally {
    S.labRunning = false;
    S.activeExpId = null;
    try {
      if (!S.crashed) {
        if (S.u) {
          if (typeof S.u.set_relaxation === 'function') S.u.set_relaxation(0);
          if (typeof S.u.stop_autocorrelation === 'function') S.u.stop_autocorrelation();
          if (typeof S.u.clear_higgs_pins === 'function') S.u.clear_higgs_pins();
          if (typeof S.u.set_higgs_bias === 'function') S.u.set_higgs_bias(0);
          if (typeof S.u.set_dark_photon === 'function') S.u.set_dark_photon(false, 0, 0);
          if (typeof S.u.set_absorbing_layer === 'function') S.u.set_absorbing_layer(0, 0);
          if (typeof S.u.set_current_ramp === 'function') S.u.set_current_ramp(0);
          if (typeof S.u.set_current_oscillation === 'function') S.u.set_current_oscillation(0);
          if (typeof S.u.set_harmonic_potential === 'function') S.u.set_harmonic_potential(0, 0, 0, 0);
          if (typeof S.u.set_conformal_potential === 'function') S.u.set_conformal_potential(0, 0, 0, 0, 1);
          if (typeof S.u.set_light_metric_t === 'function') S.u.set_light_metric_t(0, 0, 1);
          if (typeof S.u.stop_w_condensate_record === 'function') S.u.stop_w_condensate_record();
          if (typeof S.u.set_packet_norm === 'function') S.u.set_packet_norm(1);
          if (typeof S.u.set_packet_parts === 'function') S.u.set_packet_parts(false);
          if (typeof S.u.set_flux_tracking === 'function') S.u.set_flux_tracking(false);
          if (typeof S.u.set_packet_gauge_compensation === 'function') S.u.set_packet_gauge_compensation(false);
          if (typeof S.u.set_sm_bosons_dynamic === 'function') S.u.set_sm_bosons_dynamic(true);
        }
        S.nordKind = 0;
        S.relaxLeft = 0;
        resetUiCaches();
        resetPlLabBuffers();
        syncControlsFromUniverse();
      }
    } catch (cleanupErr) {
      console.error('Experiment cleanup failed:', cleanupErr);
      if (typeof WebAssembly !== 'undefined' && cleanupErr instanceof WebAssembly.RuntimeError) {
        haltWithFatalError(cleanupErr);
      }
    } finally {
      setBusy(false);
    }
  }
}

// ---------------------------------------------------------------- language switching (L-2, H-6)
export function updatePauseLabel() {
  const b = $('btn-pause');
  if (!b) return;
  b.textContent = S.paused ? tr('resume') : tr('pause');
}

export function applyLang(lang) {
  const cur = setLangState(lang);
  document.documentElement.lang = cur;
  setSegActive(document.querySelectorAll('#lang-seg button'), (b) => b.dataset.lang === cur);
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    if (el.id === 'hud' && (S.crashed || S.u)) return;
    if (!el.dataset.es) el.dataset.es = el.textContent;
    const k = el.dataset.i18n;
    el.textContent = (cur === 'en' && hasOwn(I18N_EN, k)) ? I18N_EN[k] : el.dataset.es;
  });
  document.querySelectorAll('[data-i18n-rich]').forEach((el) => {
    if (!el.dataset.richEs) {
      let raw = '';
      for (const node of el.childNodes) {
        if (node.nodeType === 3) raw += node.textContent || '';
        else if (node.nodeType === 1 && (node.tagName === 'B' || node.tagName === 'I' || node.tagName === 'CODE')) {
          const t = node.tagName.toLowerCase();
          raw += `<${t}>${node.textContent || ''}</${t}>`;
        } else {
          raw += node.textContent || '';
        }
      }
      el.dataset.richEs = raw;
    }
    const k = el.dataset.i18nRich;
    const htmlStr = (cur === 'en' && hasOwn(I18N_RICH_EN, k)) ? I18N_RICH_EN[k] : el.dataset.richEs;
    setSafeRichText(el, htmlStr);
  });
  document.querySelectorAll('[data-i18n-aria]').forEach((el) => {
    if (!el.dataset.ariaEs) el.dataset.ariaEs = el.getAttribute('aria-label') || '';
    const k = el.dataset.i18nAria;
    const val = (cur === 'en' && hasOwn(I18N_ARIA_EN, k)) ? I18N_ARIA_EN[k] : el.dataset.ariaEs;
    if (val) el.setAttribute('aria-label', val);
  });
  document.querySelectorAll('[data-i18n-title]').forEach((el) => {
    if (!el.dataset.titleEs) el.dataset.titleEs = el.getAttribute('title') || '';
    const k = el.dataset.i18nTitle;
    const val = (cur === 'en' && hasOwn(I18N_TITLE_EN, k)) ? I18N_TITLE_EN[k] : el.dataset.titleEs;
    if (val) el.setAttribute('title', val);
  });
  const plNode = $('pl-node');
  if (plNode && plNode.options && plNode.options.length > 0) {
    for (const o of plNode.options) {
      const n = parseInt(o.value, 10);
      if (Number.isFinite(n)) {
        o.textContent = `${nodeLabel(n)} · ${bi('cuasi-energía', 'quasi-energy')} ${nodeOdd(n) ? 'π' : '0'}`;
      }
    }
  }
  setSafeRichText($('header-subtitle'), hasOwn(HEADER_SUB_TEXT, cur) ? HEADER_SUB_TEXT[cur] : HEADER_SUB_TEXT.es);
  updateSeedPlaceholder();
  if ($('exp-search')) $('exp-search').placeholder = tr('exp_search');
  updatePauseLabel();
  unitsHint();
  updateEmHint();
  weylWarning();
  colourOptions(S.ncol);
  if ($('an-help') && $('an-setup')) {
    $('an-help').textContent = getAnalogHelp(parseInt($('an-setup').value, 10) || 0);
  }
  const needExpRetranslate = lastRenderedExpLang !== cur;
  for (const e of EXP) {
    const card = $('exp-' + e.id);
    if (!card) continue;
    if (needExpRetranslate) {
      const en = hasOwn(EXP_EN, e.id) ? EXP_EN[e.id] : null;
      const h3 = card.querySelector('h3');
      const desc = card.querySelector('.desc');
      const btn = card.querySelector('button[data-exp]');
      const pr = $('exp-pr-' + e.id);
      if (h3) h3.textContent = `${e.id}. ${(cur === 'en' && en) ? en.title : e.title}`;
      if (desc) setSafeRichText(desc, (cur === 'en' && en) ? en.desc : e.desc);
      if (btn) btn.textContent = tr('exp_run');
      if (pr) pr.setAttribute('aria-label', tr('exp_progress_aria', e.id));
    }
    const prev = S.lastExpResults.get(e.id);
    const resEl = $('exp-res-' + e.id);
    if (prev && resEl && e.id !== S.activeExpId) {
      renderResult(resEl, prev);
      if (prev.plot) drawPlot($('plot-' + e.id), prev.plot);
    }
    const stEl = $('exp-st-' + e.id);
    if (stEl && stEl.dataset && stEl.dataset.statusKey && e.id !== S.activeExpId) {
      const key = stEl.dataset.statusKey;
      stEl.textContent = key === 'exp_error'
        ? `${tr('exp_error')} ${stEl.dataset.statusDetail || ''}`.trim()
        : tr(key);
    }
  }
  lastRenderedExpLang = cur;
  if ($('en-legacy-note')) $('en-legacy-note').hidden = cur !== 'en';
  applyExperimentFilter();
  redrawCachedCanvas($('hist'));
  redrawCachedCanvas($('pl-canvas'));
  redrawCachedCanvas($('an-canvas'));
  if (S.u && !isBusy() && !S.crashed) {
    S.lastHudText = '';
    S.lastWarnKey = '';
    S.lastInspKey = '';
    updateHUD();
    updateInspector();
    updatePopulation(true);
    drawDiag();
  } else if (S.inspectId === null) {
    S.lastInspKey = '';
    updateInspector();
  }
}

let expLoadPromise = null;
let expLoaded = false;

export function initExperiments() {
  if (expLoaded) {
    const container = $('exps');
    if (container && container.children.length === 0 && EXP.length > 0) {
      renderExperiments();
      applyExperimentFilter();
    }
    return Promise.resolve();
  }
  if (expLoadPromise) return expLoadPromise;
  // Lazy-load the 9 experiment modules (~530 KB) outside the critical WASM boot waterfall (P2-9).
  expLoadPromise = import('./experiments.js')
    .then(({ registerExperiments }) => {
      if (!expLoaded) {
        if (EXP.length === 0) {
          registerExperiments({
            Universe,
            S,
            addExperiment,
            sliderSet,
            scenarioUniverse,
            f32view,
            f64view,
            readHiggsVortices,
            syncEmControlsFromUniverse,
            applyGroupUI,
            plLab,
            runInWorker,
            analogConfigure,
            setGravUI,
            SM_SPECIES,
            nodeLabel,
            nodeOdd,
            schPred,
            higgsPred,
            wPred,
            zPred,
            decayRate,
            colourDir,
            cubicInv,
            shellPower,
            resonantShells,
            yieldFrame,
          });
        }
        expLoaded = true;
      }
      renderExperiments();
      applyExperimentFilter();
    })
    .catch((err) => {
      expLoadPromise = null;
      throw err;
    });
  return expLoadPromise;
}
