// Layer 2b: Phase 9 Pair Laboratory & boson production analytical/numerical tools.

import {
  $,
  readFinite,
  readInt,
  safeDpr,
  CancelledError,
  nextFrame,
  fmt,
  e3,
  gaussRand,
  unruhModeTemperature,
} from './utils.js';
import {
  bi,
  tr,
} from './i18n.js';
import {
  drawAxes,
  drawLocalizedPlot,
  unruhPlot,
} from './plots.js';
import {
  S,
  dctx,
  isBusy,
  plLab,
  f64view,
  runInWorker,
} from './state.js';
import {
  sliderSet,
} from './universe.js';

// ---------------------------------------------------------------- Phase 9: Pair laboratory & boson production
export const NODE_V = ['0', 'π/2', 'π', '−π/2'];
export const nodeLabel = (n) => `(${NODE_V[n >> 4]}, ${NODE_V[(n >> 2) & 3]}, ${NODE_V[n & 3]})`;
export const nodeOdd = (n) => [n >> 4, (n >> 2) & 3, n & 3].filter((i) => i === 1 || i === 3).length % 2 === 1;
export const schPred = (m, qe, c) => qe / (2 * Math.PI) * Math.exp(-Math.PI * m * m / (c * qe));
export const higgsPred = (mf, mh, dm) => {
  const b = Math.sqrt(Math.max(0, 1 - 4 * mf * mf / (mh * mh)));
  return mh * mh * dm * dm * b ** 3 / (16 * Math.PI);
};
export const wPred = (M, th) => M * M * th * th / (96 * Math.PI);
export const zPred = (M, ph) => M * M * ph * ph / (48 * Math.PI);

export function resWindow(kind, mf, mb) {
  const e = mb / 2;
  const q = Math.sqrt(Math.max(1e-6, e * e - (kind === 0 ? mf * mf : 0)));
  return [Math.max(0.005, q - 0.05), q + 0.05];
}

export function decayRate(_u, kind, node, mf, mb, amp, steps = 2000) {
  const [a, b] = resWindow(kind, mf, mb);
  return runInWorker('pair_rate_decay_window', [kind, node, mf, mb, amp, steps, a, b, 0.0004]);
}

export function decayPred(kind, mf, mb, amp) {
  return kind === 0 ? higgsPred(mf, mb, amp) : kind === 1 ? wPred(mb, amp) : zPred(mb, amp);
}

export function colourDir(kind) {
  const n = new Float32Array(8);
  if (kind === '3') n[2] = 1;
  else if (kind === '8') n[7] = 1;
  else for (let i = 0; i < 8; i++) n[i] = gaussRand();
  return n;
}

export const cubicInv = (l) => l.reduce((s, x) => s + x * x * x, 0);

export function plUI() {
  const p = $('pl-proc').value;
  const show = (cls, on) => document.querySelectorAll('.' + cls).forEach((e) => { e.hidden = !on; });
  show('pl-1d', p === 'sch' || p === 'col' || p === 'str');
  show('pl-sch', p === 'sch' || p === 'col');
  show('pl-col', p === 'col');
  show('pl-3d', p === 'hig' || p === 'w' || p === 'z');
  show('pl-z', p === 'z');
  show('pl-str', p === 'str');
  $('pl-node-row').hidden = !(p === 'hig' || p === 'w' || p === 'z');
  $('pl-walk-row').hidden = !(p === 'sch' || p === 'str');
  if (p === 'str') { sliderSet('s-plm', 0.3); sliderSet('s-plth', 0.5); }
  else if (p === 'sch' || p === 'col') { sliderSet('s-plm', 0.1); sliderSet('s-plth', 0.3); }
}

export async function plCompute() {
  const u = plLab();
  const p = $('pl-proc').value;
  const st = $('pl-status');
  const cv = $('pl-canvas');
  const th = S.plWalk ? readFinite('s-plth', 0.3, 0.05, 1) : 0;
  const m = readFinite('s-plm', 0.1, 0, 0.5);
  const qe = readFinite('s-plqe', 0.02, 0.002, 0.08);
  const checkStop = () => {
    if (S.plStop || S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
  };

  if (p === 'sch') {
    const c = u.lazy_walk_c_eff(m, th);
    const mult = th > 0 ? 1 : 2;
    const qs = [0.005, 0.01, 0.02, 0.04];
    if (!qs.some((v) => Math.abs(v - qe) <= 1e-9)) qs.push(qe);
    qs.sort((a, b) => a - b);
    const meas = [];
    const maxOccs = [];
    const pred = [];
    for (const x of qs) {
      checkStop();
      const res = await runInWorker('pair_rate_schwinger', [m, x, 4096, th]);
      meas.push(res.rate);
      maxOccs.push(res.maxOcc);
      pred.push(mult * schPred(m, x, c));
      checkStop();
    }
    const i = qs.findIndex((v) => Math.abs(v - qe) <= 1e-9);
    const ratioSch = pred[i] > 0 ? meas[i] / pred[i] : NaN;
    const safeLog10 = (v) => (Number.isFinite(v) && v > 0 ? Math.log10(Math.max(v, 1e-30)) : NaN);
    st.textContent = bi(
      `q·E = ${qe}: ${e3(meas[i])} pares por celda y paso frente a ${mult === 2 ? '2·' : ''}(qE/2π)·e^(−πm²/(c·qE)) = ${e3(pred[i])} (cociente ${fmt(ratioSch, 4)}; c_ef = ${fmt(c, 4)}; ocupación máxima ${fmt(maxOccs[i], 3)} ≤ 1)`,
      `q·E = ${qe}: ${e3(meas[i])} pairs per cell·step vs ${mult === 2 ? '2·' : ''}(qE/2π)·e^(−πm²/(c·qE)) = ${e3(pred[i])} (ratio ${fmt(ratioSch, 4)}; c_eff = ${fmt(c, 4)}; max occupation ${fmt(maxOccs[i], 3)} ≤ 1)`,
    );
    drawLocalizedPlot(cv, () => ({
      xlabel: 'q·E',
      ylabel: bi('log₁₀ tasa', 'log₁₀ rate'),
      series: [
        { x: qs, y: pred.map(safeLog10), label: mult === 2 ? bi('2 × continuo', '2 × continuum') : bi('continuo (c_ef)', 'continuum (c_eff)'), color: '#8b95a7', dash: true },
        { x: qs, y: meas.map(safeLog10), label: bi('mar lleno', 'filled sea'), points: true },
      ],
    }));
  } else if (p === 'col') {
    const thCol = readFinite('s-plth', 0.3, 0.05, 1);
    const c = u.lazy_walk_c_eff(m, thCol);
    const sel = $('pl-cdir') ? $('pl-cdir').value : 'all';
    const dirs = sel === '3' || sel === '8' || sel === 'r' ? [sel] : ['3', '8', 'r'];
    const out = [];
    for (const d of dirs) {
      checkStop();
      const n = colourDir(d === 'r' ? 'r' : d);
      const lam = Array.from(u.colour_channel_charges(n));
      const pr = lam.reduce((s, l) => s + (Math.abs(l) > 1e-9 ? schPred(m, Math.abs(l) * qe, c) : 0), 0);
      const r = await runInWorker('pair_rate_colour_schwinger', [n, qe, m, thCol, 2048]);
      out.push({ d, lam, r, pr });
      checkStop();
    }
    const dirLabel = (d) => (d === 'r' ? bi('aleatoria', 'random') : 'T' + (d === '3' ? '³' : '⁸'));
    st.textContent = out.map((o) => bi(
      `${dirLabel(o.d)}: λ = ${o.lam.map((x) => fmt(x, 3)).join(', ')}, Tr(n·T)³ = ${fmt(cubicInv(o.lam), 3)}, tasa ${e3(o.r)} frente a ${e3(o.pr)}`,
      `${dirLabel(o.d)}: λ = ${o.lam.map((x) => fmt(x, 3)).join(', ')}, Tr(n·T)³ = ${fmt(cubicInv(o.lam), 3)}, rate ${e3(o.r)} vs ${e3(o.pr)}`,
    )).join('; ');
    const xs = out.map((_, idx) => idx);
    drawLocalizedPlot(cv, () => ({
      xlabel: dirs.length === 1 ? bi(`dirección (${dirLabel(dirs[0])})`, `direction (${dirLabel(dirs[0])})`) : bi('dirección (T³, T⁸, aleatoria)', 'direction (T³, T⁸, random)'),
      ylabel: bi('tasa', 'rate'),
      series: [
        { x: xs, y: out.map((o) => o.pr), label: bi('Σ por autovalores', 'Σ by eigenvalues'), color: '#8b95a7', points: true },
        { x: xs, y: out.map((o) => o.r), label: bi('SU(3) completo', 'full SU(3)'), points: true },
      ],
    }));
  } else if (p === 'hig' || p === 'w' || p === 'z') {
    checkStop();
    const node = readInt('pl-node', 0, 0, 63);
    const mf = readFinite('s-plmf', 0.05, 0, 0.09);
    const mb = readFinite('s-plmb', 0.2, 0.1, 0.4);
    const amp = 1e-4;
    const kind = p === 'hig' ? 0 : p === 'w' ? 1 : ($('pl-right').checked ? 3 : 2);
    const [qa, qb] = resWindow(kind, mf, mb);
    const r = await runInWorker('pair_rate_decay_window', [kind, node, mf, mb, amp, 2000, qa, qb, 0.0004]);
    checkStop();
    const pr = decayPred(kind, mf, mb, amp);
    const ratioDec = pr > 0 ? r / pr : NaN;
    let txt = bi(
      `nodo ${nodeLabel(node)} (cuasi-energía ${nodeOdd(node) ? 'π' : '0'}): ${e3(r)} pares por celda y paso = ${fmt(ratioDec, 4)} × Γ·n (${e3(pr)}), en |q| ∈ [${resWindow(kind, mf, mb).map((x) => fmt(x, 3)).join('; ')}], 2000 pasos.`,
      `node ${nodeLabel(node)} (quasi-energy ${nodeOdd(node) ? 'π' : '0'}): ${e3(r)} pairs per cell·step = ${fmt(ratioDec, 4)} × Γ·n (${e3(pr)}), over |q| ∈ [${resWindow(kind, mf, mb).map((x) => fmt(x, 3)).join('; ')}], 2000 steps.`,
    );
    if (p === 'z') {
      const s2 = readFinite('s-pls2', 0.2312, 0, 0.5);
      const zPtr = u.z_branching_ptr(s2);
      const zLen = typeof u.z_branching_len === 'function' ? Math.min(4, u.z_branching_len()) : 4;
      const b = Array.from(f64view(zPtr, zLen));
      txt += bi(
        ` Fracciones del Z con s² = ${s2}: invisible ${fmt(100 * b[0], 1)} %, hadrones ${fmt(100 * b[1], 1)} %, leptones cargados ${fmt(100 * b[2], 1)} % (PDG: 20,0, 69,9 y 10,1 %).`,
        ` Z branching at s² = ${s2}: invisible ${fmt(100 * b[0], 1)}%, hadrons ${fmt(100 * b[1], 1)}%, charged leptons ${fmt(100 * b[2], 1)}% (PDG: 20.0, 69.9, and 10.1%).`,
      );
    }
    st.textContent = txt;
    drawLocalizedPlot(cv, () => ({
      xlabel: bi('Γ·n del continuo (gris) y el nodo (azul)', 'continuum Γ·n (gray) and node (blue)'),
      ylabel: bi('pares por celda y paso', 'pairs per cell·step'),
      series: [
        { x: [0, 1], y: [pr, pr], color: '#8b95a7', dash: true, label: 'Γ·n' },
        { x: [0.5], y: [r], points: true, label: bi('nodo', 'node') },
      ],
    }));
  } else if (p === 'str') {
    const q = readFinite('pl-q', 0.4, 0.01, 2);
    const d = readInt('pl-d', 48, 2, 100);
    let finishedStr = false;
    await runInWorker('string_breaking_start', [128, m, th, q, d]);
    try {
      checkStop();
      // 1200 pasos totales repartidos en tramos progresivos dentro del Worker (evita bloquear el hilo principal).
      const chunks = [4];
      for (let k = 0; k < 59; k++) chunks.push(20);
      chunks.push(16);
      let doneSteps = 0;
      for (const chunk of chunks) {
        checkStop();
        const { out: o, profiles: pr } = await runInWorker('string_breaking_step', [chunk]);
        checkStop();
        if (!o || o.length < 5 || !pr || pr.length < 2) {
          throw new Error(bi(
            'El estado del anillo de rotura de cuerda se reinició antes de terminar el cálculo.',
            'String-breaking ring state was reset before computation completed.',
          ));
        }
        doneSteps += chunk;
        const half = Math.floor(pr.length / 2);
        const eArr = Array.from(pr.subarray(0, half));
        const nArr = Array.from(pr.subarray(half, 2 * half), (v) => 5 * v);
        const xs = eArr.map((_, idx) => idx);
        drawLocalizedPlot(cv, () => ({
          xlabel: bi(`x (anillo de ${half} celdas)`, `x (${half}-cell ring)`),
          ylabel: bi('E(x) y 5·(n − 1)', 'E(x) and 5·(n − 1)'),
          series: [
            { x: xs, y: eArr, label: 'E(x)' },
            { x: xs, y: nArr, label: '5·(n(x) − 1)', color: '#f0883e' },
          ],
        }));
        st.textContent = bi(
          `paso ${doneSteps}: E dentro = ${fmt(o[0], 4)} (E₀ = ${q}), carga junto a +q = ${fmt(o[1], 4)}, junto a −q = ${fmt(o[2], 4)}, Gauss ${e3(o[3])}, energía del campo ${fmt(o[4], 3)}`,
          `step ${doneSteps}: inner E = ${fmt(o[0], 4)} (E₀ = ${q}), charge near +q = ${fmt(o[1], 4)}, near −q = ${fmt(o[2], 4)}, Gauss ${e3(o[3])}, field energy ${fmt(o[4], 3)}`,
        );
        await nextFrame();
        checkStop();
      }
      const pe = await runInWorker('string_breaking_pairs', []);
      finishedStr = true;
      checkStop();
      st.textContent += bi(
        `; pares (diagonalizando el operador de 256×256) = ${fmt(pe[0], 3)}`,
        `; pairs (diagonalizing 256×256 operator) = ${fmt(pe[0], 3)}`,
      );
    } finally {
      if (!finishedStr && !S.crashed && !S.plStop && !S.cancelRequested) {
        try { await runInWorker('reset_lab_buffers', []); } catch (_) { /* ignore */ }
      }
    }
  } else if (p === 'unr') {
    const sets = [];
    for (const dt of [0, 0.25]) {
      checkStop();
      const lv = Array.from(await runInWorker('unruh_occupations', [100, dt]));
      checkStop();
      const pts = [];
      for (let k = 0; k < 10; k++) {
        const occ = lv[2 * k + 1];
        pts.push({ x: lv[2 * k], n: occ, T: unruhModeTemperature(lv[2 * k], occ) });
      }
      sets.push({ pts, label: dt ? bi('mar de Floquet, dt = 0,25', 'Floquet sea, dt = 0.25') : bi('mar del hamiltoniano', 'Hamiltonian sea') });
    }
    st.textContent = bi(
      `Wilson–Dirac 1D (r = 1, m = 0), intervalo de 100 sitios: temperatura de los 10 niveles más bajos del generador = ${sets[0].pts.map((q) => fmt(q.T, 4)).join(', ')} × 1/2π; con el mar de Floquet (dt = 0,25): ${sets[1].pts.map((q) => fmt(q.T, 3)).join(', ')} (error O(dt²)).`,
      `1D Wilson–Dirac (r = 1, m = 0), 100-site interval: temperature of lowest 10 generator levels = ${sets[0].pts.map((q) => fmt(q.T, 4)).join(', ')} × 1/2π; with Floquet sea (dt = 0.25): ${sets[1].pts.map((q) => fmt(q.T, 3)).join(', ')} (O(dt²) error).`,
    );
    unruhPlot(cv, sets);
  }
}

export function shellPower(u) {
  const p = u.gauge_shell_power_ptr();
  const maxLen = typeof u.gauge_shell_power_len === 'function' ? u.gauge_shell_power_len() : null;
  if (maxLen !== null && maxLen < 1) return [];
  const rawN = Math.floor(f64view(p, 1)[0]);
  const n = maxLen !== null ? Math.min(Math.max(0, rawN), Math.floor((maxLen - 1) / 4)) : Math.max(0, rawN);
  const d = f64view(p, 1 + 4 * n);
  const out = [];
  for (let i = 0; i < n; i++) out.push({ k2: d[1 + 4 * i], w: d[2 + 4 * i], z: d[3 + 4 * i], g: d[4 + 4 * i] });
  return out;
}

export function resonantShells(u, shells) {
  let bw = { mu: -Infinity, k2: NaN };
  let bz = { mu: -Infinity, k2: NaN };
  for (const s of shells) {
    if (!Number.isFinite(s.k2) || s.k2 < 1e-9 || s.k2 > 1.0) continue;
    const mw = u.floquet_exponent(s.k2, 0);
    const mz = u.floquet_exponent(s.k2, 1);
    if (Number.isFinite(mw) && mw > bw.mu) bw = { mu: mw, k2: s.k2 };
    if (Number.isFinite(mz) && mz > bz.mu) bz = { mu: mz, k2: s.k2 };
  }
  return {
    w: Number.isFinite(bw.mu) ? bw : { mu: NaN, k2: NaN },
    z: Number.isFinite(bz.mu) ? bz : { mu: NaN, k2: NaN },
  };
}

export function phase9Frame() {
  const d = S.diagSeries;
  if (!d || isBusy()) return;
  const t = S.u.time_step();
  if (d.t.length && t - d.t[d.t.length - 1] < 10) return;
  if (d.kind === 'hosc') {
    const sh = shellPower(S.u);
    const pick = (k2) => sh.find((s) => Math.abs(s.k2 - k2) < 1e-6) || { w: 0, z: 0, g: 0 };
    d.t.push(t);
    d.w.push(pick(d.res.w.k2).w);
    d.z.push(pick(d.res.z.k2).z);
    d.g.push(sh.reduce((s, x) => s + x.g, 0));
  } else if (d.kind === 'emb') {
    d.t.push(t);
    d.y.push(S.u.charged_w_energy());
  } else if (d.kind === 'cmb') {
    d.t.push(t);
    d.y.push(S.u.charged_gluon_energy());
  }
  if (d.t.length > 480) {
    const drop = d.t.length - 400;
    for (const k of ['t', 'w', 'z', 'g', 'y']) if (d[k]) d[k].splice(0, drop);
  }
}

export function phase9Diag(x1, y0, w, h) {
  const d = S.diagSeries;
  if (!d || d.t.length < 2) return false;
  const dpr = safeDpr();
  const title = typeof d.title === 'function' ? d.title() : d.title;
  drawAxes(dctx, x1, y0, w, h, title);
  const ser = d.kind === 'hosc'
    ? [['#6cb6ff', d.w, 'W±'], ['#f0883e', d.z, 'Z'], ['#f2cc60', d.g, bi('fotón (todas las capas)', 'photon (all shells)')]]
    : [['#6cb6ff', d.y, d.kind === 'emb' ? bi('W cargados', 'charged W') : bi('gluones cargados', 'charged gluons')]];
  let lmin = Infinity;
  let lmax = -Infinity;
  for (const [, ys] of ser) {
    for (const v of ys) {
      if (Number.isFinite(v) && v > 0) {
        const l = Math.log10(v);
        lmin = Math.min(lmin, l);
        lmax = Math.max(lmax, l);
      }
    }
  }
  if (!Number.isFinite(lmin)) return true;
  if (lmax - lmin < 1) lmax = lmin + 1;
  const t0 = d.t[0];
  const t1 = d.t[d.t.length - 1];
  const X = (t) => x1 + (t - t0) / Math.max(1, t1 - t0) * w;
  const Y = (l) => y0 + h - (l - lmin) / (lmax - lmin) * Math.max(1, h - 20 * dpr);
  dctx.save();
  dctx.beginPath();
  dctx.rect(x1, y0, w, h);
  dctx.clip();
  ser.forEach(([col, ys, lab], j) => {
    dctx.strokeStyle = col;
    dctx.lineWidth = 1.5 * dpr;
    dctx.beginPath();
    let st = false;
    ys.forEach((v, i) => {
      if (!(v > 0)) {
        st = false;
        return;
      }
      const x = X(d.t[i]);
      const y = Y(Math.log10(v));
      if (st) dctx.lineTo(x, y);
      else { dctx.moveTo(x, y); st = true; }
    });
    dctx.stroke();
    dctx.fillStyle = col;
    dctx.fillText(lab, x1 + 6 * dpr, y0 + 30 * dpr + 13 * dpr * j);
  });
  if (d.kind === 'hosc') {
    for (const [col, ys, mu] of [['#6cb6ff', d.w, d.res.w.mu], ['#f0883e', d.z, d.res.z.mu]]) {
      const i0 = Math.min(3, ys.length - 1);
      if (!(ys[i0] > 0) || !Number.isFinite(mu) || mu <= 0) continue;
      const l0 = Math.log10(ys[i0]);
      const ta = d.t[i0];
      dctx.strokeStyle = col;
      dctx.setLineDash([4 * dpr, 4 * dpr]);
      dctx.beginPath();
      dctx.moveTo(X(ta), Y(l0));
      dctx.lineTo(X(t1), Y(Math.min(lmax, l0 + 2 * mu * (t1 - ta) / Math.LN10)));
      dctx.stroke();
      dctx.setLineDash([]);
    }
  }
  dctx.restore();
  dctx.fillStyle = '#8b95a7';
  const foot = `t = ${t0} … ${t1} (${bi('discontinuas: Floquet', 'dashed: Floquet')})`;
  const footW = typeof dctx.measureText === 'function' ? dctx.measureText(foot).width : 200 * dpr;
  const footX = Math.max(x1 + 6 * dpr, x1 + w - footW - 6 * dpr);
  dctx.fillText(foot, footX, y0 + h - 4 * dpr, Math.max(10, w - 12 * dpr));
  return true;
}

export function phase9HUD(lines) {
  const u = S.u;
  if (S.diagSeries && S.diagSeries.kind === 'hosc' && u.higgs_mode() === 2) {
    const e = u.gauge_energy_split();
    const tot = e[2] + e[3] + e[4];
    const pct = (v) => (tot > 1e-30 ? fmt(100 * v / tot, 1) : '0.0');
    lines.push(bi(
      `energía: Higgs ${fmt(e[1], 4)}   eléctrica de gauge: W± ${pct(e[2])} %, Z ${pct(e[3])} %, fotón ${pct(e[4])} % (total ${e3(tot)})`,
      `energy: Higgs ${fmt(e[1], 4)}   gauge electric: W± ${pct(e[2])}%, Z ${pct(e[3])}%, photon ${pct(e[4])}% (total ${e3(tot)})`,
    ));
  }
  if (S.diagSeries && S.diagSeries.kind === 'emb' && u.higgs_mode() === 2) {
    const cwE = e3(u.charged_w_energy());
    const chMax = e3(u.charged_higgs_max());
    lines.push(bi(
      `W cargados: energía ${cwE}   |Φ₁| máx (condensado) ${chMax}`,
      `charged W: energy ${cwE}   max |Φ₁| (condensate) ${chMax}`,
    ));
  }
  if (S.diagSeries && S.diagSeries.kind === 'cmb') {
    const cgE = e3(u.charged_gluon_energy());
    lines.push(bi(
      `gluones cargados: energía ${cgE}`,
      `charged gluons: energy ${cgE}`,
    ));
  }
}

