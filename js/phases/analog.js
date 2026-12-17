// Phase 11: Analog gravity (black-hole laser, Hawking map, vortex ergoregion, 3D ring reconnection, fermion Unruh).

import {
  $,
  readInt,
  safeDpr,
  pushCapped,
  CancelledError,
  fmt,
  e3,
} from '../utils.js';
import {
  bi,
} from '../i18n.js';
import {
  drawAxes,
} from '../plots.js';
import {
  readVortexLinePoints,
} from '../experiments/helpers.js';
import {
  S,
  octx,
  dctx,
  f32view,
  markDirty,
  isBusy,
  haltWithFatalError,
  runInWorker,
  cancelBackgroundWork,
  showToast,
  clearAnalogTimer,
  resetHistory,
  refreshVortices,
  drawVortexRings,
} from '../state.js';
import {
  createUniverse,
} from '../universe.js';

export const AN_GRID = ['2d-512', '2d-512', '2d-160', '3d-96', null];
export const AN_SPF = [50, 1, 20, 1, 1];
export const AN_HELP = [
  'Tira de 512 × 1 (el sector k_y = 0), m = 1,4: onda plana de la banda en k₀ = 2π·16/512 con ρ̄ = 0,5; g baja a g_sub/8 en una región de 10 celdas (supersónica, Mach 2,45) y V(x) deja la onda plana estacionaria. En el toro la región tiene un horizonte negro a la entrada y uno blanco a la salida: con la dispersión superlumínica de Bogoliubov es un láser de agujero negro (Corley y Jacobson, 1999). La vista es la cascada de δn/ρ̄ (tiempo hacia abajo, la región supersónica teñida). Con m = 0,5 la resonancia paramétrica de §2.7 sería 6 veces más rápida y lo taparía.',
  'Tira de 512 × 1, m = 1,35, región supersónica de 240 celdas formada con una rampa smoothstep de 6000 pasos (el horizonte aparece hacia el paso 3700). El vacío cuántico entra como medio cuanto por modo de Bogoliubov (Wigner truncado) y su covarianza se propaga exactamente con la jacobiana del paso, sin ruido. El mapa es ξ·G(x, x′)/ρ̄ (x′ horizontal, x vertical, ±0,05): el lóbulo negativo que sale del horizonte es el fonón de Hawking (aguas arriba) correlacionado con su compañero (aguas abajo). Con un salto brusco aparece el Hawking estimulado.',
  'Disco de muros de R = 76 = 9,5ξ (m = 1,4, ξ = 8) con un vórtice de carga 2 y una semilla cuadrupolar de 10⁻³. Dentro de r_e = 3,17ξ (círculo amarillo) la velocidad azimutal supera a la del sonido local: es la ergorregión. Con R/ξ en la ventana de ~8,6–10,5 el vórtice se divide en dos de carga 1: los modos de energía negativa atrapados en la ergorregión se reflejan en el borde y crecen (Giacomelli y Carusotto, 2020). Fuera de las ventanas es estable.',
  'Dos anillos de R = 20 en 96³ (m = 0,5, g = −0,03), separados 44 en z y 18 en y, con circulaciones que los acercan. Reconectan hacia el paso 675 de forma suave a la escala ξ (en el fluido de Euler sería una singularidad) y se separan más deprisa de lo que se acercan. Encima se dibujan las líneas localizadas con precisión de subcelda, una componente por color.',
  'El vacío de Dirac restringido a un intervalo es térmico respecto al generador de su flujo conforme, con T = 1/2π (Bisognano y Wichmann, 1975): cerca de cada borde el generador es el de Rindler, el efecto Unruh. Se calcula con el mar lleno de Wilson–Dirac 1D (r = 1, m = 0) en la cadena infinita (integral en k) y el generador de red con pesos x(ℓ − x)/ℓ; con dt > 0, el mar de Floquet del Trotter simétrico de §2.25.',
];

export const AN_HELP_EN = [
  '512 × 1 strip (k_y = 0 sector), m = 1.4: band plane wave at k₀ = 2π·16/512 with ρ̄ = 0.5; g drops to g_sub/8 across a 10-cell supersonic region (Mach 2.45) while V(x) keeps the plane wave stationary. On the torus this forms a black-hole horizon at entry and a white-hole horizon at exit: with superluminal Bogoliubov dispersion it becomes a black-hole laser (Corley & Jacobson, 1999). The view shows the δn/ρ̄ waterfall (time downward, supersonic region shaded). At m = 0.5 the §2.7 parametric resonance would grow 6× faster and obscure it.',
  '512 × 1 strip, m = 1.35, 240-cell supersonic region formed with a 6000-step smoothstep ramp (horizon forms around step 3700). Quantum vacuum fluctuations enter as half a quantum per Bogoliubov mode (truncated Wigner) and their covariance is propagated exactly via the step Jacobian, without sampling noise. The map shows ξ·G(x, x′)/ρ̄ (x′ horizontal, x vertical, ±0.05): the negative lobe emerging from the horizon is the upstream Hawking phonon correlated with its downstream partner. A sharp step triggers stimulated Hawking emission.',
  'Walled disk of R = 76 = 9.5ξ (m = 1.4, ξ = 8) with a charge-2 vortex and a 10⁻³ quadrupolar seed. Inside r_e = 3.17ξ (yellow circle) the azimuthal speed exceeds local sound speed: the ergoregion. For R/ξ in the ~8.6–10.5 window the vortex splits into two charge-1 vortices: negative-energy modes trapped inside the ergoregion reflect off the wall and grow (Giacomelli & Carusotto, 2020). Outside those windows it remains stable.',
  'Two R = 20 rings in 96³ (m = 0.5, g = −0.03), separated by 44 in z and 18 in y with approaching circulations. They reconnect smoothly around step 675 at scale ξ (an Euler fluid would form a singularity) and separate faster than they approach. Sub-cell localized vortex lines are overlaid, one color per connected component.',
  'The Dirac vacuum restricted to an interval is thermal with respect to its conformal-flow generator at T = 1/2π (Bisognano & Wichmann, 1975): near each endpoint the generator approaches the Rindler boost (the Unruh effect). Computed from the filled 1D Wilson–Dirac sea (r = 1, m = 0) on the infinite chain (k-integral) and the lattice generator with weights x(ℓ − x)/ℓ; for dt > 0, the symmetric Trotter Floquet sea of §2.25.',
];

export function getAnalogHelp(st) {
  const idx = Math.max(0, Math.min(AN_HELP.length - 1, st | 0));
  return bi(AN_HELP[idx], AN_HELP_EN[idx]);
}

export function analogUI() {
  const st = readInt('an-setup', 0, 0, 4);
  for (let k = 0; k < 5; k++) {
    document.querySelectorAll('.an-s' + k).forEach((e) => { e.hidden = k !== st; });
  }
}

export function analogEnsureGrid() {
  const g = AN_GRID[readInt('an-setup', 0, 0, 4)];
  if (g && S.grid !== g) {
    createUniverse(g);
    $('grid').value = g;
  }
}

let analogProbeSeq = 0;
let analogProbeInFlight = 0;

/** Invalidates any in-flight analog background probe, clears its timer, and stops idle background worker work. */
export function cancelAnalogProbe() {
  analogProbeSeq++;
  clearAnalogTimer();
  if (analogProbeInFlight > 0) {
    cancelBackgroundWork();
  }
}

export function analogConfigure() {
  cancelAnalogProbe();
  const probeSeq = analogProbeSeq;
  const u = S.u;
  if (!u) return;
  let st = readInt('an-setup', 0, 0, 4);
  if (st === 3 && S.dim !== 3) st = 0;
  if (st <= 2 && S.dim !== 2) st = 3;
  $('an-setup').value = String(st);
  analogUI();
  u.set_analog_setup(st);
  const msg = u.take_message();
  if (msg) showToast(msg, 'w-warn');
  S.spf = AN_SPF[st];
  $('s-spf').value = String(Math.min(64, AN_SPF[st]));
  $('o-spf').textContent = String(AN_SPF[st]);
  const si = st <= 1 ? u.strip_info() : null;
  const mm = (st <= 1 && si && si.length > 12) ? si[12] : u.mass();
  const gg = st <= 1 ? NaN : u.g();
  if (Number.isFinite(mm)) $('s-m').value = String(mm);
  $('o-m').textContent = fmt(mm, 3);
  if (Number.isFinite(gg)) {
    $('s-g').value = String(gg);
    $('o-g').textContent = fmt(gg, 5);
  } else {
    $('o-g').textContent = bi('perfil g(x)', 'g(x) profile');
  }
  const anRef = {
    setup: st,
    probeState: (st === 2 || st === 3) && !S.labRunning ? 'pending' : 'idle',
    t: [],
    a: [],
    b: [],
    info: null,
    fluid: null,
    pts: null,
    linfo: null,
    re: null,
    lobe: null,
    unruh: null,
  };
  S.an = anRef;
  if (st <= 1) anRef.info = Array.from(u.strip_info());
  if (st === 2 || st === 3) {
    anRef.fluid = Array.from(u.analog_fluid_info(0));
    if (!S.labRunning) {
      let retries = 0;
      const isCurrent = () => !S.crashed && S.scenario === 10 && S.an === anRef && S.u === u && analogProbeSeq === probeSeq;
      const clearProbeOut = () => {
        if (!isCurrent()) return;
        const el = $('an-out');
        if (el && (el.textContent.startsWith('calculando la tasa') || el.textContent.startsWith('computing background'))) {
          el.textContent = '';
        }
      };
      const runAnalogProbe = async () => {
        S.anTimer = null;
        if (!isCurrent()) return;
        if (isBusy()) {
          if (retries < 4) {
            retries++;
            S.anTimer = setTimeout(runAnalogProbe, 250);
          } else {
            anRef.probeState = 'failed';
            clearProbeOut();
            markDirty();
          }
          return;
        }
        analogProbeInFlight++;
        try {
          const f0 = anRef.fluid;
          if (f0 && f0.length >= 7 && Number.isFinite(f0[3]) && f0[3] > 0) {
            if (!isCurrent()) return;
            if (isBusy()) {
              anRef.probeState = 'failed';
              clearProbeOut();
              return;
            }
            const pr = Array.from(await runInWorker(
              'parametric_resonance',
              [f0[0], f0[2], f0[3], S.dim === 3 ? 3 : 2, st === 2 ? 1024 : 96, 0],
              { background: true },
            ));
            if (!isCurrent()) return;
            anRef.fluid = [...f0.slice(0, 7), pr[0]];
          }
          if (st === 2 && Number.isFinite(anRef.fluid[4]) && anRef.fluid[4] > 0) {
            if (!isCurrent()) return;
            if (isBusy()) {
              anRef.probeState = 'failed';
              clearProbeOut();
              return;
            }
            const re = Array.from(await runInWorker(
              'vortex_radial_bdg',
              [2, Math.min(76, Math.min(S.W, S.H) / 2 - 2) / anRef.fluid[4], 2],
              { background: true },
            ));
            if (!isCurrent()) return;
            anRef.re = re;
          }
          if (!isCurrent()) return;
          anRef.probeState = 'done';
          clearProbeOut();
          markDirty();
        } catch (err) {
          if (typeof WebAssembly !== 'undefined' && err instanceof WebAssembly.RuntimeError) {
            haltWithFatalError(err);
            return;
          }
          if (!isCurrent()) return;
          anRef.probeState = 'failed';
          clearProbeOut();
          markDirty();
          if (err instanceof CancelledError) return;
          console.error('Analog background probe error:', err);
        } finally {
          analogProbeInFlight = Math.max(0, analogProbeInFlight - 1);
        }
      };
      S.anTimer = setTimeout(runAnalogProbe, 80);
    }
  }
  $('an-help').textContent = getAnalogHelp(st);
  $('an-out').textContent = (st === 2 || st === 3) && !S.labRunning
    ? bi('calculando la tasa paramétrica del fondo…', 'computing background parametric rate…')
    : '';
  resetHistory();
  markDirty();
}

export function phase11Click() {
  return S.scenario === 10;
}

export function phase11Analysis(stepChanged) {
  if (S.scenario !== 10 || !S.an) return false;
  const u = S.u;
  const a = S.an;
  const t = u.time_step();
  if (stepChanged) {
    if (a.setup === 0) { a.t.push(t); a.a.push(u.background_deviation()); }
    if (a.setup === 2) { a.t.push(t); a.a.push(u.vortex_multipole(2, 24)); a.b.push(u.vortex_multipole(1, 24)); refreshVortices(); }
    if (a.setup === 3 && (S.frame % 30 === 0 || !a.linfo)) {
      a.t.push(t);
      a.a.push(u.vortex_line_distance());
      a.linfo = Array.from(u.vortex_line_info());
      a.pts = readVortexLinePoints(u, f32view);
    }
    if (a.t.length > 2256) {
      const drop = a.t.length - 2000;
      for (const k of ['t', 'a', 'b']) if (a[k].length >= drop) a[k].splice(0, drop);
    }
    pushCapped(S.hist, { t, ipr: 0, n: 0 }, 600);
    if (S.sol.length !== 0 || S.solCount !== 0) {
      S.sol = [];
      S.solCount = 0;
      S.solVersion++;
    }
  }
  const outTxt = $('an-out').textContent;
  if (a.fluid && Number.isFinite(a.fluid[7]) && (outTxt.startsWith('calculando la tasa') || outTxt.startsWith('computing background'))) {
    $('an-out').textContent = '';
  }
  return true;
}

export function phase11HUD(lines) {
  if (S.scenario !== 10 || !S.an) return;
  const u = S.u;
  const a = S.an;
  if (a.setup <= 1 && a.info) {
    const i = a.info;
    lines[1] = bi(
      `${a.setup === 0 ? 'Láser de agujero negro' : 'Hawking espontáneo (por lotes)'}: tira de ${i[0]} × 1, m = ${fmt(i[12], 3)} (m* = ${fmt(i[13], 3)}), k₀ = ${fmt(i[14], 4)}   v = ${fmt(i[1], 5)}   c_s = ${fmt(i[2], 5)} y ${fmt(i[3], 5)}   Mach ${fmt(i[4], 3)} (subsónica) y ${fmt(i[5], 3)} (supersónica)`,
      `${a.setup === 0 ? 'Black-hole laser' : 'Spontaneous Hawking (batch)'}: ${i[0]} × 1 strip, m = ${fmt(i[12], 3)} (m* = ${fmt(i[13], 3)}), k₀ = ${fmt(i[14], 4)}   v = ${fmt(i[1], 5)}   c_s = ${fmt(i[2], 5)} & ${fmt(i[3], 5)}   Mach ${fmt(i[4], 3)} (subsonic) & ${fmt(i[5], 3)} (supersonic)`,
    );
    lines[2] = bi(
      `ξ = ${fmt(i[6], 3)} y ${fmt(i[7], 3)}   horizontes: negro en x = ${fmt(i[8], 2)}, blanco en x = ${fmt(i[9], 2)}   tasa paramétrica del fondo: ${e3(i[15])} y ${e3(i[16])} por paso`,
      `ξ = ${fmt(i[6], 3)} & ${fmt(i[7], 3)}   horizons: black at x = ${fmt(i[8], 2)}, white at x = ${fmt(i[9], 2)}   background parametric rate: ${e3(i[15])} & ${e3(i[16])} per step`,
    );
    if (a.setup === 0) {
      const sT = fmt(u.strip_time(), 0);
      const bDev = e3(u.background_deviation());
      lines[3] = bi(
        `paso ${sT}: desviación del fondo ‖ψ − e^{iφ}ψ₀‖ = ${bDev} (‖ψ₀‖ = ${fmt(Math.sqrt(i[11]), 2)}); crece a la tasa del BdG (≈ 2,85·10⁻⁴ por paso)`,
        `step ${sT}: background deviation ‖ψ − e^{iφ}ψ₀‖ = ${bDev} (‖ψ₀‖ = ${fmt(Math.sqrt(i[11]), 2)}); grows at BdG rate (≈ 2.85e-4 per step)`,
      );
    } else {
      const hSize = u.hawking_map_size();
      lines[3] = bi(
        `mapa ${hSize ? `de ${hSize}² filas en el paso ${a.mapT}${a.lobe ? `; lóbulo: v_d = ${fmt(a.lobe[0], 4)}, ξG/ρ̄ = ${e3(a.lobe[1])}` : ''}` : 'sin calcular: pulsa «Calcular el mapa»'}`,
        `map ${hSize ? `${hSize}² rows at step ${a.mapT}${a.lobe ? `; lobe: v_d = ${fmt(a.lobe[0], 4)}, ξG/ρ̄ = ${e3(a.lobe[1])}` : ''}` : 'not computed yet: click "Compute map"'}`,
      );
    }
  }
  if ((a.setup === 2 || a.setup === 3) && a.fluid) {
    const f = a.fluid;
    lines[1] = bi(
      `superfluido: m = ${fmt(f[0], 3)} (m* = ${fmt(f[1], 3)})   g = ${fmt(f[2], 5)}   ρ̄ = ${fmt(f[3], 2)}   ξ = ${fmt(f[4], 3)}   c_s = ${fmt(f[5], 5)}   cuanto de circulación 2π/m* = ${fmt(f[6], 3)}   tasa paramétrica del fondo: ${Number.isFinite(f[7]) ? e3(f[7]) + ' por paso' : (a.probeState === 'pending' ? 'calculando…' : '—')}`,
      `superfluid: m = ${fmt(f[0], 3)} (m* = ${fmt(f[1], 3)})   g = ${fmt(f[2], 5)}   ρ̄ = ${fmt(f[3], 2)}   ξ = ${fmt(f[4], 3)}   c_s = ${fmt(f[5], 5)}   circulation quantum 2π/m* = ${fmt(f[6], 3)}   background parametric rate: ${Number.isFinite(f[7]) ? e3(f[7]) + ' per step' : (a.probeState === 'pending' ? 'computing…' : '—')}`,
    );
    if (a.setup === 2) {
      const n = a.a.length;
      const q = n ? a.a[n - 1] : NaN;
      const dp = n ? a.b[n - 1] : NaN;
      const dqRatio = (Number.isFinite(q) && Math.abs(q) > 1e-30) ? dp / q : NaN;
      const xi = Number.isFinite(f[4]) && f[4] > 0 ? f[4] : NaN;
      lines[2] = bi(
        `disco de R = ${fmt(Math.min(76, S.W / 2 - 2), 1)} = ${fmt(Math.min(76, S.W / 2 - 2) / xi, 2)}ξ   ergorregión r_e = ${a.re ? fmt(a.re[0], 3) + 'ξ' : '…'}   BdG radial: Im ω = ${a.re ? fmt(a.re[1], 4) + '·ρ̄f′ = ' + e3(a.re[1] * f[3] * Math.abs(f[2]) / (1 + f[3]) ** 2) + ' por paso' : '…'}`,
        `disk R = ${fmt(Math.min(76, S.W / 2 - 2), 1)} = ${fmt(Math.min(76, S.W / 2 - 2) / xi, 2)}ξ   ergoregion r_e = ${a.re ? fmt(a.re[0], 3) + 'ξ' : '…'}   radial BdG: Im ω = ${a.re ? fmt(a.re[1], 4) + '·ρ̄f′ = ' + e3(a.re[1] * f[3] * Math.abs(f[2]) / (1 + f[3]) ** 2) + ' per step' : '…'}`,
      );
      lines[3] = bi(
        `cuadrupolo del núcleo ${e3(q)}   dipolo/cuadrupolo ${e3(dqRatio)}   vórtices ${S.vort.length}`,
        `core quadrupole ${e3(q)}   dipole/quadrupole ${e3(dqRatio)}   vortices ${S.vort.length}`,
      );
    } else {
      const l = a.linfo || [];
      lines[2] = bi(
        `líneas de vórtice: ${l[0] ?? '…'} componentes, ${l[1] ?? '…'} puntos (subcelda), ${l[2] ?? '…'} fuera de las dos mayores   distancia mínima δ = ${l.length ? fmt(l[3], 3) : '…'} (0 = unidas)`,
        `vortex lines: ${l[0] ?? '…'} components, ${l[1] ?? '…'} points (sub-cell), ${l[2] ?? '…'} outside the two largest   min distance δ = ${l.length ? fmt(l[3], 3) : '…'} (0 = joined)`,
      );
      lines[3] = bi(
        'vista MIP de |ψ|²: las líneas se dibujan encima, un color por componente',
        'MIP view of |ψ|²: vortex lines overlaid, one color per component',
      );
    }
  }
  if (a.setup === 4) {
    lines[1] = bi(
      'Unruh de fermiones con el mar lleno: no usa la malla (panel de gravedad análoga y laboratorio de pares)',
      'Fermion Unruh effect with filled Dirac sea: does not use the main grid (analog gravity panel & pair lab)',
    );
    lines[2] = bi(
      'Wilson–Dirac 1D (r = 1, m = 0), cadena infinita por una integral en k (8192 puntos); generador con pesos x(ℓ − x)/ℓ',
      '1D Wilson–Dirac (r = 1, m = 0), infinite chain via k-integral (8192 pts); entanglement generator with weights x(ℓ − x)/ℓ',
    );
    lines[3] = bi(
      'T = 1/2π (Bisognano–Wichmann): cerca de cada borde, el generador es el de Rindler',
      'T = 1/2π (Bisognano–Wichmann): near each boundary the generator approaches the Rindler boost',
    );
  }
}

export function phase11Warnings(warn) {
  if (S.scenario !== 10) return;
  warn.push(['w-info', bi(
    'Gravedad análoga: la cinemática de campos en una métrica efectiva que fija el flujo, como en los experimentos con átomos fríos; no son las ecuaciones de Einstein y los horizontes no tienen entropía de Bekenstein–Hawking. Que la analogía funcione no prueba que el vacío sea un superfluido (§2.28).',
    'Analog gravity: field kinematics in a flow-fixed effective metric, as in ultracold-atom experiments; not Einstein’s equations, and horizons carry no Bekenstein–Hawking entropy. The analogy working does not imply the vacuum is a superfluid (§2.28).',
  )]);
}

export function phase11Diag(x1, y0, w, h) {
  if (S.scenario !== 10 || !S.an) return false;
  const a = S.an;
  const dpr = safeDpr();
  if (a.setup === 4 && a.unruh && a.unruh.length > 0) {
    drawAxes(dctx, x1, y0, w, h, bi(
      'Unruh: ocupación de los modos del generador frente a Fermi–Dirac (T = 1/2π)',
      'Unruh: generator mode occupation vs. Fermi–Dirac (T = 1/2π)',
    ));
    const X = (x) => x1 + (x + 8) / 16 * w;
    const Y = (n) => y0 + h - n * Math.max(1, h - 20 * dpr);
    const mr = 3 * dpr;
    dctx.save();
    dctx.beginPath();
    dctx.rect(x1, y0, w, h);
    dctx.clip();
    dctx.strokeStyle = '#8b95a7';
    dctx.setLineDash([4 * dpr, 4 * dpr]);
    dctx.beginPath();
    for (let x = -8; x <= 8; x += 0.1) {
      const y = Y(1 / (Math.exp(x) + 1));
      if (x === -8) dctx.moveTo(X(x), y);
      else dctx.lineTo(X(x), y);
    }
    dctx.stroke();
    dctx.setLineDash([]);
    dctx.fillStyle = '#6cb6ff';
    for (const p of a.unruh) {
      if (!Number.isFinite(p.x) || !Number.isFinite(p.n)) continue;
      dctx.fillRect(X(p.x) - mr, Y(p.n) - mr, 2 * mr, 2 * mr);
    }
    dctx.restore();
    return true;
  }
  if (a.setup === 1 && a.lobe && a.lobe.length >= 6) {
    drawAxes(dctx, x1, y0, w, h, bi(
      'Hawking: promedio por rayos de ξG/ρ̄ desde el horizonte frente a la velocidad aguas abajo',
      'Hawking: horizon ray average of ξG/ρ̄ vs. downstream velocity',
    ));
    const v = [];
    const g = [];
    for (let k = 4; k + 1 < a.lobe.length; k += 2) {
      v.push(a.lobe[k]);
      g.push(a.lobe[k + 1]);
    }
    const finiteV = v.filter((x, i) => Number.isFinite(x) && Number.isFinite(g[i]));
    const finiteG = g.filter((y, i) => Number.isFinite(v[i]) && Number.isFinite(y));
    if (finiteV.length >= 2) {
      const gmin = Math.min(...finiteG);
      const gmax = Math.max(0, ...finiteG);
      const v0 = finiteV[0];
      const v1 = finiteV[finiteV.length - 1];
      const vSpan = v1 - v0;
      const X = (x) => x1 + (Math.abs(vSpan) > 1e-12 ? (x - v0) / vSpan * w : 0);
      const Y = (y) => y0 + 20 * dpr + (gmax - y) / Math.max(1e-12, gmax - gmin) * Math.max(1, h - 30 * dpr);
      dctx.save();
      dctx.beginPath();
      dctx.rect(x1, y0, w, h);
      dctx.clip();
      dctx.strokeStyle = '#6cb6ff';
      dctx.lineWidth = 1.5 * dpr;
      dctx.beginPath();
      let st = false;
      for (let i = 0; i < v.length; i++) {
        if (!Number.isFinite(v[i]) || !Number.isFinite(g[i])) {
          st = false;
          continue;
        }
        if (st) dctx.lineTo(X(v[i]), Y(g[i]));
        else { dctx.moveTo(X(v[i]), Y(g[i])); st = true; }
      }
      dctx.stroke();
      dctx.restore();
      dctx.fillStyle = '#8b95a7';
      dctx.fillText(bi(
        `v_d de ${v0} a ${v1}; mínimo ${fmt(a.lobe[0], 4)} (${e3(a.lobe[1])})`,
        `v_d from ${v0} to ${v1}; min ${fmt(a.lobe[0], 4)} (${e3(a.lobe[1])})`,
      ), x1 + 6 * dpr, y0 + h - 4 * dpr);
    }
    return true;
  }
  if (!a.t || a.t.length < 2) return false;
  const title = a.setup === 0
    ? bi('láser: log₁₀ de la desviación del fondo (discontinua: BdG)', 'laser: log₁₀ background deviation (dashed: BdG)')
    : a.setup === 2
      ? bi('división: log₁₀ del cuadrupolo (azul) y del dipolo (naranja)', 'splitting: log₁₀ quadrupole (blue) and dipole (orange)')
      : bi('reconexión: distancia mínima δ entre las líneas', 'reconnection: minimum line distance δ');
  drawAxes(dctx, x1, y0, w, h, title);
  const logy = a.setup !== 3;
  const ys = a.a.map((v) => (logy ? (v > 0 ? Math.log10(v) : NaN) : v));
  const ys2 = a.setup === 2 ? a.b.map((v) => (v > 0 ? Math.log10(v) : NaN)) : [];
  const all = ys.concat(ys2).filter(Number.isFinite);
  if (!all.length) return true;
  let lmin = Math.min(...all);
  let lmax = Math.max(...all);
  if (lmax - lmin < 1) lmax = lmin + 1;
  const t0 = a.t[0];
  const t1 = a.t[a.t.length - 1];
  const X = (t) => x1 + (t - t0) / Math.max(1, t1 - t0) * w;
  const Y = (l) => y0 + h - (l - lmin) / (lmax - lmin) * Math.max(1, h - 20 * dpr);
  dctx.save();
  dctx.beginPath();
  dctx.rect(x1, y0, w, h);
  dctx.clip();
  for (const [arr, col] of [[ys, '#6cb6ff'], [ys2, '#f0883e']]) {
    dctx.strokeStyle = col;
    dctx.lineWidth = 1.5 * dpr;
    dctx.beginPath();
    let st = false;
    arr.forEach((l, i) => {
      if (!Number.isFinite(l)) {
        st = false;
        return;
      }
      if (st) dctx.lineTo(X(a.t[i]), Y(l));
      else { dctx.moveTo(X(a.t[i]), Y(l)); st = true; }
    });
    dctx.stroke();
  }
  if (a.setup === 0 && ys.length > 2) {
    const i0 = ys.findIndex(Number.isFinite);
    if (i0 >= 0) {
      const l0 = ys[i0];
      const r = 2.851e-4 / Math.LN10;
      dctx.strokeStyle = '#8b95a7';
      dctx.setLineDash([4 * dpr, 4 * dpr]);
      dctx.beginPath();
      dctx.moveTo(X(a.t[i0]), Y(l0));
      dctx.lineTo(X(t1), Y(Math.min(lmax, l0 + r * (t1 - a.t[i0]))));
      dctx.stroke();
      dctx.setLineDash([]);
    }
  }
  dctx.restore();
  dctx.fillStyle = '#8b95a7';
  dctx.fillText(`t = ${t0} … ${t1}`, x1 + w - 120 * dpr, y0 + h - 4 * dpr);
  return true;
}

export function phase11Overlay(sx, sy, dpr) {
  if (S.scenario !== 10 || !S.an) return;
  const a = S.an;
  if (a.setup === 0 && a.info && Number.isFinite(a.info[0]) && a.info[0] > 0) {
    octx.strokeStyle = '#f2cc60';
    octx.setLineDash([4 * dpr, 4 * dpr]);
    octx.lineWidth = 1 * dpr;
    for (const x of [a.info[8], a.info[9]]) {
      if (!Number.isFinite(x)) continue;
      const X = x / a.info[0] * S.W * sx;
      octx.beginPath();
      octx.moveTo(X, 0);
      octx.lineTo(X, S.H * sy);
      octx.stroke();
    }
    octx.setLineDash([]);
  }
  if (a.setup === 1 && a.info && Number.isFinite(a.info[0]) && a.info[0] > 0 && S.u.hawking_map_size() > 0) {
    const W0 = a.info[0];
    const P = (x, xp) => [xp / W0 * S.W * sx, (S.H - x / W0 * S.H) * sy];
    const xh = a.info[8];
    const x2 = a.info[9];
    octx.lineWidth = 1 * dpr;
    octx.strokeStyle = '#f2cc60';
    octx.setLineDash([4 * dpr, 4 * dpr]);
    for (const [p, q] of [[P(xh, 0), P(xh, W0)], [P(0, xh), P(W0, xh)], [P(0, x2), P(W0, x2)]]) {
      octx.beginPath();
      octx.moveTo(...p);
      octx.lineTo(...q);
      octx.stroke();
    }
    const s = (a.mapT || 0) - (a.mapRamp ? 3687 : 0);
    const vu = 0.0061;
    for (const [vd, col] of [[a.info[1] - a.info[3], '#8b95a7'], [a.lobe ? a.lobe[0] : 0.003, '#ffffff']]) {
      octx.strokeStyle = col;
      octx.beginPath();
      octx.moveTo(...P(xh, xh));
      octx.lineTo(...P(xh - vu * s, xh + vd * s));
      octx.stroke();
    }
    octx.setLineDash([]);
  }
  if (a.setup === 2) {
    const R = Math.min(76, Math.min(S.W, S.H) / 2 - 2);
    const c = [S.W / 2 - 0.5, S.H / 2 - 0.5];
    const rx = R * sx;
    const ry = R * sy;
    if (Number.isFinite(rx) && rx > 0 && Number.isFinite(ry) && ry > 0) {
      octx.lineWidth = 1 * dpr;
      octx.strokeStyle = '#8b95a7';
      octx.beginPath();
      octx.ellipse((c[0] + 0.5) * sx, (c[1] + 0.5) * sy, rx, ry, 0, 0, 2 * Math.PI);
      octx.stroke();
    }
    if (a.re && a.fluid) {
      const erx = a.re[0] * a.fluid[4] * sx;
      const ery = a.re[0] * a.fluid[4] * sy;
      if (Number.isFinite(erx) && erx > 0 && Number.isFinite(ery) && ery > 0) {
        octx.strokeStyle = '#f2cc60';
        octx.setLineDash([4 * dpr, 4 * dpr]);
        octx.beginPath();
        octx.ellipse((c[0] + 0.5) * sx, (c[1] + 0.5) * sy, erx, ery, 0, 0, 2 * Math.PI);
        octx.stroke();
        octx.setLineDash([]);
      }
    }
    drawVortexRings(octx, S.vort, sx, sy, dpr);
  }
  if (a.setup === 3 && a.pts) {
    const cols = ['#6cb6ff', '#f0883e', '#ffffff'];
    for (let i = 0; i + 3 < a.pts.length; i += 4) {
      octx.fillStyle = cols[Math.min(2, a.pts[i + 3])];
      octx.fillRect(a.pts[i] * sx - dpr, a.pts[i + 1] * sy - dpr, 2 * dpr, 2 * dpr);
    }
  }
}
