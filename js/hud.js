// Layer 4: Live telemetry HUD, soliton analysis, particle inspector, and population table.

import {
  $,
  readFinite,
  readInt,
  pushCapped,
  minImage,
  fmt,
  e3,
} from './utils.js';
import {
  bi,
  getLang,
  tr,
} from './i18n.js';
import {
  drawHistogram,
} from './plots.js';
import {
  PL,
  S,
  f32view,
  registerHudUpdater,
  consumeWasmMessage,
  U,
  refreshVortices,
  readHiggsVortices,
} from './state.js';
import {
  phase9HUD,
} from './pair-lab.js';
import {
  phase7Analysis,
  phase7HUD,
  phase8Analysis,
  phase8HUD,
  phase8Warnings,
  phase10Analysis,
  phase10HUD,
  phase10Warnings,
  phase11Analysis,
  phase11HUD,
  phase11Warnings,
} from './phases.js';

export function refreshAnalysis(force = false) {
  if (!S.u) return false;
  const t = S.u.time_step();
  const stepChanged = force || t !== S.lastAnalysedStep;
  if (!stepChanged) return false;
  S.lastAnalysedStep = t;

  if (phase8Analysis(stepChanged) || phase10Analysis(stepChanged) || phase11Analysis(stepChanged)) return true;
  if (S.u.higgs_mode() !== 0) {
    S.hvort = S.u.higgs_mode() === 1 ? readHiggsVortices() : [];
    pushCapped(S.hist, { t, ipr: 0, n: S.hvort.length }, 600);
    if (S.sol.length !== 0 || S.solCount !== 0) {
      S.sol = [];
      S.solCount = 0;
      S.solVersion++;
    }
    return true;
  }
  if (phase7Analysis(stepChanged)) return true;
  if (S.scenario === 2 && S.wallX != null) {
    const yc = S.u.centroid_window(1, S.wallX, S.H / 2, 0, Math.max(S.W, S.H), 1);
    if (S.wallTrack && t > S.wallTrack.t) {
      S.wallTrack.v = minImage(yc - S.wallTrack.y, S.H) / (t - S.wallTrack.t);
    }
    S.wallTrack = { t, y: yc, v: S.wallTrack ? S.wallTrack.v : NaN };
  }
  if (S.scenario === 1) {
    refreshVortices();
    pushCapped(S.hist, { t, ipr: S.u.ipr(), n: S.vort.length }, 600);
    if (S.sol.length !== 0 || S.solCount !== 0) {
      S.sol = [];
      S.solCount = 0;
      S.solVersion++;
    }
    return true;
  }
  if (S.scenario === 2) {
    if (
      S.dim === 2
      && typeof S.u.em_mode === 'function'
      && S.u.em_mode() !== 0
      && typeof S.u.gauge_group === 'function'
      && S.u.gauge_group() === 1
      && typeof S.u.dirac_band_population === 'function'
      && (force || S.diracBandPopStep < 0 || S.frame % 60 === 0)
    ) {
      S.diracBandPop = S.u.dirac_band_population();
      S.diracBandPopStep = t;
    }
    pushCapped(S.hist, { t, ipr: S.u.ipr(), n: 0 }, 600);
    if (S.sol.length !== 0 || S.solCount !== 0) {
      S.sol = [];
      S.solCount = 0;
      S.solVersion++;
    }
    return true;
  }
  const prevCount = S.solCount;
  let n = S.u.analyze_solitons();
  if (typeof S.u.soliton_stats_len === 'function') {
    n = Math.min(n, Math.floor(S.u.soliton_stats_len() / 12));
  }
  S.solCount = n;
  const st = n > 0 ? f32view(S.u.soliton_stats_ptr(), n * 12) : new Float32Array(0);
  S.sol = [];
  for (let i = 0; i < n; i++) {
    const o = i * 12;
    const id = st[o];
    if (!S.firstSeen.has(id)) S.firstSeen.set(id, t);
    S.sol.push({
      id,
      N: st[o + 1],
      x: st[o + 2],
      y: st[o + 3],
      z: st[o + 4],
      vx: st[o + 5],
      vy: st[o + 6],
      vz: st[o + 7],
      rg: st[o + 8],
      peak: st[o + 9],
      omega: st[o + 10],
      type: st[o + 11],
      age: t - S.firstSeen.get(id),
    });
  }
  if (S.firstSeen.size > 4000) {
    const keep = new Set(S.sol.map((s) => s.id));
    for (const k of S.firstSeen.keys()) if (!keep.has(k)) S.firstSeen.delete(k);
  }
  pushCapped(S.hist, { t, ipr: S.u.ipr(), n }, 600);
  if (n > 0 || prevCount > 0) {
    S.solVersion++;
  }
  return true;
}

export function updateHUD() {
  const u = S.u;
  if (!u) return;
  if (!S.crashed && !S.labRunning) {
    consumeWasmMessage(u, 'w-warn');
  }
  const curStep = u.time_step();
  const m = u.mass();
  const g = u.g();
  const emax = u.e_max();
  const cap = u.capacity();
  const hm = S.scenario === 6 ? 0 : u.higgs_mode();
  const needBaseNorms = hm === 0 && (S.scenario === 0 || S.scenario === 1);
  const isDirac2D = S.scenario === 2 && S.dim === 2;
  const totalNorm = (needBaseNorms || isDirac2D) ? u.total_norm() : 0;
  const maxDens = needBaseNorms ? u.max_density() : 0;
  const capAct = needBaseNorms ? u.capacity_activity() : 0;
  const effMass = needBaseNorms ? u.effective_mass() : 0;
  const ipr = S.hist.length ? S.hist[S.hist.length - 1].ipr : (needBaseNorms ? u.ipr() : 0);
  const iprInf = 1 + 1 / S.nc;
  const ratio = m > 0 ? g * emax / m : Infinity;
  const thalf = ratio > 0 && Number.isFinite(ratio) ? 1e3 * Math.pow(1 / ratio, 2.8) : Infinity;
  const normStr = U.norm(totalNorm);
  const maxEStr = fmt(maxDens, 3);
  const capStr = cap > 0 ? fmt(cap, 1) : tr('no_cap');
  const capPct = fmt(100 * capAct, 1);
  const effMassStr = fmt(effMass, 3);
  const lines = [
    `${S.dim}D  ${S.dim === 3 ? `${S.W}×${S.H}×${S.D}` : `${S.W}×${S.H}`}   ${S.paused ? '—' : fmt(S.fps, 0)} FPS   t = ${U.time(curStep)}   ${S.paused ? tr('paused_tag') : ''}`,
    bi(
      `norma 𝒩 = ${normStr}   E máx = ${maxEStr}   E_cap = ${capStr}   tope activo en ${capPct} % de los pasos`,
      `norm 𝒩 = ${normStr}   max E = ${maxEStr}   E_cap = ${capStr}   cap active in ${capPct}% of steps`,
    ),
    bi(
      `solitones = ${S.solCount}   IPR = ${fmt(ipr, 2)} (ruido de temperatura infinita: ${fmt(iprInf, 2)})`,
      `solitons = ${S.solCount}   IPR = ${fmt(ipr, 2)} (infinite-temperature noise: ${fmt(iprInf, 2)})`,
    ),
    bi(
      `m = ${U.energy(m)} (masa ${U.mass(m)})   m* = ${effMassStr}   g·E_max/m = ${fmt(ratio, 3)}   vida media orientativa t½ ≈ ${Number.isFinite(thalf) ? U.time(Math.round(thalf)) : '—'} (estimación 2D, modelo base)`,
      `m = ${U.energy(m)} (mass ${U.mass(m)})   m* = ${effMassStr}   g·E_max/m = ${fmt(ratio, 3)}   rough half-life t½ ≈ ${Number.isFinite(thalf) ? U.time(Math.round(thalf)) : '—'} (2D base-model estimate)`,
    ),
  ];
  if (S.scenario === 1) {
    const spont = Math.max(0, S.vort.length - S.vortImprinted);
    const xiStr = U.len(u.healing_length());
    const csStr = U.vel(u.sound_speed());
    lines[2] = bi(
      `vórtices = ${S.vort.length} (imprimidos ${S.vortImprinted}, espontáneos ${spont})   carga topológica total = ${S.vortCharge}`,
      `vortices = ${S.vort.length} (imprinted ${S.vortImprinted}, spontaneous ${spont})   total topological charge = ${S.vortCharge}`,
    );
    lines.push(bi(
      `superfluido: ξ = ${xiStr}   c_s = ${csStr}   (el sonido hace de "luz" con velocidad c_s)`,
      `superfluid: ξ = ${xiStr}   c_s = ${csStr}   (sound acts as "light" at speed c_s)`,
    ));
  }
  if (isDirac2D) {
    const dNorm = fmt(totalNorm, 6);
    const dCx = fmt(u.center_of_mass(0), 2);
    const dCy = fmt(u.center_of_mass(1), 2);
    const dSx = fmt(u.dirac_spin(0), 3);
    const dSy = fmt(u.dirac_spin(1), 3);
    const dSz = fmt(u.dirac_spin(2), 3);
    lines[2] = bi(
      `Dirac 2D: norma = ${dNorm}   ⟨x⟩ = ${dCx}   ⟨y⟩ = ${dCy}   ⟨σ⟩ = (${dSx}, ${dSy}, ${dSz})`,
      `Dirac 2D: norm = ${dNorm}   ⟨x⟩ = ${dCx}   ⟨y⟩ = ${dCy}   ⟨σ⟩ = (${dSx}, ${dSy}, ${dSz})`,
    );
    lines[3] = bi(
      `m = ${U.energy(m)} (masa ${U.mass(m)})   c = 1 celda/paso   ω(k = 0) = m`,
      `m = ${U.energy(m)} (mass ${U.mass(m)})   c = 1 cell/step   ω(k = 0) = m`,
    );
    lines[1] = bi(
      'paquetes de norma 1 (una partícula cada uno)',
      'unit-norm wavepackets (one particle each)',
    );
  }
  if (hm !== 0) {
    const ms = u.higgs_masses();
    const ge = u.higgs_gauss_residuals();
    const hEn = fmt(u.higgs_energy(), 4);
    const hName = bi(
      ['', 'abeliano U(1)', 'electrodébil SU(2)×U(1)', "adjunto SU(2) ('t Hooft–Polyakov)"][hm],
      ['', 'Abelian U(1)', 'electroweak SU(2)×U(1)', "adjoint SU(2) ('t Hooft–Polyakov)"][hm],
    );
    lines[1] = bi(
      `Higgs ${hName}: la materia está en pausa   energía = ${hEn}   residuo de Gauss = ${e3(ge[0])}${hm === 2 ? ` (SU(2)), ${e3(ge[1])} (U(1))` : ''}`,
      `Higgs ${hName}: matter paused   energy = ${hEn}   Gauss residual = ${e3(ge[0])}${hm === 2 ? ` (SU(2)), ${e3(ge[1])} (U(1))` : ''}`,
    );
    if (hm === 1) {
      const r = ms[0] > 0 ? ms[1] / ms[0] : NaN;
      const reg = !Number.isFinite(r)
        ? '—'
        : Math.abs(r - 1) < 0.02
          ? bi('punto de Bogomolny', 'Bogomolny point')
          : r < 1
            ? bi('tipo I', 'type I')
            : bi('tipo II', 'type II');
      lines[2] = bi(
        `m_γ = ${fmt(ms[0], 4)}   m_H = ${fmt(ms[1], 4)}   m_H/m_γ = ${fmt(r, 3)} (${reg})   λ_L = ${U.len(ms[2])}   ξ_H = ${U.len(ms[3])}   vórtices = ${(S.hvort || []).length}`,
        `m_γ = ${fmt(ms[0], 4)}   m_H = ${fmt(ms[1], 4)}   m_H/m_γ = ${fmt(r, 3)} (${reg})   λ_L = ${U.len(ms[2])}   ξ_H = ${U.len(ms[3])}   vortices = ${(S.hvort || []).length}`,
      );
    } else if (hm === 2) {
      lines[2] = bi(
        `M_W = ${fmt(ms[0], 4)}   M_Z = ${fmt(ms[1], 4)}   cos θ_W = M_W/M_Z = ${fmt(ms[2], 4)}   m_H = ${fmt(ms[3], 4)}   el fotón no tiene masa`,
        `M_W = ${fmt(ms[0], 4)}   M_Z = ${fmt(ms[1], 4)}   cos θ_W = M_W/M_Z = ${fmt(ms[2], 4)}   m_H = ${fmt(ms[3], 4)}   photon is massless`,
      );
    } else {
      const cx = S.W / 2 - 0.5;
      const cy = S.H / 2 - 0.5;
      const cz = S.D / 2 - 0.5;
      const minSide = Math.min(S.W, S.H, S.D);
      const R = Math.max(4, Math.floor(minSide / 2) - 5);
      const hg = (typeof u.higgs_g === 'function' && u.higgs_g() > 0) ? u.higgs_g() : readFinite('s-hg', 0.5, 0.05, 1);
      const adjKey = `${curStep}|${S.W}|${S.H}|${S.D}|${R}|${ms[2]}|${hg}`;
      if (S.adjHiggsKey !== adjKey) {
        S.adjHiggsKey = adjKey;
        S.adjHiggsMass = ms[2] > 0
          ? (u.higgs_energy_in_sphere(cx, cy, cz, R) + 2 * Math.PI * u.em_kappa() / (hg * hg * R)) / ms[2]
          : NaN;
        S.adjHiggsFlux = u.monopole_flux(cx, cy, cz, R);
      }
      const mass = S.adjHiggsMass;
      const mFlux = fmt(S.adjHiggsFlux, 4);
      lines[2] = bi(
        `m_W = ${fmt(ms[0], 4)}   m_H = ${fmt(ms[1], 4)}   masa (R = ${R}) = ${fmt(mass, 4)} × 4πκv/g   flujo magnético = ${mFlux} × 4π/g`,
        `m_W = ${fmt(ms[0], 4)}   m_H = ${fmt(ms[1], 4)}   mass (R = ${R}) = ${fmt(mass, 4)} × 4πκv/g   magnetic flux = ${mFlux} × 4π/g`,
      );
    }
    const isCompact = typeof u.compact_magnetic_energy === 'function'
      ? u.compact_magnetic_energy()
      : Boolean($('chk-compact') && $('chk-compact').checked);
    const magLbl = isCompact
      ? bi('energía magnética compacta', 'compact magnetic energy')
      : bi('energía magnética no compacta', 'non-compact magnetic energy');
    const relLbl = S.relaxLeft > 0
      ? bi(`   relajando (η = 0,02, quedan ${S.relaxLeft} pasos)`, `   relaxing (η = 0.02, ${S.relaxLeft} steps left)`)
      : '';
    lines[3] = `c = √κ = ${fmt(Math.sqrt(u.em_kappa()), 3)}   s = ${u.field_substeps()}   ${magLbl}${relLbl}`;
  }
  if (S.scenario === 2 && S.wallX != null) {
    const wf = fmt(u.wall_fraction(Math.round(S.wallX), 8), 3);
    lines.push(bi(
      `pared en x = ${fmt(S.wallX, 1)}: fracción de la norma a menos de 8 celdas = ${wf}   velocidad a lo largo de ella = ${fmt(S.wallTrack ? S.wallTrack.v : NaN, 3)} celdas/paso`,
      `wall at x = ${fmt(S.wallX, 1)}: norm fraction within 8 cells = ${wf}   speed along wall = ${fmt(S.wallTrack ? S.wallTrack.v : NaN, 3)} cells/step`,
    ));
  }
  const emMode = u.em_mode();
  if (emMode !== 0 && hm === 0 && S.scenario !== 6) {
    const res = u.gauss_residual();
    const rms = u.em_e_rms();
    const emQ = fmt(u.em_q(), 4);
    const emCg = fmt(Math.sqrt(u.em_kappa()), 3);
    const emSubs = u.field_substeps();
    const emEnergy = u.em_energy();
    const emEnergyStr = e3(emEnergy);
    const gg = u.gauge_group();
    const emKind = emMode === 1 ? bi('estático', 'static') : bi('dinámico', 'dynamic');
    let el = bi(
      `U(1) ${emKind}: q = ${emQ}   c_γ = ${emCg} c   s = ${emSubs}   residuo de Gauss = ${e3(res)}   energía del campo = ${emEnergyStr}   E rms = ${e3(rms)}`,
      `U(1) ${emKind}: q = ${emQ}   c_γ = ${emCg} c   s = ${emSubs}   Gauss residual = ${e3(res)}   field energy = ${emEnergyStr}   E rms = ${e3(rms)}`,
    );
    if (S.scenario === 2 && S.dim === 2 && gg === 1) {
      if (S.diracBandPopStep !== curStep && typeof u.dirac_band_population === 'function') {
        S.diracBandPop = u.dirac_band_population();
        S.diracBandPopStep = curStep;
      }
      const bp = S.diracBandPop;
      el += bi(
        `   población de la banda +1 = ${bp < 0 ? '— (A no uniforme)' : fmt(bp, 4)}`,
        `   +1 band population = ${bp < 0 ? '— (non-uniform A)' : fmt(bp, 4)}`,
      );
    }
    if (gg > 1) {
      const perLink = e3(emEnergy / (S.dim * S.W * S.H * S.D));
      el = el.replace('U(1)', `SU(${gg})`) + bi(
        `   energía por enlace = ${perLink}`,
        `   energy per link = ${perLink}`,
      );
    }
    lines.push(el);
    if (curStep !== S.lastEmRmsStep) {
      S.lastEmRmsStep = curStep;
      S.emRmsHist = S.emRmsHist || [];
      pushCapped(S.emRmsHist, rms, 30);
    }
  }
  const gmode = u.gravity_mode();
  const gravRatio = gmode !== 0 && m > 0 ? u.gravity_gamma() * u.gravity_phi_range() / m : NaN;
  if (gmode !== 0) {
    const ge = u.gravity_gamma();
    const dphi = u.gravity_phi_range();
    const gSpd = gmode === 2 ? fmt(u.gravity_speed(), 2) : '';
    let gl = bi(
      `gravedad ${gmode === 1 ? 'estática' : `onda (c_g = ${gSpd} c)`}   γ = ${e3(ge)}   γ·ΔΦ/m = ${fmt(gravRatio, 4)}`,
      `gravity ${gmode === 1 ? 'static' : `wave (c_g = ${gSpd} c)`}   γ = ${e3(ge)}   γ·ΔΦ/m = ${fmt(gravRatio, 4)}`,
    );
    const sf = u.scale_factor();
    if (sf !== 1 || $('chk-exp').checked) {
      gl += `   a(τ) = ${fmt(sf, 3)}   γ_ef·(max Φ − min Φ) = ${fmt(ge * dphi, 4)} rad${u.expansion_stopped() ? bi(' (expansión detenida)', ' (expansion halted)') : ''}`;
    }
    lines.push(gl);
  }
  phase7HUD(lines);
  phase8HUD(lines);
  phase9HUD(lines);
  phase10HUD(lines);
  phase11HUD(lines);

  const hudText = lines.join('\n');
  if (hudText !== S.lastHudText) {
    S.lastHudText = hudText;
    $('hud').textContent = hudText;
  }

  const warn = [];
  if (gmode !== 0 && Number.isFinite(gravRatio) && gravRatio > 0.05) {
    warn.push(['w-warn', bi(
      `γ·ΔΦ/m = ${fmt(gravRatio, 3)} > 0,05: la fase gravitatoria por paso deja de ser pequeña frente a m y el sistema se calienta (§2.6).`,
      `γ·ΔΦ/m = ${fmt(gravRatio, 3)} > 0.05: per-step gravitational phase is no longer small compared to m and the system heats up (§2.6).`,
    )]);
  }
  if (gmode !== 0 && u.expansion_stopped()) {
    warn.push(['w-warn', bi(
      'La expansión se ha detenido: a llegó a su máximo o γ_ef·(max Φ − min Φ) dejó de ser pequeña frente a m.',
      'Expansion halted: scale factor a reached its limit or γ_eff·(max Φ − min Φ) is no longer small compared to m.',
    )]);
  }
  if (S.scenario === 0 && hm === 0 && Number.isFinite(ratio) && ratio > 0.4) {
    warn.push(['w-warn', bi(
      `Zona de calentamiento: g·E_max/m = ${fmt(ratio, 2)} > 0,4. Los solitones se forman y se funden; con ≳ 0,9 todo vuelve al ruido (§3, punto 1).`,
      `Heating regime: g·E_max/m = ${fmt(ratio, 2)} > 0.4. Solitons form and melt; above ~0.9 everything dissolves into noise (§3, point 1).`,
    )]);
  }
  const emaxVal = typeof u.e_max === 'function' ? u.e_max() : 0;
  const capRatio = (typeof u.capacity === 'function' && emaxVal > 0)
    ? (u.capacity() / emaxVal)
    : readFinite('s-cap', 20, 0, 60);
  if (S.scenario === 0 && hm === 0 && u.gauge_group() === 1 && capRatio > 0 && capRatio < 15) {
    warn.push(['w-warn', bi(
      'Tope demasiado bajo: destruye la emergencia (E_cap/E_max < 15, §2.5).',
      'Cap too low: suppresses soliton emergence (E_cap/E_max < 15, §2.5).',
    )]);
  }
  if (S.scenario === 0 && hm === 0 && S.dim === 3 && ipr > 5 && S.solCount === 0) {
    warn.push(['w-warn', bi(
      'IPR alto sin solitones: en 3D la norma acaba en miles de picos de una celda ("breathers" de larga vida, §3.1). Cuenta solitones, no te fíes del IPR.',
      'High IPR with zero solitons: in 3D norm concentrates into single-cell peaks (long-lived breathers, §3.1). Count solitons instead of relying on IPR.',
    )]);
  }
  if (S.scenario === 0 && hm === 0 && ipr > 0 && ipr < iprInf + 0.15 && curStep > 500) {
    warn.push(['w-info', bi(
      'El IPR está en el valor de temperatura infinita: el sistema se ha termalizado.',
      'IPR is at the infinite-temperature value: the system has thermalized.',
    )]);
  }
  if (S.labRunning) {
    warn.push(['w-info', bi(
      'Experimento en curso: α = 0 y sin tope, como en §3.3.',
      'Experiment running: α = 0 and cap disabled, as in §3.3.',
    )]);
  }
  if (S.scenario === 1 && S.vort.length > S.vortImprinted) {
    warn.push(['w-warn', bi(
      'Han aparecido vórtices espontáneos: el fondo empieza a "hervir" (resonancia paramétrica de Floquet, §2.7). Fuera de esta ventana el escenario deja de ser un superfluido limpio.',
      'Spontaneous vortices appeared: the background is starting to "boil" (Floquet parametric resonance, §2.7). Beyond this window the superfluid is no longer clean.',
    )]);
  }
  if (u.em_mode() === 2 && S.emRmsHist && S.emRmsHist.length >= 30) {
    const h = S.emRmsHist;
    const r = h[h.length - 1] / Math.max(1e-300, h[0]);
    if (r > 20 && h.every((v, i) => i === 0 || v >= h[i - 1] * 0.98)) {
      warn.push(['w-warn', bi(
        'El rms de E crece de forma exponencial: un medio cargado, denso y extenso es inestable a escala de red (resonancia con los fotones de la red, §3.16).',
        'Electric-field RMS is growing exponentially: a dense, extended charged medium is lattice-scale unstable (resonance with lattice photons, §3.16).',
      )]);
    }
  }
  if (u.em_mode() !== 0 && S.scenario === 0 && u.gauge_group() === 1 && hm === 0) {
    warn.push(['w-info', bi(
      'En el escenario materia el fotón viaja a c_γ = √κ (0,5·c por defecto), no a c (§1.1).',
      'In the Matter scenario, photons travel at c_γ = √κ (0.5·c by default), not c (§1.1).',
    )]);
  }
  if (u.gauge_group() > 1 && S.bath && u.field_substeps() === 1) {
    warn.push(['w-warn', bi(
      'Baño de gluones con s = 1: el integrador se calienta (otro calentamiento de Floquet, §2.11). Usa s ≥ 2.',
      'Gluon bath with s = 1: the integrator heats up (Floquet heating, §2.11). Use s ≥ 2.',
    )]);
  }
  if (u.gauge_group() > 1 && S.scenario === 0) {
    warn.push(['w-info', bi(
      'Con SU(N) el tope está desactivado: ninguna corriente en los enlaces compensa el reparto (§2.5).',
      'With SU(N) the energy cap is disabled: no link current compensates redistribution (§2.5).',
    )]);
  }
  if (u.gauge_group() > 1 && readInt('color-mode', 0, 0, 6) === 5) {
    warn.push(['w-info', bi(
      'El color mostrado depende del gauge (se dibuja en el gauge temporal que parte de U = 1); solo |ρ| es invariante (§4.4).',
      'Displayed color is gauge-dependent (drawn in temporal gauge starting from U = 1); only |ρ| is gauge-invariant (§4.4).',
    )]);
  }
  if (hm !== 0) {
    warn.push(['w-info', bi(
      'El campo de Higgs se pone a mano (v, λ y los acoplamientos son parámetros, como en el modelo estándar) y la materia queda en pausa mientras está activo (§2.12).',
      'The Higgs field is put in by hand (v, λ, and couplings are parameters, as in the Standard Model) and matter is paused while active (§2.12).',
    )]);
  }
  phase8Warnings(warn);
  phase10Warnings(warn);
  phase11Warnings(warn);
  if (S.toast && !$('toast')) {
    const level = S.toastLevel === 'w-warn' ? 'w-warn' : 'w-info';
    warn.push([level, S.toast]);
  }

  const warnKey = warn.map(([c, t]) => `${c}:${t}`).join('\0');
  if (warnKey !== S.lastWarnKey) {
    S.lastWarnKey = warnKey;
    const nodes = warn.map(([c, t]) => {
      const div = document.createElement('div');
      div.className = c;
      div.textContent = t;
      return div;
    });
    $('warnings').replaceChildren(...nodes);
  }
}


// ---------------------------------------------------------------- particle inspector & population table
export function updateInspector() {
  const el = $('insp-body');
  if (!el) return;
  const lang = getLang();
  if (S.inspectId === null) {
    const key = `none|${lang}`;
    if (key === S.lastInspKey) return;
    S.lastInspKey = key;
    const span = document.createElement('span');
    span.className = 'hint';
    span.textContent = tr('insp_hint');
    el.replaceChildren(span);
    return;
  }
  if (!S.u) return;
  const s = S.sol.find((o) => o.id === S.inspectId);
  if (!s) {
    const key = `missing|${lang}|${S.inspectId}`;
    if (key === S.lastInspKey) return;
    S.lastInspKey = key;
    const span = document.createElement('span');
    span.className = 'hint';
    span.textContent = tr('insp_missing', S.inspectId);
    el.replaceChildren(span);
    return;
  }
  const cap = S.u.capacity();
  const key = `sol|${lang}|${S.units}|${S.dim}|${S.solVersion}|${s.id}|${cap}`;
  if (key === S.lastInspKey) return;
  S.lastInspKey = key;
  const v = Math.hypot(s.vx, s.vy, s.vz);
  const types = tr('sol_types');
  const rows = [
    [tr('insp_id'), String(Math.round(s.id))],
    [tr('insp_mass'), U.norm(s.N)],
    [tr('insp_pos'), `(${fmt(s.x, 1)}, ${fmt(s.y, 1)}${S.dim === 3 ? ', ' + fmt(s.z, 1) : ''}) ${tr('units_cells')}`],
    [tr('insp_vel'), U.vel(v)],
    [tr('insp_rg'), U.len(s.rg)],
    [tr('insp_peak'), `${fmt(s.peak, 3)} ${cap > 0 ? `(E_cap = ${fmt(cap, 1)})` : `(${tr('no_cap')})`}`],
    [tr('insp_omega'), Number.isFinite(s.omega) ? U.energy(s.omega) + (S.units === 'lattice' ? ` = ħω ${fmt(s.omega, 4)} E_P = ${(s.omega * PL.EP_GeV).toExponential(3)} GeV` : '') : '—'],
    [tr('insp_type'), types[s.type] ?? '—'],
    [tr('insp_age'), U.time(s.age)],
  ];
  const kv = document.createElement('div');
  kv.className = 'kv';
  for (const [label, val] of rows) {
    const dk = document.createElement('div');
    dk.textContent = label;
    const dv = document.createElement('div');
    dv.textContent = val;
    kv.append(dk, dv);
  }
  el.replaceChildren(kv);
}

export function updatePopulation(force = false) {
  const table = $('pop-table');
  if (!table) return;
  const lang = getLang();
  const cols = tr('pop_cols').filter((c) => S.dim === 3 || c[0] !== 'z');
  const headSig = `${S.dim}|${S.sortKey}|${S.sortDir}|${lang}`;
  if (force || headSig !== S.popHeadSig) {
    S.popHeadSig = headSig;
    const thead = table.querySelector('thead');
    const trEl = document.createElement('tr');
    for (const [k, label] of cols) {
      const th = document.createElement('th');
      const isSorted = S.sortKey === k;
      th.setAttribute('aria-sort', isSorted ? (S.sortDir > 0 ? 'ascending' : 'descending') : 'none');
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sort-btn';
      btn.dataset.k = k;
      btn.textContent = label;
      if (isSorted) {
        const arrow = document.createElement('span');
        arrow.setAttribute('aria-hidden', 'true');
        arrow.textContent = S.sortDir > 0 ? ' ▲' : ' ▼';
        btn.append(arrow);
      }
      th.append(btn);
      trEl.append(th);
    }
    thead.replaceChildren(trEl);
  }

  const popSig = `${S.solVersion}|${S.dim}|${S.sortKey}|${S.sortDir}|${S.units}|${lang}`;
  if (!force && popSig === S.popSig) return;
  const labDetails = typeof table.closest === 'function' ? table.closest('details') : null;
  if (!force && labDetails && labDetails.open === false) return;
  S.popSig = popSig;

  const types = tr('sol_types');
  const rows = S.sol.map((s) => ({ ...s, v: Math.hypot(s.vx, s.vy, s.vz) }));
  rows.sort((a, b) => {
    const av = a[S.sortKey];
    const bv = b[S.sortKey];
    const af = Number.isFinite(av);
    const bf = Number.isFinite(bv);
    if (!af && !bf) return 0;
    if (!af) return 1;
    if (!bf) return -1;
    return S.sortDir * (av - bv);
  });
  const frag = document.createDocumentFragment();
  for (const s of rows.slice(0, 200)) {
    const trEl = document.createElement('tr');
    for (const [k] of cols) {
      const td = document.createElement('td');
      let v = s[k];
      if (k === 'type') v = types[v] ?? '—';
      else if (k === 'id' || k === 'age') v = String(Math.round(v));
      else v = fmt(v, k === 'N' ? 1 : 3);
      td.textContent = String(v);
      trEl.append(td);
    }
    frag.append(trEl);
  }
  drawHistogram($('hist'), S.sol);
  table.querySelector('tbody').replaceChildren(frag);
  $('pop-count').textContent = `(${S.sol.length})`;
}


registerHudUpdater(updateHUD);
