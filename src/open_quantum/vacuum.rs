//! Falso vacío en pozo doble asimétrico y bloqueo cuántico de Zenón (Fase 14).

use super::{mat_mul_cx_real_into, mat_mul_real_cx_into, LindbladScratch, C};
use crate::linalg::{diag_sym_tridiag, jacobi_symmetric};
use crate::util::{clamp_finite, cx};

/// Busca el máximo de barrera y los dos mínimos de V(φ) = λ(φ² − v²)² − ε·φ (con 0 ≤ ε < ε_spin).
/// Devuelve `None` en régimen espinodal (sin doble pozo ni barrera).
fn double_well_extrema(lambda: f64, v: f64, eps_abs: f64) -> Option<(f64, f64, f64)> {
    // Límite espinodal exacto: V'(±v/√3) = ∓(8 / 3√3) λ v³
    let eps_spin = (8.0 / (3.0 * 3.0f64.sqrt())) * lambda * v * v * v;
    if !(eps_abs.is_finite() && eps_spin.is_finite()) || eps_abs >= 0.999 * eps_spin {
        return None;
    }
    let infl = v / 3.0f64.sqrt();
    let bound = (2.4 * v).max(2.5);
    let dv = |x: f64| 4.0 * lambda * x * (x * x - v * v) - eps_abs;
    let bisect = |mut lo: f64, mut hi: f64| -> f64 {
        let flo = dv(lo);
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            let fmid = dv(mid);
            if fmid == 0.0 || (hi - lo).abs() <= 1e-14 {
                return mid;
            }
            if (flo <= 0.0 && fmid <= 0.0) || (flo >= 0.0 && fmid >= 0.0) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    let phi_f = bisect(-bound, -infl);
    let phi_b = bisect(-infl, infl);
    let phi_t = bisect(infl, bound);
    if !(phi_f < phi_b && phi_b < phi_t) {
        return None;
    }
    Some((phi_f, phi_b, phi_t))
}

#[inline]
fn double_well_v(phi: f64, lambda: f64, v: f64, eps: f64) -> f64 {
    let d = phi * phi - v * v;
    lambda * d * d - eps * phi
}

/// Configuración del modelo de pozo doble asimétrico V(φ) = λ(φ² − v²)² − ε·φ bajo decoherencia Lindblad.
#[derive(Clone, Copy)]
pub struct DoubleWellConfig {
    pub lambda: f64,
    pub v: f64,
    pub eps: f64,
    pub hbar: f64,
    pub gamma_dec: f64,
    pub monitor_kind: u32,
    pub t_max: f64,
    pub steps: usize,
}

/// Integrador clásico RK4 en el pozo doble con energía inicial `e_init` (en el falso vacío).
/// Devuelve 1.0 si la trayectoria llega a cruzar la barrera `phi_b`, 0.0 si queda atrapada.
fn classical_double_well_crosses(cfg: &DoubleWellConfig, phi_f: f64, phi_b: f64, e_init: f64, steps: usize) -> f64 {
    let (lambda, v, eps, t_max) = (cfg.lambda, cfg.v, cfg.eps, cfg.t_max);
    let vf = double_well_v(phi_f, lambda, v, eps);
    let p0 = (2.0 * (e_init - vf).max(0.0)).sqrt();
    let mut phi = phi_f;
    let mut p = p0;
    let dt_outer = t_max / steps.max(1) as f64;
    // Subpasos adaptativos para garantizar estabilidad RK4 (ω_max · h ≤ 0,15 << 2,785) incluso en pozos rígidos
    let omega_max = (4.0 * lambda * (1.0 + 6.0 * v * v)).sqrt().max(1.0);
    let n_sub = ((dt_outer * omega_max) / 0.15).ceil().clamp(1.0, 200.0) as usize;
    let dt = dt_outer / n_sub as f64;
    let force = |x: f64| -(4.0 * lambda * x * (x * x - v * v) - eps);
    let mut crossed = false;
    'outer: for _ in 0..steps {
        for _ in 0..n_sub {
            let k1x = p;
            let k1p = force(phi);
            let k2x = p + 0.5 * dt * k1p;
            let k2p = force(phi + 0.5 * dt * k1x);
            let k3x = p + 0.5 * dt * k2p;
            let k3p = force(phi + 0.5 * dt * k2x);
            let k4x = p + dt * k3p;
            let k4p = force(phi + dt * k3x);
            phi += dt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0;
            p += dt * (k1p + 2.0 * k2p + 2.0 * k3p + k4p) / 6.0;
            if !(phi.is_finite() && p.is_finite()) {
                break 'outer;
            }
            if phi > phi_b {
                crossed = true;
            }
        }
    }
    if crossed { 1.0 } else { 0.0 }
}

/// Evolución Lindblad del pozo doble asimétrico en la base truncada de M autoestados de H.
/// `monitor_kind`: 0 = desfase en posición L = √(2γ)·φ; 1 = monitor frío proyectado por debajo de la barrera.
pub fn run_false_vacuum_lockdown(cfg: DoubleWellConfig) -> Vec<f64> {
    let lambda = clamp_finite(cfg.lambda, 0.05, 5.0, 0.5);
    let v = clamp_finite(cfg.v, 0.5, 3.0, 1.0);
    // Simetría exacta φ ↔ −φ: V(φ; −ε) = V(−φ; +ε); fijamos el falso vacío canónicamente en φ < φ_B
    let eps = clamp_finite(cfg.eps, -1.0, 1.0, 0.0).abs();
    let hbar = clamp_finite(cfg.hbar, 0.1, 2.0, 0.5);
    let gamma_dec = clamp_finite(cfg.gamma_dec, 0.0, 50.0, 0.0);
    let monitor_kind = cfg.monitor_kind;
    let t_max = clamp_finite(cfg.t_max, 0.5, 100.0, 10.0);
    let steps = cfg.steps.clamp(50, 8000);
    let norm_cfg = DoubleWellConfig { lambda, v, eps, hbar, gamma_dec, monitor_kind, t_max, steps };

    let n_grid = 64usize;
    let m_trunc = 20usize;
    let l_box = (2.4 * v).max(2.5);
    let dx = 2.0 * l_box / (n_grid + 1) as f64;
    let xs: Vec<f64> = (0..n_grid).map(|i| -l_box + (i + 1) as f64 * dx).collect();
    let Some((phi_f, phi_b, _phi_t)) = double_well_extrema(lambda, v, eps) else {
        // Régimen espinodal (|ε| ≥ ε_spin): no existe barrera ni falso vacío metaestable
        return vec![f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0.0];
    };
    let v_barrier = double_well_v(phi_b, lambda, v, eps);

    // Hamiltoniano 1D simétrico tridiagonal (diferencias finitas de 2º orden con Dirichlet en ±L):
    // diagonalización directa O(N²) con `diag_sym_tridiag` en vez de Jacobi denso O(N³).
    let kin = hbar * hbar / (2.0 * dx * dx);
    let diag_full: Vec<f64> = xs.iter().map(|&x| 2.0 * kin + double_well_v(x, lambda, v, eps)).collect();
    let sub_full = vec![-kin; n_grid.saturating_sub(1)];
    let (evals, evecs) = diag_sym_tridiag(&diag_full, &sub_full);
    let m = m_trunc.min(n_grid);

    // Estado inicial: estado fundamental del pozo falso aislado (φ <= φ_B)
    let n_left = xs.iter().take_while(|&&x| x <= phi_b).count().clamp(4, n_grid);
    let (_, left_vecs) = diag_sym_tridiag(&diag_full[..n_left], &sub_full[..n_left.saturating_sub(1)]);
    let psi0_grid = &left_vecs[0];

    // Proyección sobre los M primeros autoestados globales
    let mut c0 = vec![0.0f64; m];
    let mut norm2 = 0.0;
    for (c0_a, ev_a) in c0.iter_mut().zip(evecs.iter().take(m)) {
        let s: f64 = ev_a.iter().take(n_left).zip(psi0_grid.iter()).map(|(x, y)| x * y).sum();
        *c0_a = s;
        norm2 += s * s;
    }
    let inv_n = 1.0 / norm2.sqrt().max(1e-30);
    for c in c0.iter_mut() {
        *c *= inv_n;
    }
    let e_init: f64 = (0..m).map(|a| c0[a] * c0[a] * evals[a]).sum();
    let cl_cross = classical_double_well_crosses(&norm_cfg, phi_f, phi_b, e_init, steps.max(400));

    // Operadores en la base truncada M × M: proyector de vacío verdadero P_true y operador de salto L
    // (real simétrico en esta base).
    // monitor_kind = 0: baño de ruido blanco sin corte (L = φ, incluye calentamiento a γ muy alto).
    // monitor_kind = 1: entorno cosmológico frío con corte IR (L = Π_sub·φ·Π_sub proyectado sobre
    //                   los autoestados por debajo de la barrera V_B, sin inyección de energía por
    //                   encima de la barrera: régimen puro de bloqueo de Zenón de Christie et al. 2026).
    let mut p_true = vec![0.0f64; m * m];
    let mut l_sym = vec![0.0f64; m * m];
    for a in 0..m {
        for b in 0..m {
            let mut sp = 0.0;
            let mut sl = 0.0;
            for i in 0..n_grid {
                let prod = evecs[a][i] * evecs[b][i];
                if xs[i] > phi_b {
                    sp += prod;
                }
                sl += prod * xs[i];
            }
            p_true[a * m + b] = sp;
            let keep = monitor_kind != 1 || (evals[a] < v_barrier && evals[b] < v_barrier);
            l_sym[a * m + b] = if keep { sl } else { 0.0 };
        }
    }

    // Diagonalización exacta del operador hermítico L = V diag(ℓ) V^T:
    // en la base propia de L, el disipador D[L](ρ) = rate·(LρL − ½{L², ρ}) tiene propagador
    // analítico exacto CPTP: (V^T e^{dt D} ρ V)_{ab} = exp(−½ rate (ℓ_a − ℓ_b)² dt) (V^T ρ V)_{ab},
    // incondicionalmente estable (sin explosión RK4 ni pérdida de traza/positividad para cualquier γ).
    let (l_evals, l_evecs) = jacobi_symmetric(&l_sym, m);
    if m > 0
        && (l_evals.len() < m
            || l_evecs.len() < m
            || !l_evals.iter().all(|v| v.is_finite())
            || !l_evecs.iter().all(|row| row.iter().all(|x| x.is_finite())))
    {
        return vec![
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            e_init,
            v_barrier,
            cl_cross,
            f64::NAN,
            0.0,
        ];
    }
    let l_spread = if m > 0 {
        (l_evals[m - 1] - l_evals[0]).abs()
    } else {
        0.0
    };
    let rate_eff = 2.0 * gamma_dec;
    // Norma espectral exacta del disipador: ‖L_D‖₂ = ½ rate · (ℓ_máx − ℓ_mín)²
    let diss_norm = crate::util::max_propagating_nan(0.5 * rate_eff * l_spread * l_spread, 0.0);

    // Matriz densidad inicial ρ(0) = |ψ₀⟩⟨ψ₀|
    let mut rho = vec![cx(0.0, 0.0); m * m];
    for a in 0..m {
        for b in 0..m {
            rho[a * m + b] = cx(c0[a] * c0[b], 0.0);
        }
    }

    // Paso de Strang exacto: e^{(dt/2) L_H} · e^{dt L_D} · e^{(dt/2) L_H}, dimensionando los pasos
    // con la norma real del disipador y la escala del conmutador (‖L_H‖²‖L_D‖)^(1/3) para resolver
    // la física de Zenón sin saturación artificial; si excede el presupuesto, falla explícitamente con NaN.
    let h_bw = if m > 0 {
        let mut e_lo = f64::INFINITY;
        let mut e_hi = f64::NEG_INFINITY;
        for &ev in evals.iter().take(m) {
            if monitor_kind == 1 && ev >= v_barrier {
                continue;
            }
            if ev < e_lo {
                e_lo = ev;
            }
            if ev > e_hi {
                e_hi = ev;
            }
        }
        if e_lo.is_finite() && e_hi.is_finite() && e_hi > e_lo {
            (e_hi - e_lo) / hbar
        } else {
            0.0
        }
    } else {
        0.0
    };
    let eff_norm = if rate_eff > 0.0 && diss_norm > 0.0 {
        let comm_norm = (h_bw * h_bw * diss_norm).cbrt();
        diss_norm.max(comm_norm)
    } else {
        0.0
    };
    #[cfg(target_arch = "wasm32")]
    const MAX_STRANG_STEPS: usize = 12_000;
    #[cfg(not(target_arch = "wasm32"))]
    const MAX_STRANG_STEPS: usize = 24_000;
    let min_steps = if eff_norm > 0.0 {
        let req = (t_max * (2.0 * eff_norm + 2.0)).ceil();
        if !req.is_finite() || req > MAX_STRANG_STEPS as f64 {
            return vec![
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                e_init,
                v_barrier,
                cl_cross,
                f64::NAN,
                0.0,
            ];
        }
        (req as usize).max(steps).max(100)
    } else {
        steps.max(100)
    };
    let dt = t_max / min_steps as f64;
    let half_phase: Vec<C> = (0..(m * m))
        .map(|k| {
            let a = k / m;
            let b = k % m;
            C::from_polar(1.0, -(evals[a] - evals[b]) * 0.5 * dt / hbar)
        })
        .collect();

    let (v_mat, vt_mat, damp, full_phase) = if rate_eff > 0.0 {
        let mut vr = vec![0.0f64; m * m];
        let mut vtr = vec![0.0f64; m * m];
        let mut dm = vec![1.0f64; m * m];
        for (col, ev) in l_evecs.iter().enumerate().take(m) {
            for (row, &val) in ev.iter().enumerate().take(m) {
                vr[row * m + col] = val;
                vtr[col * m + row] = val;
            }
        }
        for a in 0..m {
            for b in 0..m {
                let diff = l_evals[a] - l_evals[b];
                dm[a * m + b] = (-0.5 * rate_eff * diff * diff * dt).exp();
            }
        }
        (vr, vtr, dm, Vec::new())
    } else {
        let fp: Vec<C> = half_phase.iter().map(|&hp| hp * hp).collect();
        (Vec::new(), Vec::new(), Vec::new(), fp)
    };

    let mut sc = LindbladScratch::new(if rate_eff > 0.0 { m } else { 0 });

    let measure = |r: &[C]| -> (f64, f64, f64) {
        let mut pt = 0.0;
        let mut tr = 0.0;
        let mut pur = 0.0;
        for a in 0..m {
            tr += r[a * m + a].re;
            for b in 0..m {
                pt += p_true[a * m + b] * r[b * m + a].re;
                pur += r[a * m + b].norm_sqr();
            }
        }
        (pt.clamp(0.0, 1.0), pur, (tr - 1.0).abs())
    };

    let sample_n = 80usize.min(min_steps);
    let sample_every = (min_steps / sample_n).max(1);
    let mut series = Vec::with_capacity(3 * (sample_n + 2));
    let (pt0, pur0, _) = measure(&rho);
    series.extend_from_slice(&[0.0, pt0, pur0]);
    let mut pt_max = pt0;
    let mut pt_int = 0.0;
    let mut max_tr_err = 0.0f64;

    let mut prev_rho = rho.clone();
    let mut failed_nan = false;
    let mut t_elapsed = 0.0f64;
    for step in 1..=min_steps {
        if rate_eff > 0.0 {
            for ((pr, r), &hp) in prev_rho.iter_mut().zip(rho.iter_mut()).zip(&half_phase) {
                *pr = *r;
                *r *= hp;
            }
            mat_mul_real_cx_into(&vt_mat, &rho, m, &mut sc.t1);
            mat_mul_cx_real_into(&sc.t1, &v_mat, m, &mut sc.t2);
            for (z, &d) in sc.t2.iter_mut().zip(&damp) {
                *z *= d;
            }
            mat_mul_real_cx_into(&v_mat, &sc.t2, m, &mut sc.t1);
            mat_mul_cx_real_into(&sc.t1, &vt_mat, m, &mut rho);
            // Fusiona la segunda media fase con la simetrización hermítica en una sola pasada
            for a in 0..m {
                rho[a * m + a].im = 0.0;
                for b in (a + 1)..m {
                    let ab = a * m + b;
                    let ba = b * m + a;
                    let z_ab = rho[ab] * half_phase[ab];
                    let z_ba = rho[ba] * half_phase[ba];
                    let avg = (z_ab + z_ba.conj()) * 0.5;
                    rho[ab] = avg;
                    rho[ba] = avg.conj();
                }
            }
        } else {
            // Caso unitario: fusiona instantánea de rollback, fase completa y simetrización hermítica
            for a in 0..m {
                let aa = a * m + a;
                prev_rho[aa] = rho[aa];
                rho[aa].im = 0.0;
                for b in (a + 1)..m {
                    let ab = a * m + b;
                    let ba = b * m + a;
                    prev_rho[ab] = rho[ab];
                    prev_rho[ba] = rho[ba];
                    let z_ab = rho[ab] * full_phase[ab];
                    let z_ba = rho[ba] * full_phase[ba];
                    let avg = (z_ab + z_ba.conj()) * 0.5;
                    rho[ab] = avg;
                    rho[ba] = avg.conj();
                }
            }
        }
        if !rho.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            rho.copy_from_slice(&prev_rho);
            failed_nan = true;
            break;
        }
        let (pt, pur, terr) = measure(&rho);
        pt_max = crate::util::max_propagating_nan(pt_max, pt);
        pt_int += pt * dt;
        t_elapsed = step as f64 * dt;
        max_tr_err = crate::util::max_propagating_nan(max_tr_err, terr);
        if step.is_multiple_of(sample_every) || step == min_steps {
            series.extend_from_slice(&[t_elapsed, pt, pur]);
        }
    }

    let (pt_final, pur_final, p_mean, e_final) = if failed_nan {
        max_tr_err = f64::NAN;
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    } else {
        let (pf, purf, _) = measure(&rho);
        let ef: f64 = (0..m).map(|a| rho[a * m + a].re * evals[a]).sum();
        let pm = if t_elapsed > 0.0 { pt_int / t_elapsed } else { pf };
        (pf, purf, pm, ef)
    };
    let n_pts = (series.len() / 3) as f64;
    // Cabecera de 10 valores:
    // [0] p_true_final, [1] p_true_max, [2] p_true_mean, [3] purity_final,
    // [4] max_trace_err, [5] e_init, [6] v_barrier, [7] classical_crosses,
    // [8] e_final, [9] n_pts, seguido de n_pts ternas (t, p_true, purity).
    let mut out = vec![pt_final, pt_max, p_mean, pur_final, max_tr_err, e_init, v_barrier, cl_cross, e_final, n_pts];
    out.extend_from_slice(&series);
    out
}

/// Resultado tipado de la evolución de falso vacío (`run_false_vacuum_lockdown_typed`).
#[derive(Clone, Debug)]
pub struct FalseVacuumResult {
    pub p_true_final: f64,
    pub p_true_max: f64,
    pub p_true_mean: f64,
    pub purity_final: f64,
    pub max_trace_err: f64,
    pub e_init: f64,
    pub v_barrier: f64,
    pub classical_crosses: f64,
    pub e_final: f64,
    pub series: Vec<(f64, f64, f64)>,
}

impl FalseVacuumResult {
    /// Serialización plana `[cabecera(10), (t, p_true, purity)*]` compatible con la frontera WASM/JS.
    pub fn to_vec(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(10 + 3 * self.series.len());
        out.extend_from_slice(&[
            self.p_true_final,
            self.p_true_max,
            self.p_true_mean,
            self.purity_final,
            self.max_trace_err,
            self.e_init,
            self.v_barrier,
            self.classical_crosses,
            self.e_final,
            self.series.len() as f64,
        ]);
        for &(t, pt, pur) in &self.series {
            out.push(t);
            out.push(pt);
            out.push(pur);
        }
        out
    }
}

/// Variante tipada de `run_false_vacuum_lockdown` sin índices mágicos en consumidores Rust.
pub fn run_false_vacuum_lockdown_typed(cfg: DoubleWellConfig) -> FalseVacuumResult {
    let raw = run_false_vacuum_lockdown(cfg);
    if raw.len() < 10 {
        return FalseVacuumResult {
            p_true_final: f64::NAN,
            p_true_max: f64::NAN,
            p_true_mean: f64::NAN,
            purity_final: f64::NAN,
            max_trace_err: f64::NAN,
            e_init: f64::NAN,
            v_barrier: f64::NAN,
            classical_crosses: f64::NAN,
            e_final: f64::NAN,
            series: Vec::new(),
        };
    }
    let series = raw[10..]
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| (c[0], c[1], c[2]))
        .collect();
    FalseVacuumResult {
        p_true_final: raw[0],
        p_true_max: raw[1],
        p_true_mean: raw[2],
        purity_final: raw[3],
        max_trace_err: raw[4],
        e_init: raw[5],
        v_barrier: raw[6],
        classical_crosses: raw[7],
        e_final: raw[8],
        series,
    }
}
