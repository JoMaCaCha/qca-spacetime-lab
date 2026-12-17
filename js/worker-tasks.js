// Strict static allowlist of WebAssembly methods executable in the Web Worker.
// Return layouts are defined solely here — never trusted from client message options.

import { readF64Slice } from './wasm-mem.js';

export const ALLOWED_TASKS = Object.freeze({
  // Interactive tools & Phase 10/11 heavy analyses
  skyrme_radial_quantization: Object.freeze({ mode: 'fixedPtr', len: 7, lenGetter: 'skyrme_radial_quantization_len' }),
  chiral_mode_counts: Object.freeze({ mode: 'typedArray' }),
  vortex_radial_bdg: Object.freeze({ mode: 'fixedPtr', len: 2, lenGetter: 'vortex_radial_bdg_len', freeFn: 'batch_vortex_radial_bdg' }),
  unruh_occupations: Object.freeze({ mode: 'fixedPtr', len: 20, lenGetter: 'unruh_occupations_len' }),
  unruh_entanglement_spectrum: Object.freeze({ mode: 'typedArray' }),
  bdg_power_rate: Object.freeze({ mode: 'scalar', allowedSetup: Object.freeze(['acoustic_strip_init']) }),
  pair_rate_decay_window: Object.freeze({ mode: 'scalar' }),
  pair_rate_schwinger: Object.freeze({ mode: 'pairSchwinger' }),
  pair_rate_colour_schwinger: Object.freeze({ mode: 'scalar' }),
  string_breaking_start: Object.freeze({ mode: 'stringStart', keepBuffers: true }),
  string_breaking_step: Object.freeze({ mode: 'stringStep', lenGetter: 'string_breaking_out_len', keepBuffers: true }),
  string_breaking_pairs: Object.freeze({ mode: 'typedArray' }),
  reset_lab_buffers: Object.freeze({ mode: 'void' }),
  sea_inertness: Object.freeze({ mode: 'scalar' }),
  homogeneous_sea_run: Object.freeze({ mode: 'argMulPtr', argIdx: 5, mul: 2, maxArg: 20_000, lenGetter: 'homogeneous_sea_len' }),
  lorentz_violation_coefficients: Object.freeze({ mode: 'fixedPtr', len: 10, lenGetter: 'lorentz_violation_coefficients_len' }),
  photon_polarization_rotation: Object.freeze({ mode: 'fixedPtr', len: 4, lenGetter: 'photon_polarization_rotation_len' }),
  grover_relativistic_speed: Object.freeze({ mode: 'scalar' }),
  dirac_strip_modes: Object.freeze({ mode: 'typedArray' }),
  dirac_strip_spectrum: Object.freeze({ mode: 'typedArray' }),
  parametric_resonance: Object.freeze({ mode: 'typedArray', freeFn: 'batch_parametric_resonance' }),
  weyl_nodes_for: Object.freeze({ mode: 'typedArray' }),
  weyl_winding_for: Object.freeze({ mode: 'scalar' }),
  weyl_branch_autocorr_2d: Object.freeze({ mode: 'typedArray' }),
  weyl_adiabatic_branch_2d: Object.freeze({ mode: 'typedArray' }),
  weyl_pump_run_2d: Object.freeze({ mode: 'typedArray' }),

  // Phase 10 (Wilson–Dirac 3D)
  twd_pair_rate_higgs: Object.freeze({ mode: 'scalar' }),
  twd_landau_zener: Object.freeze({ mode: 'scalar' }),
  twd_homogeneous_run: Object.freeze({ mode: 'prefixPtr', hdr: 1, countIdx: 0, stride: 2, lenGetter: 'twd_homogeneous_len' }),
  twd_anomaly_run: Object.freeze({ mode: 'scalar' }),

  // Phase 11–13
  thomas_fermi_radial: Object.freeze({ mode: 'fixedPtr', len: 5, lenGetter: 'thomas_fermi_radial_len' }),
  thomas_fermi_profiles: Object.freeze({ mode: 'typedArray' }),
  discover_envelope_equation: Object.freeze({ mode: 'typedArray', freeFn: 'batch_discover_envelope_equation' }),
  envelope_eft_complexity: Object.freeze({ mode: 'typedArray', freeFn: 'batch_envelope_eft_complexity' }),

  // Phase 14–15 (Open quantum systems, MPS, causal sets, Lorentz, Floquet)
  false_vacuum_lockdown: Object.freeze({ mode: 'typedArray' }),
  wigner_open_oscillator: Object.freeze({ mode: 'wigner' }),
  reverse_physics_high_entropy_limit: Object.freeze({ mode: 'typedArray' }),
  reverse_physics_hilbert_topology: Object.freeze({ mode: 'typedArray' }),
  reverse_physics_lindblad_measurement: Object.freeze({ mode: 'typedArray' }),
  gaussian_desqueezing_run: Object.freeze({ mode: 'prefixPtr', hdr: 7, countIdx: 6, stride: 4, lenGetter: 'gaussian_desqueezing_len' }),
  gaussian_same_purity_comparison: Object.freeze({ mode: 'typedArray' }),
  analog_bogoliubov_entanglement: Object.freeze({ mode: 'typedArray' }),
  vacuum_polarization_spectrum: Object.freeze({ mode: 'typedArray' }),
  kramers_kronig_vp_check: Object.freeze({ mode: 'typedArray' }),
  pair_rate_zprime: Object.freeze({ mode: 'typedArray' }),
  mps_schwinger_confinement: Object.freeze({ mode: 'typedArray' }),
  mps_schwinger_string_breaking: Object.freeze({ mode: 'typedArray' }),
  collins_one_loop_lv: Object.freeze({ mode: 'typedArray' }),
  mps_interacting_velocity: Object.freeze({ mode: 'typedArray' }),
  causal_set_lorentz_test: Object.freeze({ mode: 'typedArray' }),
  dynamic_graph_walk_test: Object.freeze({ mode: 'typedArray' }),
  scan_3d_lightlike_walk: Object.freeze({ mode: 'typedArray' }),
  search_3d_lightlike_doublers: Object.freeze({ mode: 'typedArray' }),
  discover_discrete_floquet_map: Object.freeze({ mode: 'typedArray' }),
  fermion_cpt_lorentz_bounds: Object.freeze({ mode: 'typedArray' }),

  // Phase 16–20 (Research platform & Pathways A–C)
  spin2_emergent_gravity_check: Object.freeze({ mode: 'typedArray' }),
  noncubic_lattice_lv_map: Object.freeze({ mode: 'typedArray' }),
  dmrg_xxz_cft_scaling: Object.freeze({ mode: 'typedArray' }),
  two_species_lorentz_rg_study: Object.freeze({ mode: 'typedArray' }),
  causal_set_bd_mc: Object.freeze({ mode: 'typedArray' }),
  lattice_su2_4d_mc: Object.freeze({ mode: 'typedArray' }),
  real_catalog_lv_likelihood: Object.freeze({ mode: 'typedArray' }),
  chiral_4comp_kaplan_sen_test: Object.freeze({ mode: 'typedArray' }),
  study1_two_species_lorentz_phases: Object.freeze({ mode: 'typedArray', freeFn: 'batch_study1_two_species_lorentz_phases' }),
  study2_3d_qca_triple_classification: Object.freeze({ mode: 'typedArray', freeFn: 'batch_study2_3d_qca_triple_classification' }),
  study3_causal_set_matter_backreaction: Object.freeze({ mode: 'typedArray', freeFn: 'batch_study3_causal_set_matter_backreaction' }),
  via_a_realspace_n4_qca: Object.freeze({ mode: 'typedArray', freeFn: 'batch_via_a_realspace_n4_qca' }),
  via_b_causal_pt_scaling: Object.freeze({ mode: 'typedArray', freeFn: 'batch_via_b_causal_pt_scaling' }),
  via_c_schwinger2f_lorentz: Object.freeze({ mode: 'typedArray', freeFn: 'batch_via_c_schwinger2f_lorentz' }),
  via_a_chiral_kaplan_sen_n4: Object.freeze({ mode: 'typedArray', freeFn: 'batch_via_a_chiral_kaplan_sen_n4' }),
  via_b_adaptive_fss: Object.freeze({ mode: 'typedArray', freeFn: 'batch_via_b_adaptive_fss' }),
  via_c_continuum_and_scaling: Object.freeze({ mode: 'typedArray', freeFn: 'batch_via_c_continuum_and_scaling' }),
  via_a_coupled_yee4_3d: Object.freeze({ mode: 'typedArray', freeFn: 'batch_via_a_coupled_yee4_3d' }),
  via_b_wl_and_matter_sweep: Object.freeze({ mode: 'typedArray', freeFn: 'batch_via_b_wl_and_matter_sweep' }),
  via_c_tdvp_and_bkt_diagram: Object.freeze({ mode: 'typedArray', freeFn: 'batch_via_c_tdvp_and_bkt_diagram' }),

  // Papers 2026 (arXiv:2606.20036 & arXiv:2611.12971)
  cosmo_qcd_de_and_liv_systematics: Object.freeze({ mode: 'typedArray' }),
  via_b_multichain_rhat: Object.freeze({ mode: 'typedArray', freeFn: 'batch_via_b_multichain_rhat' }),
  proper_time_superoscillation: Object.freeze({ mode: 'typedArray' }),
  clock_interferometry_witness: Object.freeze({ mode: 'typedArray' }),
  schwinger_theta_vacuum_study: Object.freeze({ mode: 'typedArray', freeFn: 'batch_schwinger_theta_vacuum_study' }),
  su2_4d_topological_mc: Object.freeze({ mode: 'typedArray' }),
});

/** Validates and executes an allowlisted task on Universe `u` (or stateless `freeExports`) using WASM memory `mem`. */
export function executeAllowedTask(u, mem, method, args = [], opts = {}, freeExports = null) {
  if (typeof method !== 'string' || !Object.prototype.hasOwnProperty.call(ALLOWED_TASKS, method)) {
    throw new Error(`Disallowed worker task: ${String(method)}`);
  }
  if (!Array.isArray(args) || args.length > 16) {
    throw new TypeError('Worker task arguments must be an array of at most 16 items');
  }
  const safeArgs = new Array(args.length);
  for (let i = 0; i < args.length; i++) {
    if (!Object.prototype.hasOwnProperty.call(args, i)) {
      throw new TypeError(`Worker task arguments for ${method} cannot be sparse`);
    }
    const v = args[i];
    if (
      typeof v === 'boolean'
      || (typeof v === 'number' && Number.isFinite(v))
      || (typeof v === 'bigint' && v >= 0n && v <= 0xffff_ffff_ffff_ffffn)
    ) {
      safeArgs[i] = v;
    } else if (v instanceof Float32Array && v.length > 0 && v.length <= 64) {
      const copy = new Float32Array(v.length);
      for (let j = 0; j < v.length; j++) {
        if (!Number.isFinite(v[j])) {
          throw new TypeError(`Worker task Float32Array argument for ${method} must contain finite numbers`);
        }
        copy[j] = v[j];
      }
      safeArgs[i] = copy;
    } else {
      throw new TypeError(`Worker task arguments for ${method} must be finite numbers, booleans, or small finite Float32Arrays`);
    }
  }
  const task = ALLOWED_TASKS[method];

  if (opts && opts.setup !== undefined) {
    if (!task.allowedSetup || !Array.isArray(opts.setup) || opts.setup.length > 2) {
      throw new Error(`Disallowed setup for worker task: ${method}`);
    }
    for (const step of opts.setup) {
      if (!Array.isArray(step) || step.length < 1 || step.length > 2) {
        throw new Error('Invalid worker setup step');
      }
      const [sName, sArgs = []] = step;
      if (typeof sName !== 'string' || !task.allowedSetup.includes(sName) || typeof u[sName] !== 'function') {
        throw new Error(`Disallowed worker setup method: ${String(sName)}`);
      }
      if (!Array.isArray(sArgs) || sArgs.length > 16) {
        throw new TypeError(`Invalid setup arguments for ${sName}`);
      }
      for (let i = 0; i < sArgs.length; i++) {
        if (!Object.prototype.hasOwnProperty.call(sArgs, i) || typeof sArgs[i] !== 'number' || !Number.isFinite(sArgs[i])) {
          throw new TypeError(`Invalid setup arguments for ${sName}`);
        }
      }
      u[sName](...sArgs);
    }
  }

  const useFree = Boolean(
    task.freeFn
    && freeExports
    && typeof freeExports[task.freeFn] === 'function'
    && (!opts || opts.setup === undefined),
  );
  if (!useFree && (!u || typeof u[method] !== 'function')) {
    throw new Error(`Missing WASM method: ${method}`);
  }

  let argMulCount = 0;
  if (task.mode === 'argMulPtr') {
    const rawCount = safeArgs[task.argIdx];
    if (typeof rawCount !== 'number' || !Number.isFinite(rawCount) || rawCount < 0) {
      throw new TypeError(`Invalid length argument for ${method}`);
    }
    argMulCount = Math.min(Math.floor(rawCount), task.maxArg);
    safeArgs[task.argIdx] = argMulCount;
  }

  const res = useFree ? freeExports[task.freeFn](...safeArgs) : u[method](...safeArgs);
  const authoritativeLen = () => {
    if (!task.lenGetter || typeof u[task.lenGetter] !== 'function') return null;
    const len = u[task.lenGetter]();
    if (!Number.isInteger(len) || len < 0) {
      throw new RangeError(`Invalid authoritative output length from ${task.lenGetter}: ${len}`);
    }
    return len;
  };
  const ownTypedArray = (view) => (
    view.buffer !== mem.buffer && view.byteOffset === 0 && view.byteLength === view.buffer.byteLength
      ? view
      : view.slice()
  );

  const keepBuffers = Boolean(task.keepBuffers);

  switch (task.mode) {
    case 'void':
      return { out: null, transfer: [], keepBuffers };

    case 'scalar':
      return { out: res, transfer: [], keepBuffers };

    case 'pairSchwinger': {
      const maxOcc = typeof u.pair_max_occupation === 'function' ? u.pair_max_occupation() : NaN;
      return { out: { rate: res, maxOcc }, transfer: [], keepBuffers };
    }

    case 'stringStart': {
      const infoRaw = typeof u.string_breaking_info === 'function' ? u.string_breaking_info() : new Float64Array(0);
      const info = ownTypedArray(infoRaw);
      return { out: info, transfer: [info.buffer], keepBuffers };
    }

    case 'stringStep': {
      const actualLen = authoritativeLen();
      const oLen = actualLen !== null ? Math.min(5, actualLen) : 5;
      const out = oLen > 0 ? readF64Slice(mem.buffer, res, oLen) : new Float64Array(0);
      const prLenRaw = typeof u.string_breaking_profiles_len === 'function' ? u.string_breaking_profiles_len() : 0;
      if (!Number.isInteger(prLenRaw) || prLenRaw < 0 || prLenRaw > 10_000_000) {
        throw new RangeError(`Invalid string_breaking profiles length: ${prLenRaw}`);
      }
      const prPtr = prLenRaw > 0 && typeof u.string_breaking_profiles_ptr === 'function'
        ? u.string_breaking_profiles_ptr()
        : 0;
      const profiles = prLenRaw > 0 ? readF64Slice(mem.buffer, prPtr, prLenRaw) : new Float64Array(0);
      return {
        out: { out, profiles },
        transfer: [out.buffer, profiles.buffer],
        keepBuffers,
      };
    }

    case 'typedArray': {
      if (!ArrayBuffer.isView(res) || res instanceof DataView) {
        throw new TypeError(`Expected TypedArray result from ${method}`);
      }
      const owned = ownTypedArray(res);
      return { out: owned, transfer: [owned.buffer], keepBuffers };
    }

    case 'fixedPtr': {
      if (useFree) {
        if (!ArrayBuffer.isView(res) || res instanceof DataView) {
          throw new TypeError(`Expected TypedArray result from ${method}`);
        }
        if (res.length < task.len) {
          throw new RangeError(`Output buffer too short for ${method}: expected ${task.len}, got ${res.length}`);
        }
        const owned = ownTypedArray(res.length === task.len ? res : res.subarray(0, task.len));
        return { out: owned, transfer: [owned.buffer], keepBuffers };
      }
      const actualLen = authoritativeLen();
      if (actualLen !== null && actualLen < task.len) {
        throw new RangeError(`Output buffer too short for ${method}: expected ${task.len}, got ${actualLen}`);
      }
      const copy = readF64Slice(mem.buffer, res, task.len);
      return { out: copy, transfer: [copy.buffer], keepBuffers };
    }

    case 'argMulPtr': {
      const expected = task.mul * argMulCount;
      const actualLen = authoritativeLen();
      const total = actualLen !== null ? Math.min(expected, actualLen) : expected;
      const copy = readF64Slice(mem.buffer, res, total);
      return { out: copy, transfer: [copy.buffer], keepBuffers };
    }

    case 'prefixPtr': {
      const actualLen = authoritativeLen();
      if (actualLen !== null && actualLen < task.hdr) {
        throw new RangeError(`Prefixed output buffer too short for ${method}: header ${task.hdr}, got ${actualLen}`);
      }
      const head = readF64Slice(mem.buffer, res, task.hdr);
      const count = Math.floor(head[task.countIdx]);
      if (!Number.isFinite(count) || count < 0 || count > 10_000_000) {
        throw new Error(`Invalid prefixed output length: ${count}`);
      }
      const total = task.hdr + task.stride * count;
      if (actualLen !== null && total > actualLen) {
        throw new RangeError(`Prefixed output length ${total} exceeds authoritative buffer length ${actualLen} for ${method}`);
      }
      const copy = readF64Slice(mem.buffer, res, total);
      return { out: copy, transfer: [copy.buffer], keepBuffers };
    }

    case 'wigner': {
      if (!ArrayBuffer.isView(res) || res instanceof DataView) {
        throw new TypeError(`Expected TypedArray result from ${method}`);
      }
      const stats = ownTypedArray(res);
      const ngrid = u.wigner_grid_size();
      if (!Number.isInteger(ngrid) || ngrid < 0 || ngrid > 2048) {
        throw new Error(`Invalid Wigner grid size: ${ngrid}`);
      }
      const gridPtr = u.wigner_grid_ptr();
      const grid = ngrid > 0 ? readF64Slice(mem.buffer, gridPtr, ngrid * ngrid) : new Float64Array(0);
      return {
        out: { stats, ngrid, grid },
        transfer: [stats.buffer, grid.buffer],
        keepBuffers,
      };
    }

    default:
      throw new Error(`Unsupported task mode: ${task.mode}`);
  }
}
