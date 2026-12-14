//! Tests de §5 (`cargo test --release`). Cada módulo cubre una fase de la entrega.
//! Las tolerancias son las de la especificación; los comentarios indican el valor de referencia.

#![allow(clippy::excessive_precision)]

pub(crate) mod common;
mod phase1;
mod phase2;
mod phase3;
mod phase4;
mod phase5;
mod phase6;
mod phase7;
mod phase8;
mod phase9;
mod phase10;
mod phase11;
mod phase12;
mod phase13;
mod phase14;
mod phase15;
mod phase16;
mod phase17;
mod phase18;
mod phase19;
mod phase20;
mod phase21_audit;
mod phase22_p0_hardening;
mod phase23_p1_physics_ux;
mod phase24_p2_perf_ci;
mod phase25_p3_arch_coverage;
mod phase26_papers_2026;
