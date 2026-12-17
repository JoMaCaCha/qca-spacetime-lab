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
#[cfg(feature = "research-batch")]
mod phase12;
#[cfg(feature = "research-batch")]
mod phase13;
#[cfg(feature = "research-batch")]
mod phase14;
#[cfg(feature = "research-batch")]
mod phase15;
#[cfg(feature = "research-batch")]
mod phase16;
#[cfg(feature = "research-batch")]
mod phase17;
#[cfg(feature = "research-batch")]
mod phase18;
#[cfg(feature = "research-batch")]
mod phase19;
#[cfg(feature = "research-batch")]
mod phase20;
#[cfg(feature = "research-batch")]
mod phase21_audit;
#[cfg(feature = "research-batch")]
mod phase22_p0_hardening;
#[cfg(feature = "research-batch")]
mod phase23_p1_physics_ux;
#[cfg(feature = "research-batch")]
mod phase24_p2_perf_ci;
#[cfg(feature = "research-batch")]
mod phase25_p3_arch_coverage;
#[cfg(feature = "research-batch")]
mod phase26_papers_2026;
