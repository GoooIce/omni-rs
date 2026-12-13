//! Pure-Rust dual verifiable outer-loop + zero-backprop BaseRSI closed-form evolution
//! engine for `LoopLFM3` (ADR-0010 & ADR-0011).

pub mod admission;
pub mod engine;
pub mod forma_sandbox;
#[cfg(feature = "native")]
pub mod gateway;
pub mod harness;
pub mod planner;
pub mod proposer;
pub mod showcases;
pub mod solver;
pub mod speech_loop;
pub mod visual_loop;
