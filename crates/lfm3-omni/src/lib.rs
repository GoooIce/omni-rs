//! Local LFM3 Omni model implementation.
pub mod audio;
pub mod audio_encoder;
pub mod causal_audio;
pub mod chat;
pub mod codec;
pub mod config;
pub mod depth;
pub mod generate;
pub mod image;
pub mod input_stream;
pub mod interruptible;
pub mod lease;
pub mod live;
pub mod loop_adapter;
pub mod media;
pub mod media_io;
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub(crate) mod metal_ops;
pub mod model;
pub mod prepared;
pub mod rekey;
pub mod sampling;
pub mod speech_adapter;
pub mod speech_inbox;
pub mod stable;
pub mod text;
pub mod video;
pub mod vision;
pub use loop_adapter::{LoadedLoopAdapter, LoopAdapterConfig, LoopCdRef, LoopRuntimeOptions};
pub use omni_r2t2::{Error, Precision, Result};
pub use rekey::{
    DepthInplacePatch, DepthLayerPatch, LoadedReKeyBank, ReKeyBankHost, ReKeyConfig, ReKeyStepHost,
    UnrolledStage, UnrolledStep,
};
pub use text::{TextCache, TextModel};
