//! Request-owned incremental language cache and deep-copied conversation checkpoints.
use super::ops::LayerState;
use burn::tensor::Tensor;
use omni_r2t2::{Error, Result};

impl LayerState {
    pub(super) fn deep_clone(&self) -> Self {
        match self {
            Self::Conv(history) => Self::Conv(history.as_ref().map(|t| {
                let [b, h, ctx] = t.dims();
                if b == 0 || h == 0 || ctx == 0 {
                    t.clone()
                } else {
                    Tensor::empty([b, h, ctx], (&t.device(), t.dtype()))
                        .slice_assign([0..b, 0..h, 0..ctx], t.clone())
                }
            })),
            Self::PagedAttention(history) => Self::PagedAttention(history.deep_clone()),
            Self::WindowedAttention(history) => {
                Self::WindowedAttention(history.copy_range(0, history.len()))
            }
        }
    }
}

/// Self-contained deep-copied snapshot of a linear `TextCache`
/// (`Conversation checkpoint`, ADR-0022).
///
/// Restoring from a snapshot performs another deep copy so the snapshot
/// remains immutable and reusable across multiple restores without sharing
/// mutable paged-KV buffers.
pub struct TextCacheSnapshot {
    model_id: u64,
    length: usize,
    layers: Vec<LayerState>,
}

impl TextCacheSnapshot {
    pub fn len(&self) -> usize {
        self.length
    }
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
}

pub(super) enum CacheStorage {
    Linear(Vec<LayerState>),
    Looped {
        prelude: Vec<LayerState>,
        core_passes: Vec<Vec<LayerState>>,
        coda: Vec<LayerState>,
    },
}

/// Request-owned incremental state. Create a separate cache for each conversation.
pub struct TextCache {
    pub(super) model_id: u64,
    pub(super) length: usize,
    pub(super) storage: CacheStorage,
}

impl TextCache {
    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    fn clear_states(states: &mut [LayerState]) {
        for layer in states {
            match layer {
                LayerState::Conv(history) => *history = None,
                LayerState::PagedAttention(history) => history.clear(),
                LayerState::WindowedAttention(history) => history.clear(),
            }
        }
    }

    /// Discard all history so this cache can be used for a new conversation.
    pub fn clear(&mut self) {
        match &mut self.storage {
            CacheStorage::Linear(layers) => Self::clear_states(layers),
            CacheStorage::Looped {
                prelude,
                core_passes,
                coda,
            } => {
                Self::clear_states(prelude);
                for pass in core_passes {
                    Self::clear_states(pass);
                }
                Self::clear_states(coda);
            }
        }
        self.length = 0;
    }

    /// Capture an immutable deep-copied `Conversation checkpoint` of a linear cache.
    ///
    /// Returns an error when called on non-`Linear` (`Looped`) cache storage.
    pub fn snapshot(&self) -> Result<TextCacheSnapshot> {
        let CacheStorage::Linear(layers) = &self.storage else {
            return Err(Error::Inference(
                "TextCache::snapshot only supports Linear cache storage".into(),
            ));
        };
        Ok(TextCacheSnapshot {
            model_id: self.model_id,
            length: self.length,
            layers: layers.iter().map(LayerState::deep_clone).collect(),
        })
    }

    /// Restore this linear cache from a previously captured `TextCacheSnapshot`.
    ///
    /// Deep-copies all layer states so `snapshot` can be restored repeatedly
    /// without cross-talk or mutable paged-KV aliasing.
    pub fn restore_from(&mut self, snapshot: &TextCacheSnapshot) -> Result<()> {
        if self.model_id != snapshot.model_id {
            return Err(Error::Inference(
                "TextCache::restore_from snapshot belongs to a different model".into(),
            ));
        }
        let CacheStorage::Linear(layers) = &mut self.storage else {
            return Err(Error::Inference(
                "TextCache::restore_from only supports Linear cache storage".into(),
            ));
        };
        if layers.len() != snapshot.layers.len() {
            return Err(Error::Inference(
                "TextCache::restore_from layer count mismatch".into(),
            ));
        }
        *layers = snapshot.layers.iter().map(LayerState::deep_clone).collect();
        self.length = snapshot.length;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::Config, text::TextModel};
    use burn::tensor::Device;
    use omni_r2t2::{Precision, weights::Weights};
    use std::path::PathBuf;

    #[test]
    fn text_cache_snapshot_rejects_non_linear_storage() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/text");
        let config = Config::load(&dir).expect("load synthetic text config");
        let weights = Weights::open_file(&dir.join("synthetic.bin")).expect("open synthetic.bin");
        let model = TextModel::from_weights(
            &weights,
            config.text_config,
            Precision::F32,
            &Device::flex(),
        )
        .unwrap();
        let linear_cache = model.new_cache();
        let linear_snap = linear_cache.snapshot().unwrap();
        assert!(linear_snap.is_empty());
        assert_eq!(linear_snap.len(), 0);

        let mut looped_cache = TextCache {
            model_id: model.id,
            length: 0,
            storage: CacheStorage::Looped {
                prelude: Vec::new(),
                core_passes: Vec::new(),
                coda: Vec::new(),
            },
        };
        assert!(looped_cache.snapshot().is_err());
        assert!(looped_cache.restore_from(&linear_snap).is_err());
    }
}
