//! Request-owned incremental language cache and O(1) COW conversation checkpoints.
use super::ops::LayerState;
use burn::tensor::Tensor;
use omni_r2t2::{Error, Result};

impl LayerState {
    pub(super) fn cow_clone(&self) -> Self {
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
            Self::PagedAttention(history) => Self::PagedAttention(history.cow_clone()),
            Self::WindowedAttention(history) => Self::WindowedAttention(history.clone()),
        }
    }
}

/// Self-contained copy-on-write snapshot of a linear `TextCache`
/// (`Conversation checkpoint`, ADR-0022).
///
/// Immutable paged-KV prefixes are shared in O(1) via `Arc` page tables with
/// per-page reference counts; only a shared page actually modified by a later
/// write is copy-on-written on demand, while small convolution states remain
/// eagerly write-isolated.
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
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    /// Total GPU copy-on-write page copies accumulated across paged-KV pools in this snapshot.
    pub fn paged_cow_page_copies(&self) -> u64 {
        self.layers
            .iter()
            .filter_map(|layer| match layer {
                LayerState::PagedAttention(dc) => Some(dc.cow_page_copies()),
                _ => None,
            })
            .sum()
    }
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    /// Number of paged-attention layers whose underlying page pool is currently shared (`strong_count > 1`).
    pub fn paged_shared_layer_count(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| match layer {
                LayerState::PagedAttention(dc) => dc.paged_pool_refcount() > 1,
                _ => false,
            })
            .count()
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

    #[cfg(any(feature = "wgpu", feature = "metal"))]
    /// Total GPU copy-on-write page copies accumulated across paged-KV pools in this cache.
    pub fn paged_cow_page_copies(&self) -> u64 {
        let CacheStorage::Linear(layers) = &self.storage else {
            return 0;
        };
        layers
            .iter()
            .filter_map(|layer| match layer {
                LayerState::PagedAttention(dc) => Some(dc.cow_page_copies()),
                _ => None,
            })
            .sum()
    }

    #[cfg(any(feature = "wgpu", feature = "metal"))]
    /// Number of paged-attention layers whose underlying page pool is currently shared (`strong_count > 1`).
    pub fn paged_shared_layer_count(&self) -> usize {
        let CacheStorage::Linear(layers) = &self.storage else {
            return 0;
        };
        layers
            .iter()
            .filter(|layer| match layer {
                LayerState::PagedAttention(dc) => dc.paged_pool_refcount() > 1,
                _ => false,
            })
            .count()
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

    /// Capture an immutable O(1) COW `Conversation checkpoint` of a linear cache.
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
            layers: layers.iter().map(LayerState::cow_clone).collect(),
        })
    }

    /// Restore this linear cache from a previously captured `TextCacheSnapshot` in O(1).
    ///
    /// Releasing this cache's previous pages first returns any diverged pages to the
    /// shared pool; subsequent writes copy-on-write only modified shared pages so
    /// `snapshot` remains immutable and reusable across arbitrary restores.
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
        layers.clear();
        layers.extend(snapshot.layers.iter().map(LayerState::cow_clone));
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
