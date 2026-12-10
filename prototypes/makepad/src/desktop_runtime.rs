//! One model operation at a time, independent of pages, playback and exports,
//! plus host-memory residency budgeting and dynamic execution-location labels.
use omni_hub::{
    catalog::{CheckpointId, format_bytes},
    providers::CapabilitySlot,
    residency::{
        ResidencyBudget, ResidencyPolicy, estimated_bytes_for_checkpoint,
        estimated_bytes_for_checkpoints,
    },
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

pub const AUTO_EVICT_REASON: &str = "已自动卸载以释放内存";
pub const MANUAL_UNLOAD_REASON: &str = "已手动卸载释放内存";

pub type UnloadHandler = Arc<dyn Fn(&str, bool) -> bool + Send + Sync>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentModelInfo {
    pub name: &'static str,
    pub label: &'static str,
    pub estimated_bytes: u64,
    pub active: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidencySnapshot {
    pub models: Vec<ResidentModelInfo>,
    pub resident_bytes: u64,
    pub budget_bytes: Option<u64>,
}

impl ResidencySnapshot {
    pub fn has_resident(&self) -> bool {
        !self.models.is_empty()
    }

    pub fn has_idle_resident(&self) -> bool {
        self.models.iter().any(|model| !model.active)
    }

    pub fn summary_text(&self) -> String {
        if self.models.is_empty() {
            return match self.budget_bytes {
                Some(budget) => format!("已载入模型：无 · 内存预算 {}", format_bytes(budget)),
                None => "已载入模型：无 · 常驻无上限".to_owned(),
            };
        }
        let names = self
            .models
            .iter()
            .map(|model| {
                if model.active {
                    format!("{}（运行中）", model.label)
                } else {
                    model.label.to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join("、");
        match self.budget_bytes {
            Some(budget) => format!(
                "已载入：{names} · 估算 {} / {}",
                format_bytes(self.resident_bytes),
                format_bytes(budget)
            ),
            None => format!(
                "已载入：{names} · 估算 {}",
                format_bytes(self.resident_bytes)
            ),
        }
    }
}

pub fn default_engine_metadata(name: &'static str) -> (u64, &'static str, bool) {
    match name {
        "r2t2" => (
            estimated_bytes_for_checkpoint(CheckpointId::Confucius4R2t2),
            "语音转写 (ASR)",
            false,
        ),
        "breeze" => (
            estimated_bytes_for_checkpoint(CheckpointId::BreezeTts2),
            "语音合成 (TTS)",
            false,
        ),
        "qwen-image" => (
            estimated_bytes_for_checkpoint(CheckpointId::QwenImage21Turbo),
            "图像生成",
            false,
        ),
        "translation" => (
            estimated_bytes_for_checkpoint(CheckpointId::HyMt2_7b),
            "文本翻译",
            false,
        ),
        "lfm3-omni" => (
            estimated_bytes_for_checkpoint(CheckpointId::Lfm3Omni2b),
            "全能对话 (Omni)",
            false,
        ),
        "music" => (
            estimated_bytes_for_checkpoints(&[CheckpointId::Yue2_3b, CheckpointId::Yue2Vae]),
            "音乐创作",
            true,
        ),
        other => (0, other, false),
    }
}

pub fn execution_location_label(is_external: impl Fn(CapabilitySlot) -> bool) -> String {
    let external_labels: Vec<&'static str> = CapabilitySlot::ALL
        .into_iter()
        .filter(|&slot| is_external(slot))
        .map(|slot| match slot {
            CapabilitySlot::PromptEnhancement => "提示词增强",
            CapabilitySlot::Asr => "语音转写",
            CapabilitySlot::Tts => "语音合成",
            CapabilitySlot::Translation => "文本翻译",
        })
        .collect();
    if external_labels.is_empty() {
        "本地处理 · 换页保留输入和结果".to_owned()
    } else if external_labels.len() == CapabilitySlot::ALL.len() {
        "外部网关处理（全部能力槽位已切换外部）· 换页保留输入和结果".to_owned()
    } else {
        format!(
            "混合执行（外部网关：{}）· 换页保留输入和结果",
            external_labels.join("、")
        )
    }
}

#[derive(Clone)]
pub struct Runtime(Arc<Mutex<State>>);

impl Default for Runtime {
    fn default() -> Self {
        Self::with_residency(ResidencyPolicy::Auto)
    }
}

struct RegisteredEngine {
    name: &'static str,
    label: &'static str,
    unload: UnloadHandler,
}

struct State {
    next: u64,
    next_engine: u64,
    active: Option<Active>,
    dialog: Option<&'static str>,
    residency: ResidencyBudget<u64>,
    engines: BTreeMap<u64, RegisteredEngine>,
}

struct Active {
    id: u64,
    name: &'static str,
    stop: Arc<AtomicBool>,
}
pub struct Lease {
    runtime: Runtime,
    id: u64,
}
pub struct Dialog {
    runtime: Runtime,
    owner: &'static str,
}

impl Runtime {
    pub fn with_residency(policy: ResidencyPolicy) -> Self {
        Self(Arc::new(Mutex::new(State {
            next: 0,
            next_engine: 0,
            active: None,
            dialog: None,
            residency: ResidencyBudget::from_policy(policy),
            engines: BTreeMap::new(),
        })))
    }

    #[cfg(test)]
    pub fn from_host_memory_bytes(host_memory_bytes: u64) -> Self {
        Self::with_residency(ResidencyPolicy::from_host_memory_bytes(host_memory_bytes))
    }

    pub fn busy(&self) -> bool {
        self.0.lock().unwrap().active.is_some()
    }
    pub fn snapshot(&self) -> Option<(&'static str, bool)> {
        self.0
            .lock()
            .unwrap()
            .active
            .as_ref()
            .map(|a| (a.name, a.stop.load(Ordering::Acquire)))
    }
    pub fn stop(&self) {
        if let Some(active) = &self.0.lock().unwrap().active {
            active.stop.store(true, Ordering::Release);
        }
    }
    pub fn acquire(&self, name: &'static str, stop: Arc<AtomicBool>) -> Option<Lease> {
        let mut state = self.0.lock().unwrap();
        if state.active.is_some() {
            return None;
        }
        state.next += 1;
        let id = state.next;
        stop.store(false, Ordering::Release);
        state.active = Some(Active { id, name, stop });
        Some(Lease {
            runtime: self.clone(),
            id,
        })
    }
    pub fn dialog_busy(&self) -> bool {
        self.0.lock().unwrap().dialog.is_some()
    }
    pub fn dialog(&self, owner: &'static str) -> Option<Dialog> {
        let mut state = self.0.lock().unwrap();
        if state.dialog.is_some() {
            return None;
        }
        state.dialog = Some(owner);
        Some(Dialog {
            runtime: self.clone(),
            owner,
        })
    }

    pub fn register_engine(
        &self,
        name: &'static str,
        label: &'static str,
        unload: UnloadHandler,
    ) -> u64 {
        let mut state = self.0.lock().unwrap();
        state.next_engine += 1;
        let id = state.next_engine;
        state.engines.insert(
            id,
            RegisteredEngine {
                name,
                label,
                unload,
            },
        );
        id
    }

    pub fn unregister_engine(&self, id: u64) {
        let mut state = self.0.lock().unwrap();
        state.engines.remove(&id);
        state.residency.record_unloaded(id);
    }

    pub fn mark_loaded(&self, id: u64, estimated_bytes: u64) {
        self.0
            .lock()
            .unwrap()
            .residency
            .record_loaded(id, estimated_bytes);
    }

    pub fn mark_unloaded(&self, id: u64) {
        self.0.lock().unwrap().residency.record_unloaded(id);
    }

    pub fn set_model_active(&self, id: u64, active: bool) {
        self.0.lock().unwrap().residency.set_active(id, active);
    }

    pub fn is_model_resident(&self, id: u64) -> bool {
        self.0.lock().unwrap().residency.is_resident(id)
    }

    pub fn evict_for_load(&self, target_id: u64, target_bytes: u64) -> Vec<&'static str> {
        let victims: Vec<(&'static str, UnloadHandler)> = {
            let state = self.0.lock().unwrap();
            state
                .residency
                .plan_evictions(target_id, target_bytes)
                .into_iter()
                .filter_map(|victim_id| {
                    state
                        .engines
                        .get(&victim_id)
                        .map(|engine| (engine.name, engine.unload.clone()))
                })
                .collect()
        };
        let mut evicted = Vec::new();
        for (name, unload) in victims {
            if unload(AUTO_EVICT_REASON, true) {
                evicted.push(name);
            }
        }
        evicted
    }

    pub fn unload_idle(&self) -> usize {
        self.unload_idle_with_mode(false)
    }

    #[cfg(test)]
    pub fn unload_idle_sync(&self) -> usize {
        self.unload_idle_with_mode(true)
    }

    fn unload_idle_with_mode(&self, sync: bool) -> usize {
        let targets: Vec<UnloadHandler> = {
            let state = self.0.lock().unwrap();
            state
                .residency
                .plan_idle_evictions()
                .into_iter()
                .filter_map(|id| state.engines.get(&id).map(|engine| engine.unload.clone()))
                .collect()
        };
        let mut count = 0;
        for unload in targets {
            if unload(MANUAL_UNLOAD_REASON, sync) {
                count += 1;
            }
        }
        count
    }

    pub fn residency_snapshot(&self) -> ResidencySnapshot {
        let state = self.0.lock().unwrap();
        let models = state
            .residency
            .resident_entries()
            .into_iter()
            .filter_map(|entry| {
                let engine = state.engines.get(&entry.key)?;
                Some(ResidentModelInfo {
                    name: engine.name,
                    label: engine.label,
                    estimated_bytes: entry.estimated_bytes,
                    active: entry.active,
                })
            })
            .collect();
        ResidencySnapshot {
            models,
            resident_bytes: state.residency.resident_bytes(),
            budget_bytes: state.residency.budget_bytes(),
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = self.runtime.0.lock().unwrap();
        if state.active.as_ref().is_some_and(|a| a.id == self.id) {
            state.active = None;
        }
    }
}
impl Drop for Dialog {
    fn drop(&mut self) {
        let mut state = self.runtime.0.lock().unwrap();
        if state.dialog == Some(self.owner) {
            state.dialog = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footer_execution_location_reflects_local_mixed_and_all_external_slots() {
        let all_local = execution_location_label(|_| false);
        assert!(all_local.contains("本地处理"), "{all_local}");

        let mixed = execution_location_label(|slot| {
            matches!(slot, CapabilitySlot::Asr | CapabilitySlot::Translation)
        });
        assert!(!mixed.contains("本地处理"), "{mixed}");
        assert!(mixed.contains("语音转写"), "{mixed}");
        assert!(mixed.contains("文本翻译"), "{mixed}");

        let all_external = execution_location_label(|_| true);
        assert!(
            !all_external.contains("本地处理"),
            "all-external footer must never claim local processing: {all_external}"
        );
        assert!(all_external.contains("外部网关"), "{all_external}");
    }

    #[test]
    fn residency_snapshot_formats_empty_and_loaded_models_with_budget() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let runtime = Runtime::from_host_memory_bytes(36 * GIB);
        let empty = runtime.residency_snapshot();
        assert!(!empty.has_resident());
        assert!(!empty.has_idle_resident());
        assert!(empty.summary_text().contains("已载入模型：无"));

        let asr = runtime.register_engine("r2t2", "语音转写 (ASR)", Arc::new(|_, _| true));
        let tts = runtime.register_engine("breeze", "语音合成 (TTS)", Arc::new(|_, _| true));
        runtime.mark_loaded(asr, 5_000_000_000);
        runtime.mark_loaded(tts, 7_200_000_000);
        runtime.set_model_active(tts, true);

        let snap = runtime.residency_snapshot();
        assert!(snap.has_resident());
        assert!(snap.has_idle_resident());
        let text = snap.summary_text();
        assert!(text.contains("语音合成 (TTS)（运行中）"), "{text}");
        assert!(text.contains("语音转写 (ASR)"), "{text}");
        assert!(text.contains("估算"), "{text}");
    }
}
