use crate::ActionButtonState;
use crate::App;
use crate::ui_feedback::{StatusTone, set_status_label};
use makepad_widgets::*;

pub fn set_progress(ui: &WidgetRef, cx: &mut Cx, track: &[LiveId], fill: &[LiveId], progress: f64) {
    if let Some(mut fill) = ui.view(cx, fill).borrow_mut() {
        fill.walk.width = Size::Rel {
            base: Base::Parent,
            factor: progress.clamp(0.0, 1.0),
        };
    }
    ui.view(cx, track).redraw(cx);
}

pub fn choose_directory(cx: &mut Cx, current: &std::path::Path, title: &str) {
    let mut dialog = FileDialog::new().set_title(title.into());
    if let Some(parent) = current.ancestors().find(|p| p.is_dir()) {
        dialog = dialog.set_location(parent.to_owned());
    }
    cx.open_select_folder_dialog(dialog);
}

#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub enum Page {
    #[default]
    Omni,
    Speech,
    Image,
}

impl Page {
    pub const ALL: [Self; 3] = [Self::Omni, Self::Speech, Self::Image];

    pub const fn index(self) -> usize {
        match self {
            Self::Omni => 0,
            Self::Speech => 1,
            Self::Image => 2,
        }
    }
}

pub const NARROW_VIEWPORT_BREAKPOINT: f64 = 900.0;
pub const MIN_TRANSCRIPT_HEIGHT: f64 = 128.0;
pub const MIN_OMNI_TRANSCRIPT_HEIGHT: f64 = 136.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkspaceLayout {
    pub narrow: bool,
    pub stack_speech_columns: bool,
    pub transcript_height: f64,
    pub omni_transcript_height: f64,
    pub image_preview_height: f64,
}

/// Pure event-driven layout sizing for desktop viewports, keeping transcript
/// boxes readable (`>= 128 px`) without any timer-driven height clamping.
pub fn compute_workspace_layout(
    viewport_width: f64,
    viewport_height: f64,
    asr_details_open: bool,
    omni_recovery_visible: bool,
) -> WorkspaceLayout {
    let narrow = viewport_width < NARROW_VIEWPORT_BREAKPOINT;
    let transcript_height = if asr_details_open {
        if !narrow && viewport_height >= 760.0 {
            144.0
        } else {
            MIN_TRANSCRIPT_HEIGHT
        }
    } else if !narrow && viewport_height >= 760.0 {
        188.0
    } else {
        (viewport_height * 0.22).clamp(MIN_TRANSCRIPT_HEIGHT, 188.0)
    };
    let omni_transcript_height = if omni_recovery_visible {
        (viewport_height - 682.0).clamp(96.0, 128.0)
    } else {
        (viewport_height - 505.0).clamp(MIN_OMNI_TRANSCRIPT_HEIGHT, 220.0)
    };
    let image_preview_height = (viewport_height - 600.0).clamp(160.0, 210.0);
    WorkspaceLayout {
        narrow,
        stack_speech_columns: narrow,
        transcript_height,
        omni_transcript_height,
        image_preview_height,
    }
}

pub fn slide_track_shift(from: Page, to: Page, width: f64, eased: f64) -> f64 {
    let from_idx = from.index() as f64;
    let to_idx = to.index() as f64;
    -width * (from_idx + (to_idx - from_idx) * eased.clamp(0.0, 1.0))
}

struct Slide {
    from_x: f64,
    from_w: f64,
    started: std::time::Instant,
    from_page: Page,
    to_page: Page,
}

#[derive(Default)]
pub struct State {
    page: Page,
    pending: Option<Page>,
    viewport_size: Option<(f64, f64)>,
    layout: Option<WorkspaceLayout>,
    asr_details: bool,
    tts_details: bool,
    nav_timer: Timer,
    slide: Option<Slide>,
    nav_placed: bool,
    dot: Page,
}

impl State {
    pub fn page(&self) -> Page {
        self.page
    }

    pub fn pending(&self) -> Option<Page> {
        self.pending
    }

    /// The tab the indicator is traveling toward. A pending page wins over the
    /// page still on screen, so the dot can leave before the transition lands.
    pub fn indicator(&self) -> Page {
        self.pending.unwrap_or(self.page)
    }

    /// Ask for another page. The page on screen stays until the slide reveals it.
    /// Repeating the page the indicator already names does not start a second transition.
    pub fn request(&mut self, page: Page) -> bool {
        if self.indicator() == page {
            return false;
        }
        self.pending = Some(page);
        true
    }

    /// The slide has started. The pending page is current, and it stays pending until `land`.
    pub fn reveal(&mut self) {
        if let Some(page) = self.pending {
            self.page = page;
        }
    }

    pub fn land(&mut self) {
        if let Some(page) = self.pending.take() {
            self.page = page;
        }
    }

    pub fn is_omni(&self) -> bool {
        self.page == Page::Omni
    }

    pub fn is_speech(&self) -> bool {
        self.page == Page::Speech
    }

    pub fn is_image(&self) -> bool {
        self.page == Page::Image
    }
}

impl App {
    pub fn refresh_workspace_layout(&mut self, cx: &mut Cx, width: f64, height: f64) {
        if width <= 0.0 || height <= 0.0 {
            return;
        }
        self.workspace.viewport_size = Some((width, height));
        self.apply_workspace_layout(cx);
    }

    pub fn apply_workspace_layout(&mut self, cx: &mut Cx) {
        let (width, height) = self.workspace.viewport_size.unwrap_or((1000.0, 810.0));
        let omni_recovery_visible =
            self.checkpoint_recovery_visible(omni_hub::catalog::CheckpointId::Lfm3Omni2b);
        let next = compute_workspace_layout(
            width,
            height,
            self.workspace.asr_details,
            omni_recovery_visible,
        );
        if self.workspace.layout == Some(next) {
            return;
        }
        self.workspace.layout = Some(next);
        if let Some(mut view) = self.ui.view(cx, ids!(speech_columns)).borrow_mut() {
            view.layout.flow = if next.stack_speech_columns {
                Flow::Down
            } else {
                Flow::right()
            };
            view.redraw(cx);
        }
        self.ui
            .view(cx, ids!(speech_stack_gap))
            .set_visible(cx, false);
        self.ui
            .text_input(cx, ids!(transcript))
            .set_height(cx, Size::Fixed(next.transcript_height));
        self.ui
            .text_input(cx, ids!(omni_transcript))
            .set_height(cx, Size::Fixed(next.omni_transcript_height));
        if let Some(mut preview) = self.ui.view(cx, ids!(image_preview_group)).borrow_mut() {
            preview.walk.height = Size::Fixed(next.image_preview_height);
            preview.redraw(cx);
        }
    }

    pub fn reveal_tts_details(&mut self, cx: &mut Cx) {
        self.workspace.tts_details = true;
        self.ui.view(cx, ids!(tts_details)).set_visible(cx, true);
        self.ui
            .button(cx, ids!(tts_details_toggle))
            .set_text(cx, "收起声音设置");
    }

    pub fn refresh_workspace_controls(&self, cx: &mut Cx) {
        self.ui
            .button(cx, ids!(asr_to_tts))
            .set_action_enabled(cx, !self.transcription.transcript().is_empty());
    }

    fn paint_tabs(&mut self, cx: &mut Cx) {
        let active = self.workspace.indicator();
        self.workspace.dot = active;
        for (page, id, label) in [
            (Page::Omni, ids!(omni_tab), "全能对话"),
            (Page::Speech, ids!(speech_tab), "语音"),
            (Page::Image, ids!(image_tab), "图像"),
        ] {
            self.ui.button(cx, id).set_text(
                cx,
                &if active == page {
                    format!("● {label}")
                } else {
                    label.to_owned()
                },
            );
        }
    }

    fn show_settled_page(&mut self, cx: &mut Cx) {
        self.ui
            .view(cx, ids!(omni_page))
            .set_visible(cx, self.workspace.is_omni());
        self.ui
            .view(cx, ids!(speech_page))
            .set_visible(cx, self.workspace.is_speech());
        self.ui
            .view(cx, ids!(image_page_root))
            .set_visible(cx, self.workspace.is_image());
        self.ui
            .view(cx, ids!(pages))
            .set_scroll_pos(cx, Vec2d::default());
        self.paint_tabs(cx);
    }

    /// Commit the pending page and move the dot while the pages stay on the track.
    pub fn reveal_pending_page(&mut self, cx: &mut Cx) {
        self.workspace.reveal();
        if self.workspace.pending().is_none() || self.workspace.dot == self.workspace.indicator() {
            return;
        }
        self.paint_tabs(cx);
    }

    pub fn apply_pending_page(&mut self, cx: &mut Cx) {
        if self.workspace.pending().is_none() {
            return;
        }
        self.workspace.land();
        self.show_settled_page(cx);
        self.rest_page_track(cx);
        self.follow_tab_indicator(cx, false);
    }

    pub fn handle_workspace_actions(&mut self, cx: &mut Cx, actions: &Actions) {
        let page = if self.ui.button(cx, ids!(omni_tab)).clicked(actions) {
            Some(Page::Omni)
        } else if self.ui.button(cx, ids!(speech_tab)).clicked(actions) {
            Some(Page::Speech)
        } else if self.ui.button(cx, ids!(image_tab)).clicked(actions) {
            Some(Page::Image)
        } else {
            None
        };
        if let Some(page) = page {
            if self.settings_panel_open() {
                self.close_settings_panel(cx);
            }
            if self.workspace.request(page) && !self.follow_tab_indicator(cx, true) {
                self.apply_pending_page(cx);
            }
        }

        for (button, panel, open, closed, expanded) in [
            (
                ids!(asr_details_toggle),
                ids!(asr_details),
                &mut self.workspace.asr_details,
                "识别设置",
                "收起识别设置",
            ),
            (
                ids!(tts_details_toggle),
                ids!(tts_details),
                &mut self.workspace.tts_details,
                "声音设置",
                "收起声音设置",
            ),
        ] {
            if self.ui.button(cx, button).clicked(actions) {
                *open = !*open;
                self.ui.view(cx, panel).set_visible(cx, *open);
                self.ui
                    .button(cx, button)
                    .set_text(cx, if *open { expanded } else { closed });
            }
        }
        if self
            .ui
            .button(cx, ids!(asr_details_toggle))
            .clicked(actions)
        {
            self.apply_workspace_layout(cx);
        }

        if self.workspace.is_speech() {
            if self.ui.button(cx, ids!(asr_to_tts)).clicked(actions) {
                let text = self.transcription.transcript().to_owned();
                if !text.is_empty() {
                    self.ui.text_input(cx, ids!(tts_text)).set_text(cx, &text);
                    set_status_label(
                        &self.ui,
                        cx,
                        ids!(tts_status),
                        "已填入转写文字 · 可编辑后朗读",
                        StatusTone::Ready,
                    );
                }
            }
            if self.ui.button(cx, ids!(tts_load)).clicked(actions)
                || (self.ui.button(cx, ids!(tts_synthesize)).clicked(actions)
                    && !self.slot_is_external(omni_hub::providers::CapabilitySlot::Tts)
                    && self.tts.as_ref().is_some_and(|state| state.needs_model()))
            {
                self.activate_tts(cx);
            }
        } else if self.workspace.is_image()
            && (self.ui.button(cx, ids!(image_load)).clicked(actions)
                || (self.ui.button(cx, ids!(image_generate)).clicked(actions)
                    && self.image.as_ref().is_some_and(|state| state.needs_model())))
        {
            self.activate_image(cx);
        }
    }

    pub fn step_workspace_slide(&mut self, cx: &mut Cx, event: &Event) {
        if self.workspace.nav_timer.is_event(event).is_some() {
            self.step_tab_indicator(cx);
        }
    }

    pub fn place_workspace_indicator(&mut self, cx: &mut Cx, event: &Event) {
        if let Event::WindowGeomChange(geometry) = event {
            self.refresh_workspace_layout(
                cx,
                geometry.new_geom.inner_size.x,
                geometry.new_geom.inner_size.y,
            );
            self.follow_tab_indicator(cx, false);
        }
        if self.workspace.slide.is_none() {
            self.follow_tab_indicator(cx, false);
        }
    }

    fn tab_indicator_target(&self, cx: &mut Cx) -> Option<(f64, f64)> {
        let nav = self.ui.widget(cx, ids!(navigation)).area().rect(cx);
        let id = match self.workspace.indicator() {
            Page::Omni => ids!(omni_tab),
            Page::Speech => ids!(speech_tab),
            Page::Image => ids!(image_tab),
        };
        let tab = self.ui.widget(cx, id).area().rect(cx);
        if nav.size.x < 1.0 || tab.size.x < 1.0 {
            return None;
        }
        Some(((tab.pos.x - nav.pos.x).max(0.0), tab.size.x))
    }

    fn place_tab_indicator(&self, cx: &mut Cx, x: f64, width: f64) {
        if let Some(mut view) = self.ui.view(cx, ids!(tab_indicator)).borrow_mut() {
            view.walk.margin.left = x;
            view.walk.width = Size::Fixed(width.max(28.0));
            view.redraw(cx);
        }
    }

    fn follow_tab_indicator(&mut self, cx: &mut Cx, animate: bool) -> bool {
        let Some((x, width)) = self.tab_indicator_target(cx) else {
            return false;
        };
        let current = self
            .ui
            .view(cx, ids!(tab_indicator))
            .borrow()
            .map(|view| {
                let width = match view.walk.width {
                    Size::Fixed(width) => width,
                    _ => 48.0,
                };
                (view.walk.margin.left, width)
            })
            .unwrap_or((0.0, 48.0));
        if animate && self.workspace.nav_placed {
            self.workspace.slide = Some(Slide {
                from_x: current.0,
                from_w: current.1,
                started: std::time::Instant::now(),
                from_page: self.workspace.page(),
                to_page: self.workspace.indicator(),
            });
            self.workspace.nav_timer = cx.start_interval(1.0 / 60.0);
            return true;
        }
        if self.workspace.nav_placed
            && (current.0 - x).abs() < 0.5
            && (current.1 - width).abs() < 0.5
        {
            return false;
        }
        self.place_tab_indicator(cx, x, width);
        self.workspace.nav_placed = true;
        false
    }

    fn step_tab_indicator(&mut self, cx: &mut Cx) {
        let Some(slide) = &self.workspace.slide else {
            cx.stop_timer(self.workspace.nav_timer);
            return;
        };
        let started = slide.started;
        let from_x = slide.from_x;
        let from_w = slide.from_w;
        let from_page = slide.from_page;
        let to_page = slide.to_page;
        let Some((x, width)) = self.tab_indicator_target(cx) else {
            return;
        };
        let t = (started.elapsed().as_secs_f64() / 0.28).clamp(0.0, 1.0);
        let page_eased = 1.0 - (1.0 - t) * (1.0 - t);
        let line_eased = (page_eased * 1.7).min(1.0);
        self.place_tab_indicator(
            cx,
            from_x + (x - from_x) * line_eased,
            from_w + (width - from_w) * line_eased,
        );
        self.slide_pages(cx, page_eased, from_page, to_page);
        if t > 0.0 {
            self.reveal_pending_page(cx);
        }
        if t >= 1.0 {
            self.workspace.slide = None;
            cx.stop_timer(self.workspace.nav_timer);
            self.apply_pending_page(cx);
        }
    }

    fn slide_pages(&mut self, cx: &mut Cx, eased: f64, from_page: Page, to_page: Page) {
        let pages = self.ui.widget(cx, ids!(pages)).area().rect(cx);
        let width = pages.size.x;
        if width < 40.0 {
            return;
        }
        let shift = slide_track_shift(from_page, to_page, width, eased);
        for id in [ids!(omni_page), ids!(speech_page), ids!(image_page_root)] {
            self.ui.view(cx, id).set_visible(cx, true);
            if let Some(mut view) = self.ui.view(cx, id).borrow_mut() {
                view.walk.width = Size::Fixed(width);
                view.redraw(cx);
            }
        }
        if let Some(mut track) = self.ui.view(cx, ids!(page_track)).borrow_mut() {
            track.walk.width = Size::Fixed(width * Page::ALL.len() as f64);
            track.walk.margin.left = shift;
            track.redraw(cx);
        }
    }

    fn rest_page_track(&mut self, cx: &mut Cx) {
        for id in [ids!(omni_page), ids!(speech_page), ids!(image_page_root)] {
            if let Some(mut view) = self.ui.view(cx, id).borrow_mut() {
                view.walk.width = Size::fill();
                view.redraw(cx);
            }
        }
        if let Some(mut track) = self.ui.view(cx, ids!(page_track)).borrow_mut() {
            track.walk.width = Size::fill();
            track.walk.margin.left = 0.0;
            track.redraw(cx);
        }
        for id in [ids!(slide_lip_left), ids!(slide_lip_right)] {
            self.ui.view(cx, id).set_visible(cx, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_equal_tabs_track_pending_indicator_and_slide_offsets() {
        let mut workspace = State::default();
        assert_eq!(workspace.page(), Page::Omni);
        assert_eq!(workspace.pending(), None);
        assert_eq!(workspace.indicator(), Page::Omni);
        assert!(workspace.is_omni());
        assert!(!workspace.is_speech());
        assert!(!workspace.is_image());
        assert_eq!(Page::Omni.index(), 0);
        assert_eq!(Page::Speech.index(), 1);
        assert_eq!(Page::Image.index(), 2);

        // Requesting the current page is a no-op.
        assert!(!workspace.request(Page::Omni));

        // Omni -> Image jumps across Speech cleanly.
        assert!(workspace.request(Page::Image));
        assert_eq!(workspace.page(), Page::Omni);
        assert_eq!(workspace.indicator(), Page::Image);
        assert_eq!(workspace.pending(), Some(Page::Image));
        assert!(!workspace.request(Page::Image));

        workspace.reveal();
        assert_eq!(workspace.page(), Page::Image);
        assert_eq!(workspace.pending(), Some(Page::Image));
        assert!(workspace.is_image());

        workspace.land();
        assert_eq!(workspace.page(), Page::Image);
        assert_eq!(workspace.pending(), None);

        // Image -> Speech
        assert!(workspace.request(Page::Speech));
        assert_eq!(workspace.indicator(), Page::Speech);
        workspace.reveal();
        assert!(workspace.is_speech());
        workspace.land();
        assert!(workspace.is_speech());
        assert_eq!(workspace.pending(), None);

        // Slide shift interpolates smoothly across 3 pages.
        assert!((slide_track_shift(Page::Omni, Page::Image, 1000.0, 0.0) - 0.0).abs() < 1e-6);
        assert!((slide_track_shift(Page::Omni, Page::Image, 1000.0, 0.5) - -1000.0).abs() < 1e-6);
        assert!((slide_track_shift(Page::Omni, Page::Image, 1000.0, 1.0) - -2000.0).abs() < 1e-6);
        assert!((slide_track_shift(Page::Image, Page::Speech, 1000.0, 1.0) - -1000.0).abs() < 1e-6);
    }

    #[test]
    fn responsive_layout_preserves_readable_transcript_and_fits_narrow_viewports() {
        // Default 1000x810 desktop: side-by-side speech columns, full transcript heights.
        let wide = compute_workspace_layout(1000.0, 810.0, false, false);
        assert!(!wide.narrow);
        assert!(!wide.stack_speech_columns);
        assert!((wide.transcript_height - 188.0).abs() < 1e-6);
        assert!((wide.omni_transcript_height - 220.0).abs() < 1e-6);
        assert!((wide.image_preview_height - 210.0).abs() < 1e-6);

        // When Omni recovery card is visible on cold start, omni_transcript compacts so
        // omni_draft and omni_send remain above the fold at 1000x810.
        let cold_omni = compute_workspace_layout(1000.0, 810.0, false, true);
        assert!((cold_omni.omni_transcript_height - 128.0).abs() < 1e-6);

        // Opening ASR details must NEVER clamp transcript down to 32-44px.
        for (w, h) in [
            (1000.0, 810.0),
            (900.0, 700.0),
            (800.0, 650.0),
            (640.0, 520.0),
        ] {
            let expanded = compute_workspace_layout(w, h, true, false);
            assert!(
                expanded.transcript_height >= MIN_TRANSCRIPT_HEIGHT,
                "transcript squeezed below readable floor at {w}x{h}: {}",
                expanded.transcript_height
            );
            let collapsed = compute_workspace_layout(w, h, false, false);
            assert!(
                collapsed.transcript_height >= MIN_TRANSCRIPT_HEIGHT,
                "collapsed transcript below readable floor at {w}x{h}: {}",
                collapsed.transcript_height
            );
            assert!(
                collapsed.omni_transcript_height >= MIN_OMNI_TRANSCRIPT_HEIGHT,
                "omni transcript below floor at {w}x{h}: {}",
                collapsed.omni_transcript_height
            );
        }

        // 900/899 responsive column stacking breakpoint.
        let at_900 = compute_workspace_layout(900.0, 700.0, false, false);
        assert!(!at_900.stack_speech_columns);
        assert!(at_900.omni_transcript_height < 220.0);

        let at_899 = compute_workspace_layout(899.0, 700.0, false, false);
        assert!(at_899.narrow);
        assert!(at_899.stack_speech_columns);

        // Compact 800x650 viewport shrinks omni transcript so primary CTA stays in view.
        let compact = compute_workspace_layout(800.0, 650.0, false, false);
        assert!(compact.narrow);
        assert!(compact.stack_speech_columns);
        assert!(compact.omni_transcript_height <= 160.0);
        assert!(compact.image_preview_height <= 170.0);
    }
}
