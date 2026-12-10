use crate::ActionButtonState;
use crate::App;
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
    narrow: Option<bool>,
    asr_details: bool,
    tts_details: bool,
    transcript_height: f64,
    clip_passes: u8,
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
    pub fn refresh_workspace_layout(&mut self, cx: &mut Cx, width: f64) {
        let narrow = width < 900.0;
        if self.workspace.narrow == Some(narrow) {
            return;
        }
        self.workspace.narrow = Some(narrow);
        if let Some(mut view) = self.ui.view(cx, ids!(speech_columns)).borrow_mut() {
            view.layout.flow = if narrow { Flow::Down } else { Flow::right() };
            view.redraw(cx);
        }
        self.ui
            .view(cx, ids!(speech_stack_gap))
            .set_visible(cx, false);
        if !self.workspace.asr_details {
            let height = if narrow { 128.0 } else { 188.0 };
            self.workspace.transcript_height = height;
            self.ui
                .text_input(cx, ids!(transcript))
                .set_height(cx, Size::Fixed(height));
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
            self.sync_asr_details_room(cx);
        }

        if self.workspace.is_speech() {
            if self.ui.button(cx, ids!(asr_to_tts)).clicked(actions) {
                let text = self.transcription.transcript().to_owned();
                if !text.is_empty() {
                    self.ui.text_input(cx, ids!(tts_text)).set_text(cx, &text);
                    self.ui
                        .label(cx, ids!(tts_status))
                        .set_text(cx, "已填入转写文字 · 可编辑后朗读");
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

    pub fn asr_clip_pending(&self) -> bool {
        self.workspace.clip_passes > 0
    }

    pub fn sync_asr_details_room(&mut self, cx: &mut Cx) {
        let open = self.workspace.asr_details;
        let closed = if self.workspace.narrow == Some(true) {
            128.0
        } else {
            188.0
        };
        self.workspace.transcript_height = if open { 44.0 } else { closed };
        self.ui
            .text_input(cx, ids!(transcript))
            .set_height(cx, Size::Fixed(self.workspace.transcript_height));
        if let Some(mut pad) = self.ui.view(cx, ids!(asr_details_pad)).borrow_mut() {
            pad.walk.height = Size::Fixed(0.0);
            pad.redraw(cx);
        }
        self.workspace.clip_passes = 0;
        if open {
            self.ui
                .view(cx, ids!(pages))
                .set_scroll_pos(cx, Vec2d::default());
            cx.stop_timer(self.timer);
            self.timer = cx.start_interval(1.0 / 30.0);
        }
    }

    /// Pull the open recognition settings up until the viewport edge falls
    /// between widgets. A leftover sliver is pushed below the fold.
    pub fn settle_asr_clip(&mut self, cx: &mut Cx) {
        if self.workspace.clip_passes == 0 || !self.workspace.asr_details {
            return;
        }
        let transcript = self.ui.widget(cx, ids!(transcript)).area().rect(cx);
        if transcript.size.y < 8.0
            || (transcript.size.y - self.workspace.transcript_height).abs() > 8.0
        {
            return;
        }
        let pages = self.ui.widget(cx, ids!(pages)).area().rect(cx);
        if pages.size.y < 40.0 {
            return;
        }
        self.workspace.clip_passes -= 1;
        let bottom = pages.pos.y + pages.size.y - 2.0;
        let watched = [
            ids!(asr_details_title),
            ids!(audio_path_name),
            ids!(audio_path),
            ids!(asr_other_language),
        ];
        let mut straddler: Option<(f64, f64)> = None;
        for id in watched {
            let rect = self.ui.widget(cx, id).area().rect(cx);
            if rect.size.y < 2.0 {
                continue;
            }
            let top = rect.pos.y;
            let end = top + rect.size.y;
            let touches = end >= bottom - 6.0 && top < bottom - 10.0;
            if top < bottom && (end > bottom + 1.0 || touches) {
                let closer = straddler.map(|(prev, _)| top < prev).unwrap_or(true);
                if closer {
                    straddler = Some((top, rect.size.y));
                }
            }
        }
        let Some((top, height)) = straddler else {
            self.workspace.clip_passes = 0;
            return;
        };
        let end = top + height;
        let visible = (bottom - top).max(0.0);
        let hidden = if end > bottom + 1.0 {
            (end - bottom).max(22.0)
        } else {
            22.0
        };
        let floor = 32.0;
        let next = (self.workspace.transcript_height - hidden - 6.0).max(floor);
        if next < self.workspace.transcript_height - 0.5 {
            self.workspace.transcript_height = next;
            self.ui
                .text_input(cx, ids!(transcript))
                .set_height(cx, Size::Fixed(next));
            self.workspace.clip_passes = self.workspace.clip_passes.max(1);
            return;
        }
        if visible < 18.0 {
            if let Some(mut pad) = self.ui.view(cx, ids!(asr_details_pad)).borrow_mut() {
                let current = match pad.walk.height {
                    Size::Fixed(value) => value,
                    _ => 0.0,
                };
                pad.walk.height = Size::Fixed(current + visible + 8.0);
                pad.redraw(cx);
            }
            self.workspace.clip_passes = self.workspace.clip_passes.max(1);
        }
    }

    pub fn step_workspace_slide(&mut self, cx: &mut Cx, event: &Event) {
        if self.workspace.nav_timer.is_event(event).is_some() {
            self.step_tab_indicator(cx);
        }
    }

    pub fn place_workspace_indicator(&mut self, cx: &mut Cx, event: &Event) {
        if let Event::WindowGeomChange(geometry) = event {
            self.refresh_workspace_layout(cx, geometry.new_geom.inner_size.x);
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
}
