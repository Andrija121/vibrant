pub mod camera;
pub mod components;
pub mod event;
pub mod icons;
pub mod light;
pub mod picking;
pub mod settings;
pub mod state;
pub mod status;
pub mod widgets;

use camera::Camera;
use egui::{Align, CentralPanel, Frame, Layout, Ui};
use egui::{Panel, Rect};
use egui_dock::{DockArea, DockState, NodeIndex, Style as DockStyle};
use event::Event;
use glam::{Vec2, Vec3, Vec4Swizzles};
use light::Light;
use settings::Settings;
use state::ControllerState;
use status::Status;
use web_time::Instant;
use winit::dpi::PhysicalSize;

use crate::controller::widgets::controls::ControlsWidget;
use crate::controller::widgets::{
    crop::CropWidget, masks::MasksWidget, rendering::RenderingWidget,
    tractography::TractographyWidget, volumes::VolumesWidget,
};
use crate::{asset::Asset, file::FileStage, gpu::{warmup, Gpu}, surface::accumulate::AccumulationStatus}; //gpu::{warmup, Gpu}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
enum Tab {
    Slicing,
    #[default]
    Volumes,
    Masks,
    Tractography,
    Rendering,
    Controls,
    Debug,
}

impl Tab {
    fn icon_label(self) -> (&'static str, &'static str) {
        match self {
            Tab::Slicing => (icons::regular::CROP, "Slicing"),
            Tab::Volumes => (icons::regular::BRAIN, "Volumes"),
            Tab::Masks => (icons::regular::CIRCLE_HALF, "Masks"),
            Tab::Tractography => (icons::regular::PATH, "Tractography"),
            Tab::Rendering => (icons::regular::LIGHTBULB, "Rendering"),
            Tab::Controls => (icons::regular::MOUSE, "Controls"),
            Tab::Debug => (icons::regular::BUG, "Debug"),
        }
    }
}

fn default_dock_state() -> DockState<Tab> {
    let mut tabs = vec![Tab::Slicing, Tab::Rendering];
    if cfg!(debug_assertions) {
        tabs.push(Tab::Debug);
    }

    let mut dock_state = DockState::new(tabs);
    let surface = dock_state.main_surface_mut();

    let [_, data] = surface.split_below(
        NodeIndex::root(),
        0.4,
        vec![Tab::Volumes, Tab::Masks, Tab::Tractography],
    );

    let [_, rendering] = surface.split_below(data, 0.7, vec![Tab::Controls]);
    surface[rendering].set_collapsed(true);

    dock_state
}

/// Borrows the app state needed to render whichever tab is active, so
/// `egui_dock::DockArea` can dispatch to it without knowing about
/// `Controller`'s fields.
struct ControllerTabViewer<'a> {
    gpu: &'a Gpu,
    asset: &'a mut Asset,
    camera: &'a mut Camera,
    settings: &'a mut Settings,
    volumes_widget: &'a mut VolumesWidget,
    mask_widget: &'a mut MasksWidget,
    tractography_widget: &'a mut TractographyWidget,
    crop_widget: &'a mut CropWidget,
    rendering_widget: &'a mut RenderingWidget,
    controls_widget: &'a mut ControlsWidget,
    hdr_headroom_limit: Option<f32>,
    accumulation: AccumulationStatus,
}

impl egui_dock::TabViewer for ControllerTabViewer<'_> {
    type Tab = Tab;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        egui::Id::new(*tab)
    }

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        let (icon, label) = tab.icon_label();
        format!("{icon} {label}").into()
    }

    fn is_closeable(&self, _tab: &Self::Tab) -> bool {
        false
    }

    fn scroll_bars(&self, tab: &Self::Tab) -> [bool; 2] {
        match tab {
            // These widgets scroll their own item list, so they manage their
            // own `ScrollArea` instead of the dock body's.
            Tab::Volumes | Tab::Tractography => [false, false],
            _ => [false, true],
        }
    }

    fn ui(&mut self, ui: &mut Ui, tab: &mut Self::Tab) {
        match tab {
            Tab::Slicing => {
                self.crop_widget.show(ui, &mut self.asset.crop);
            }
            Tab::Volumes => {
                self.volumes_widget.show(
                    ui,
                    self.gpu,
                    self.settings,
                    &mut self.asset.volumes,
                    &mut self.asset.masks,
                );
            }
            Tab::Masks => {
                self.mask_widget.show(ui, &self.asset.volumes, &mut self.asset.masks);
            }
            Tab::Tractography => {
                self.tractography_widget
                    .show(ui, &mut self.asset.line, self.settings);
            }
            Tab::Rendering => {
                self.rendering_widget.show(
                    ui,
                    &mut self.asset.hdri,
                    self.camera,
                    self.settings,
                    self.hdr_headroom_limit,
                );
            }
            Tab::Controls => {
                self.controls_widget.show(ui);
            }
            Tab::Debug => {
                self.rendering_widget.show_debug(
                    ui,
                    &mut self.asset.hdri,
                    self.settings,
                    self.accumulation,
                );
            }
        }
    }
}

pub struct Controller {
    state: ControllerState,
    camera: Camera,
    light: Light,
    settings: Settings,
    time: Instant,

    volumes_widget: VolumesWidget,
    mask_widget: MasksWidget,
    tractography_widget: TractographyWidget,
    crop_widget: CropWidget,
    rendering_widget: RenderingWidget,
    controls_widget: ControlsWidget,

    dock_state: DockState<Tab>,

    viewport: Rect,
    hovered: bool,
    brush_ray_origin: Vec3,
    brush_ray_direction: Vec3,
    brush_dragging: bool,
    brush_drag_started: bool,
    show_resection_metrics: bool,

    /// The 3D world-space point under the mouse cursor, computed every frame
    /// from `state.position`, `viewport`, and the camera matrices.
    /// Uses pivot-plane intersection so it is always valid when the cursor is
    /// over the 3D viewport. `None` when the viewport has zero size.
    mouse_world: Option<Vec3>,
}

impl Default for Controller {
    fn default() -> Self {
        Self::new()
    }
}

impl Controller {
    pub fn new() -> Self {
        Self {
            state: ControllerState::default(),
            camera: Camera::new(),
            light: Light::new(),
            settings: Settings::new(),
            time: Instant::now(),

            volumes_widget: VolumesWidget::new(),
            mask_widget: MasksWidget::new(),
            tractography_widget: TractographyWidget::new(),
            crop_widget: CropWidget::new(),
            rendering_widget: RenderingWidget::new(),
            controls_widget: ControlsWidget::new(),

            dock_state: default_dock_state(),

            viewport: Rect::ZERO,
            hovered: true,
            brush_ray_origin: Vec3::ZERO,
            brush_ray_direction: Vec3::Z,
            brush_dragging: false,
            brush_drag_started: false,
            show_resection_metrics: false,

            mouse_world: None,
        }
    }

    pub fn rendering(&self) -> &RenderingWidget {
        &self.rendering_widget
    }

    pub fn rendering_mut(&mut self) -> &mut RenderingWidget {
        &mut self.rendering_widget
    }

    pub fn crop(&self) -> &CropWidget {
        &self.crop_widget
    }

    pub fn tractography(&self) -> &TractographyWidget {
        &self.tractography_widget
    }

    pub fn volumes(&self) -> &VolumesWidget {
        &self.volumes_widget
    }

    pub fn masks(&self) -> &MasksWidget {
        &self.mask_widget
    }

    pub fn radiance(&self) -> &RenderingWidget {
        &self.rendering_widget
    }

    /// Bring the tab responsible for a data kind to the front. Called from
    /// `Asset::update` right after new files of that kind are loaded, so the
    /// dock tab system mirrors the old collapsing-header behaviour where
    /// loading a file auto-opened its section - tabs don't render at all
    /// while inactive, so that can no longer happen from inside the widget.
    pub fn focus_volumes_tab(&mut self) {
        self.focus_tab(Tab::Volumes);
    }

    pub fn focus_masks_tab(&mut self) {
        self.focus_tab(Tab::Masks);
    }

    pub fn focus_tractography_tab(&mut self) {
        self.focus_tab(Tab::Tractography);
    }

    fn focus_tab(&mut self, tab: Tab) {
        if let Some(path) = self.dock_state.find_tab(&tab) {
            let _ = self.dock_state.set_active_tab(path);
            self.dock_state[path.node_path()].set_collapsed(false);
            self.dock_state
                .set_focused_node_and_surface(path.node_path());
        }
    }

    pub fn event(&mut self, event: Event) {
        let ctrl_shift_was_down = self.state.control && self.state.shift;
        self.state = self.state.update(event);
        if !ctrl_shift_was_down && self.state.control && self.state.shift {
            self.settings.erase_brush = !self.settings.erase_brush;
        }

        if !self.settings.erase_brush {
            self.camera.update(&self.state);
        }
        self.light.update(&self.state);
    }

    pub fn ui(
        &mut self,
        ui: &mut Ui,
        gpu: &Gpu,  //new line
        asset: &mut Asset,
        scale: f32,
        hdr_headroom_limit: Option<f32>,
        // Live accumulation progress from the renderer.
        accumulation: AccumulationStatus,
    ) {
        self.crop_widget.reset_changed();
        self.volumes_widget.reset_changed();
        self.mask_widget.reset_changed();
        self.tractography_widget.reset_changed();
        self.rendering_widget.reset_changed();

        Panel::top("TopBottomPanel").show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .button("📂 open")
                    .on_hover_text(
                        "Load imaging data: NIfTI volumes (.nii / .nii.gz), \
                         tractograms (.tck), track scalars (.tsf), and .exr \
                         environment maps. A file whose name contains \"mask\" \
                         is loaded as a mask.",
                    )
                    .clicked()
                {
                    FileStage::load();
                }

                if ui
                    .button("📷 screenshot")
                    .on_hover_text(
                        "Save the current view as a PNG with a transparent \
                         background, ready to drop into a figure or slide.",
                    )
                    .clicked()
                {
                    FileStage::save();
                }

                if ui
                    .button("📊 Calculations")
                    .on_hover_text("Show or hide resection calculations.")
                    .clicked()
                {
                    self.show_resection_metrics = !self.show_resection_metrics;
                }

                if ui
                    .button(format!("{} GitHub", icons::regular::GITHUB_LOGO))
                    .on_hover_text("Open the VIBRANT source repository on GitHub.")
                    .clicked()
                {
                    ui.ctx().open_url(egui::OpenUrl::new_tab(
                        "https://github.com/as-the-crow-flies/vibrant",
                    ));
                }

                let mut status = Status::default();
                if let Some((built, total)) = warmup::progress() {
                    status.progress(
                        format!("Compiling shaders {built}/{total}"),
                        built as f32 / total as f32,
                    );
                }

                // Show the live 3D coordinates in the top toolbar
                if let Some(p) = self.mouse_world {
                    ui.separator();
                    ui.label(format!("Cursor 3D: ({:.1}, {:.1}, {:.1})", p.x, p.y, p.z))
                        .on_hover_text("3D world-space position under the mouse cursor");
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    status.show(ui);
                });
            });
        });

        Panel::left("SidePanelLeft")
            .frame(Frame::NONE)
            .show_separator_line(false)
            .min_size(400.0)
            .max_size(1000.0)
            .show(ui, |ui| {
                ui.take_available_width();

                let mut viewer = ControllerTabViewer {
                    gpu,
                    asset: &mut *asset,
                    camera: &mut self.camera,
                    settings: &mut self.settings,
                    volumes_widget: &mut self.volumes_widget,
                    mask_widget: &mut self.mask_widget,
                    tractography_widget: &mut self.tractography_widget,
                    crop_widget: &mut self.crop_widget,
                    rendering_widget: &mut self.rendering_widget,
                    controls_widget: &mut self.controls_widget,
                    hdr_headroom_limit,
                    accumulation,
                };

                DockArea::new(&mut self.dock_state)
                    .style(DockStyle::from_egui(ui.style()))
                    .show_leaf_close_all_buttons(false)
                    .show_close_buttons(false)
                    .show_inside(ui, &mut viewer);
            });


        if let Some(target_volume) = self.mask_widget.take_create_requested() {
            asset.create_empty_mask(gpu, Some(target_volume));
        }

        if let Some(mask_index) = self.mask_widget.take_delete_requested() {
            asset.delete_mask(mask_index, &mut self.settings);
        }
        
        let viewport = CentralPanel::no_frame().show(ui, |ui| {
            if asset.volumes.is_empty() && asset.line.is_none() && !FileStage::loading() {
                ui.painter().text(
                    ui.max_rect().center(),
                    egui::Align2::CENTER_CENTER,
                    "Open your first .nii.gz or .tck file using the [📂 open] button",
                    egui::FontId::proportional(20.0),
                    ui.visuals().weak_text_color(),
                );
            }

            if FileStage::loading() {
                let rect =
                    Rect::from_center_size(ui.max_rect().center(), egui::Vec2::splat(48.0));
                egui::Spinner::new().size(32.0).paint_at(ui, rect);
            }

            // Always-visible HUD badge in the bottom-right of the 3D viewport
            if let Some(p) = self.mouse_world {
                let text = format!("3D: ({:.1}, {:.1}, {:.1})", p.x, p.y, p.z);
                let font_id = egui::FontId::monospace(13.0);
                let text_pos = ui.max_rect().right_bottom() - egui::vec2(16.0, 16.0);
                ui.painter().text(
                    text_pos,
                    egui::Align2::RIGHT_BOTTOM,
                    text,
                    font_id,
                    egui::Color32::from_white_alpha(200),
                );
            }
        });

        self.hovered = viewport.response.hovered();
        self.brush_dragging = false;
        self.brush_drag_started = false;
        // TODO(BRUSH-RAY-001): egui and winit provide the mouse interaction.
        // The generated world-space ray is currently used for CPU hit testing.
        // Later, forward the brush center/radius to a GPU compute shader.
        if self.settings.erase_brush {
            if let Some(pointer) = ui.input(|input| input.pointer.hover_pos()) {
                if viewport.response.rect.contains(pointer) {
                    let ndc_x = 2.0 * (pointer.x - viewport.response.rect.min.x)
                        / viewport.response.rect.width()
                        - 1.0;
                    let ndc_y = 1.0 - 2.0 * (pointer.y - viewport.response.rect.min.y)
                        / viewport.response.rect.height();

                    let view_near = self.camera.projection().inverse()
                        * glam::Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
                    let view_far = self.camera.projection().inverse()
                        * glam::Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
                    let near = view_near.xyz() / view_near.w;
                    let far = view_far.xyz() / view_far.w;
                    let world_near = self.camera.transform().transform_point3(near);
                    let world_far = self.camera.transform().transform_point3(far);

                    self.brush_ray_origin = world_near;
                    self.brush_ray_direction = (world_far - world_near).normalize();

                    let primary_down = ui.input(|input| input.pointer.primary_down());
                    if primary_down {
                        self.brush_dragging = true;
                        if ui.input(|input| input.pointer.primary_pressed()) {
                            self.brush_drag_started = true;
                        }
                    }

                    ui.ctx()
                        .set_cursor_icon(egui::CursorIcon::None);

                    let brush_radius_pixels = self.settings.brush_radius
                        * viewport.response.rect.height()
                        / (2.0 * self.camera.extent());
                    ui.painter().circle_stroke(
                        pointer,
                        brush_radius_pixels,
                        egui::Stroke::new(1.5, egui::Color32::RED),
                    );
                    if self.settings.show_brush_center_dot && brush_radius_pixels > 1.0 {
                        ui.painter()
                            .circle_filled(pointer, 1.0, egui::Color32::DARK_GRAY);
                    }
                }
            }
        }
        self.viewport = viewport.response.rect * scale;
        self.camera.set_aspect(self.viewport.aspect_ratio());

        // ── Mouse → 3D world position ─────────────────────────────────────────
        // Compute once per frame after the viewport rect is locked in.
        // Uses pivot-plane intersection so we always get a valid point when
        // the cursor is over the 3D canvas (no GPU readback needed).
        self.mouse_world = {
            let vp = self.viewport;
            let vp_min = Vec2::new(vp.min.x, vp.min.y);
            let vp_size = Vec2::new(vp.width(), vp.height());
            let mouse = self.state.position;

            picking::mouse_ray(
                mouse,
                vp_min,
                vp_size,
                self.camera.projection(),
                self.camera.transform(),
            )
            .and_then(|ray| {
                // In left-handed view space, the orbit camera looks along +Z,
                // and the pivot is at (0, 0, distance).
                // Transforming these by camera.transform() gives their exact
                // world-space counterparts for any yaw, pitch, or pan.
                let cam = self.camera.transform();
                let pivot = (cam * glam::Vec4::new(0.0, 0.0, self.camera.distance, 1.0)).truncate();
                let forward = (cam * glam::Vec4::new(0.0, 0.0, 1.0, 0.0))
                    .truncate()
                    .normalize();
                // Plane through pivot facing camera (normal points against forward direction)
                let plane_normal = -forward;
                picking::ray_pivot_point(&ray, pivot, plane_normal)
            })
        };

        if self.show_resection_metrics {
            let mask_calculations = asset
                .masks
                .iter()
                .enumerate()
                .filter(|(_, mask)| mask.is_resection())
                .map(|(mask_index, mask)| {
                    let volume_name = asset
                        .volumes
                        .iter()
                        .find(|volume| volume.settings().mask == mask_index)
                        .map(|volume| volume.settings().name.clone());
                    let label = volume_name.map_or_else(
                        || mask.settings().name.clone(),
                        |volume_name| format!("{volume_name} · {}", mask.settings().name),
                    );
                    (
                        label,
                        asset
                            .resection_metrics
                            .values(mask_index, mask, &asset.masks),
                    )
                })
                .collect::<Vec<_>>();

            let content_rect = ui.ctx().content_rect();
            let window_width = 420.0;
            let window_pos = egui::pos2(
                (content_rect.right() - window_width - 16.0).max(content_rect.left() + 16.0),
                content_rect.top() + 48.0,
            );
            let window_response = egui::Window::new("Resection calculations")
                .open(&mut self.show_resection_metrics)
                .default_pos(window_pos)
                .default_width(window_width)
                .resizable(true)
                .show(ui.ctx(), |ui| {
                    ui.weak(
                        "Prototype estimates; depend on correctly aligned labels and are not clinically validated.",
                    );
                    if mask_calculations.is_empty() {
                        ui.weak("Create an empty mask to track brush removal.");
                    } else {
                        for (label, metrics) in &mask_calculations {
                            ui.strong(label);
                            ui.weak("Brush removal since this mask was created; each mask uses its own voxel spacing.");
                            egui::Grid::new(format!("ResectionCalculationValues-{label}"))
                                .num_columns(2)
                                .show(ui, |ui| {
                                    ui.label("Resected volume");
                                    if let Some(value) = metrics.removed_volume_cm3 {
                                        ui.strong(format!("{value:.2} cm³"));
                                    } else {
                                        ui.weak(
                                            metrics.removed_status.as_deref().unwrap_or("Calculating…"),
                                        );
                                    }
                                    ui.end_row();

                                    ui.label("EOR").on_hover_text(
                                        "Removed voxels within the assigned Tumor mask divided by all voxels in that mask. Use a binary subregion mask for subregion-specific EOR.",
                                    );
                                    if let Some(value) = metrics.eor_percent {
                                        ui.strong(format!("{value:.1}%"));
                                    } else {
                                        ui.weak(
                                            metrics.tumor_status.as_deref().unwrap_or("Calculating…"),
                                        );
                                    }
                                    ui.end_row();

                                    ui.label("Healthy tissue removed").on_hover_text(
                                        "A simplified proxy: removed voxels inside the Brain mask but outside the Tumor mask.",
                                    );
                                    if let Some(value) = metrics.healthy_tissue_cm3 {
                                        ui.strong(format!("{value:.2} cm³"));
                                    } else {
                                        ui.weak(
                                            metrics.healthy_status.as_deref().unwrap_or("Calculating…"),
                                        );
                                    }
                                    ui.end_row();

                                    ui.label("Critical distance").on_hover_text(
                                        "Nearest voxel-centre distance from removed tissue to the Critical Structure mask; warning at 5 mm.",
                                    );
                                    if let Some(value) = metrics.critical_distance_mm {
                                        let value = format!("{value:.1} mm");
                                        if metrics.critical_warning {
                                            ui.colored_label(egui::Color32::RED, value)
                                                .on_hover_text("Within the 5 mm warning distance.");
                                        } else {
                                            ui.label(value);
                                        }
                                    } else {
                                        ui.weak(
                                            metrics.critical_status.as_deref().unwrap_or("Calculating…"),
                                        );
                                    }
                                    ui.end_row();
                                });
                            ui.separator();
                        }
                    }
                });
            if window_response.is_some_and(|response| {
                ui.input(|input| input.pointer.hover_pos())
                    .is_some_and(|pointer| response.response.rect.contains(pointer))
            }) {
                self.brush_dragging = false;
                self.brush_drag_started = false;
                ui.ctx().set_cursor_icon(egui::CursorIcon::Default);
            }
        }
    }

    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    /// The 3D world-space point directly under the mouse cursor this frame.
    ///
    /// Computed by unprojecting the mouse pixel through the camera matrices
    /// and intersecting with the pivot plane (the plane the orbit camera rotates
    /// around). Always returns a valid point when the cursor is over the 3D
    /// viewport. Returns `None` when the viewport is not yet initialised.
    pub fn mouse_world_position(&self) -> Option<Vec3> {
        self.mouse_world
    }

    /// Whether the view moved since the last call (rotate/pan/zoom/reset),
    /// clearing the flag. Used by the renderer to reset frame accumulation.
    pub fn take_camera_changed(&mut self) -> bool {
        self.camera.take_changed()
    }

    pub fn light(&self) -> &Light {
        &self.light
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    pub fn settings_mut(&mut self) -> &mut Settings {
        &mut self.settings
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        self.settings.width = size.width.max(1);
        self.settings.height = size.height.max(1);
    }

    /// Set the render viewport directly, for headless callers (benches) that
    /// never run the egui pass that normally derives it from the central panel.
    /// Mirrors the `self.viewport` / `set_aspect` lines in [`Self::ui`].
    pub fn set_viewport(&mut self, width: f32, height: f32) {
        self.viewport = Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(width, height));
        self.camera.set_aspect(self.viewport.aspect_ratio());
    }

    pub fn time(&self) -> f32 {
        Instant::now().duration_since(self.time).as_secs_f32()
    }

    pub fn viewport(&self) -> Rect {
        self.viewport
    }

    pub fn hovered(&self) -> bool {
        self.hovered
    }

    pub fn brush_ray(&self) -> (Vec3, Vec3) {
        (self.brush_ray_origin, self.brush_ray_direction)
    }

    pub fn brush_dragging(&self) -> bool {
        self.brush_dragging
    }

    pub fn brush_drag_started(&self) -> bool {
        self.brush_drag_started
    }

    pub fn lighting_changed(&self) -> bool {
        self.changed() || self.light().changed()
    }

    pub fn changed(&self) -> bool {
        self.crop().changed()
            || self.volumes().changed()
            || self.masks().changed()
            || self.tractography().changed()
            || self.rendering().changed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controller::event::Key;

    #[test]
    fn ctrl_shift_toggles_the_brush_once_per_chord_press() {
        let mut controller = Controller::new();

        controller.event(Event::KeyPressed(Key::Control));
        assert!(!controller.settings().erase_brush);

        controller.event(Event::KeyPressed(Key::Shift));
        assert!(controller.settings().erase_brush);

        controller.event(Event::KeyPressed(Key::Shift));
        assert!(controller.settings().erase_brush);

        controller.event(Event::KeyReleased(Key::Shift));
        controller.event(Event::KeyPressed(Key::Shift));
        assert!(!controller.settings().erase_brush);
    }

    #[test]
    fn resection_calculations_start_hidden() {
        let controller = Controller::new();

        assert!(!controller.show_resection_metrics);
    }
}
