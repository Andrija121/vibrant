use std::iter::zip;

use egui::{Button, ComboBox, Grid, Ui};
use itertools::Itertools;

use crate::{
    asset::{
        volume_fraction::VolumeFractionBuffer,
        volume_mask::{VolumeMaskBuffer, VolumeMaskSettings},
    },
    controller::components::UIComponents,
    util::{ResponseExtentions, Tracked},
};

#[derive(Debug, Default)]
pub struct MasksWidget {
    changed: bool,
    selected_volume_id: Option<u64>,
    create_requested: Option<usize>,
}

impl Tracked for MasksWidget {
    fn track(&mut self) {
        self.changed = true;
    }
}

impl MasksWidget {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn take_create_requested(&mut self) -> Option<usize> {
        self.create_requested.take()
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        volumes: &[VolumeFractionBuffer],
        masks: &mut [VolumeMaskBuffer],
    ) {
        let selected_index = self
            .selected_volume_id
            .and_then(|id| volumes.iter().position(|v| v.settings().id == id))
            .or_else(|| (!volumes.is_empty()).then_some(0));

        self.selected_volume_id = selected_index.map(|i| volumes[i].settings().id);

        let selected_label = selected_index
            .map(|i| volumes[i].settings().name.as_str())
            .unwrap_or("No volumes loaded");

        ui.horizontal(|ui| {
            ui.add_enabled_ui(!volumes.is_empty(), |ui| {
                ComboBox::from_id_salt("empty_mask_target_volume")
                    .selected_text(selected_label)
                    .show_ui(ui, |ui| {
                        for volume in volumes {
                            let settings = volume.settings();
                            ui.selectable_value(
                                &mut self.selected_volume_id,
                                Some(settings.id),
                                &settings.name,
                            );
                        }
                    });

                if ui
                    .add(Button::new("➕ Create Empty Mask"))
                    .on_hover_text("Create a blank mask aligned to the selected volume")
                    .clicked()
                {
                    self.create_requested = selected_index;
                    self.changed = true;
                }
            });
        });

        ui.separator();

        let mut masks = masks
            .iter_mut()
            .filter(|mask| mask.settings().name != "None")
            .collect_vec();

        if masks.is_empty() {
            ui.vertical_centered(|ui| {
                ui.weak("Open *mask*.nii.gz files using the [📂 open] button");
            });
            return;
        }

        let open = masks
            .iter()
            .map(|mask| ui.is_new(&mask.settings().name))
            .collect_vec();

        for (mask, open) in zip(masks.iter_mut(), open) {
            let settings = mask.settings_mut();

            ui.frame(|ui| {
                let title = settings.name.clone();
                let response = ui.collapse(title, open, |ui| {
                    self.show_mask(ui, settings);
                });

                ui.inline(&response, |ui| {
                    if ui.color_edit_button_rgb(&mut settings.color).changed() {
                        self.track();
                    }
                    ui.toggle_inverted(&mut settings.inverted).track(self);
                    ui.toggle_visible(&mut settings.visible).track(self);
                });
            });
        }
    }

    pub fn changed(&self) -> bool {
        self.changed
    }

    pub fn reset_changed(&mut self) {
        self.changed = false;
    }

    fn show_mask(&mut self, ui: &mut Ui, mask: &mut VolumeMaskSettings) {
        if !mask.sdf {
            return;
        }

        Grid::new("MaskSettings").num_columns(2).show(ui, |ui| {
            ui.label("Offset").on_hover_text(
                "Grow or shrink the masked region. Negative values erode \
                 inward, positive values dilate outward.",
            );

            ui.slider(&mut mask.offset, -1.0..=1.0).track(self);
            ui.end_row();

            ui.label("Smoothing").on_hover_text(
                "Softness of the mask edge. Higher values fade the boundary \
                 over a wider band instead of a hard cut.",
            );
            ui.slider(&mut mask.width, 0.1..=1.0).track(self);
            ui.end_row();
        });
    }
}