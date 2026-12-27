use std::iter::zip;

use egui::{ComboBox, Grid, ScrollArea, Ui};
use itertools::Itertools;
use strum::IntoEnumIterator;

use crate::{
    asset::{
        colormap::ColormapSelection,
        volume_fraction::{VolumeFractionBuffer, VolumeFractionSettings},
        volume_mask::VolumeMaskBuffer,
    },
    controller::{
        components::{transfer::TransferFunctionEditor, UIComponents},
        icons,
        settings::Settings,
    },
    gpu::Gpu,
    util::{ResponseExtentions, Tracked},
};

pub struct VolumesWidget {
    transfer: TransferFunctionEditor,
    changed: bool,
    // TODO(BRUSH-TARGET-001): The active volume determines the mask edited by
    // the erase brush. Replace this UI selection with an explicit resection
    // mask selection when the dedicated GPU resection texture is introduced.
    selected_volume: Option<u64>,
}

impl Tracked for VolumesWidget {
    fn track(&mut self) {
        self.changed = true;
    }
}

impl Default for VolumesWidget {
    fn default() -> Self {
        Self::new()
    }
}

impl VolumesWidget {
    pub fn new() -> Self {
        Self {
            transfer: TransferFunctionEditor::new(),
            changed: false,
            selected_volume: None,
        }
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        gpu: &Gpu,
        settings: &mut Settings,
        volumes: &mut Vec<VolumeFractionBuffer>,
        masks: &mut [VolumeMaskBuffer],
    ) {
        if volumes.is_empty() {
            self.selected_volume = None;
            settings.erase_brush = false;
            ui.vertical_centered(|ui| {
                ui.weak("Open .nii.gz files using the [📂 open] button");
            });
            return;
        }

        let selection_is_visible = self.selected_volume.is_some_and(|id| {
            volumes
                .iter()
                .any(|volume| volume.settings().id == id && volume.settings().visible)
        });
        if !selection_is_visible {
            settings.erase_brush = false;
            self.selected_volume = volumes
                .iter()
                .find(|volume| volume.settings().visible)
                .map(|volume| volume.settings().id);
        }

        let mut index_to_remove: Option<usize> = None;

        let open = volumes
            .iter()
            .map(|volume| ui.is_new(&volume.settings().name))
            .collect_vec();

        ScrollArea::new([false, true]).show(ui, |ui| {
            for (index, (volume, open)) in zip(volumes.iter_mut(), open).enumerate() {
                let volume = volume.settings_mut();
                if self.selected_volume.is_none() && volume.visible {
                    self.selected_volume = Some(volume.id);
                }

                ui.frame(|ui| {
                    let title = volume.name.clone();
                    let response = ui.collapse(title, open, |ui| {
                        self.show_volume(ui, gpu, settings, volume, masks);
                    });

                    if response.clicked() && volume.visible {
                        self.selected_volume = Some(volume.id);
                    }

                    ui.inline(&response, |ui| {
                        let is_erase_target = self.selected_volume == Some(volume.id);
                        let has_resection_mask = masks
                            .get(volume.mask)
                            .is_some_and(|mask| mask.is_resection());
                        ui.add_enabled_ui(volume.visible && has_resection_mask, |ui| {
                            let brush_selected = settings.erase_brush && is_erase_target;
                            if ui
                                .selectable_label(brush_selected, icons::regular::ERASER)
                                .on_hover_text(if brush_selected {
                                    "Disable the brush (Ctrl+Shift)"
                                } else {
                                    "Select this volume's editable resection mask and enable the brush (Ctrl+Shift)"
                                })
                                .clicked()
                            {
                                if brush_selected {
                                    settings.erase_brush = false;
                                } else {
                                    self.selected_volume = Some(volume.id);
                                    settings.erase_brush = true;
                                }
                            }
                        });
                        if ui.delete().track(self).clicked() {
                            index_to_remove = Some(index);
                        }
                        ui.toggle_visible(&mut volume.visible).track(self);
                    });
                });
            }
        });

        if let Some(index) = index_to_remove {
            let removed = volumes.remove(index);
            if self.selected_volume == Some(removed.settings().id) {
                settings.erase_brush = false;
                self.selected_volume = volumes
                    .iter()
                    .find(|volume| volume.settings().visible)
                    .map(|volume| volume.settings().id);
            }
            self.track();
        }
    }

    pub fn changed(&self) -> bool {
        self.changed
    }

    pub fn reset_changed(&mut self) {
        self.changed = false;
    }

    pub fn erase_mask_index(
        &self,
        volumes: &[VolumeFractionBuffer],
    ) -> Option<usize> {
        let selected = self.selected_volume?;
        volumes
            .iter()
            .find(|volume| {
                volume.settings().id == selected && volume.settings().visible
            })
            .map(|volume| volume.settings().mask)
    }

    pub fn active_volume_index(
        &self,
        volumes: &[VolumeFractionBuffer],
    ) -> Option<usize> {
        let selected = self.selected_volume;
        volumes
            .iter()
            .position(|volume| selected.is_some_and(|id| volume.settings().id == id))
            .or_else(|| volumes.iter().position(|volume| volume.settings().visible))
            .or_else(|| {
                volumes
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, volume)| volume.size().element_product())
                    .map(|(index, _)| index)
            })
    }

    fn show_volume(
        &mut self,
        ui: &mut Ui,
        gpu: &Gpu,
        settings: &mut Settings,
        volume: &mut VolumeFractionSettings,
        masks: &mut [VolumeMaskBuffer],
    ) {
        let volume_id = volume.id;
        if settings.erase_brush
            && self.selected_volume == Some(volume_id)
            && !masks
                .get(volume.mask)
                .is_some_and(|mask| mask.is_resection())
        {
            settings.erase_brush = false;
        }
        self.transfer.show(ui, volume);
        self.changed |= self.transfer.changed();

        ui.separator();

        Grid::new("VolumeSettingsGrid")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Opacity").on_hover_text(
                    "Overall opacity of this volume. Scales how strongly it \
                     absorbs and scatters light after the transfer function, \
                     so you can fade a volume in or out without re-editing \
                     every stop.",
                );
                ui.slider(&mut volume.opacity, 0.0..=1.0).track(self);
                ui.end_row();

                ui.label("Mask").on_hover_text(
                    "Restrict this volume to a region of interest using a mask \
                     from the Masks tab.",
                );
                ui.horizontal(|ui| {
                    ComboBox::from_id_salt("VolumeMask")
                        .selected_text(masks[volume.mask].settings().name.clone())
                        .width(ui.available_width())
                        .show_ui(ui, |ui| {
                            for (index, mask) in masks.iter().enumerate() {
                                let response = ui.selectable_value(
                                    &mut volume.mask,
                                    index,
                                    mask.settings().name.clone(),
                                );
                                if response.changed() {
                                    self.selected_volume = Some(volume_id);
                                    if mask.settings().name == "None" {
                                        settings.erase_brush = false;
                                    }
                                }
                                response.track(self);
                            }
                        })
                        .response
                        .on_hover_text(
                            "One mask is applied to this volume. It clips/attenuates the volume; \
                             it does not colorize or overlay a segmentation. Masks must be \
                             assigned here manually.",
                        );
                });
                ui.end_row();

                ui.label("Colormap").on_hover_text(
                    "Recolour this volume with a perceptually uniform colormap \
                     (useful for scalar maps). Applied after the transfer \
                     function and lighting.",
                );
                ui.horizontal(|ui| {
                    ui.checkbox(&mut volume.use_colormap, "")
                        .on_hover_text("Turn the colormap on or off for this volume.")
                        .track(self);
                    ComboBox::from_id_salt(format!("{}_VolumeColormap", volume.name))
                        .width(ui.available_width())
                        .selected_text(format!("{:?}", volume.colormap))
                        .show_ui(ui, |ui| {
                            for map in ColormapSelection::iter() {
                                ui.selectable_value(
                                    &mut volume.colormap,
                                    map,
                                    format!("{:?}", map),
                                )
                                .track(self);
                            }
                        })
                        .response
                        .on_hover_text("Colormap used to recolour this volume.");
                })
            });

        if self.selected_volume == Some(volume_id) {
            ui.collapse("Brush tools", false, |ui| {
                ui.horizontal(|ui| {
                    ui.label("History");
                    if let Some(mask) = masks.get_mut(volume.mask) {
                        let editable = mask.settings().name != "None";
                        ui.add_enabled_ui(editable, |ui| {
                            if ui
                                .add_enabled(mask.can_undo(), egui::Button::new("Undo"))
                                .on_hover_text("Undo the last erase stroke")
                                .clicked()
                                && mask.undo(gpu)
                            {
                                self.track();
                            }
                            if ui
                                .add_enabled(mask.can_redo(), egui::Button::new("Redo"))
                                .on_hover_text("Redo the last undone erase stroke")
                                .clicked()
                                && mask.redo(gpu)
                            {
                                self.track();
                            }
                            if ui
                                .add_enabled(mask.can_reset(), egui::Button::new("Reset"))
                                .on_hover_text("Restore this mask to its original state")
                                .clicked()
                                && mask.reset(gpu)
                            {
                                self.track();
                            }
                        });
                    } else {
                        ui.weak("No mask assigned");
                    }
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label("Radius");
                    let slider_width = (ui.available_width() - 150.0).max(40.0);
                    ui.add_sized(
                        [slider_width, ui.spacing().interact_size.y],
                        egui::Slider::new(&mut settings.brush_radius, 1.0..=10.0)
                            .step_by(0.5)
                            .show_value(false),
                    )
                    .on_hover_text("Brush radius in millimetres")
                    .track(self);
                    ui.label(format!("{:.1} mm", settings.brush_radius));
                    ui.checkbox(&mut settings.show_brush_center_dot, "Center dot")
                        .track(self);
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label("Sensitivity");
                    let slider_width = (ui.available_width() - 100.0).max(40.0);
                    ui.add_sized(
                        [slider_width, ui.spacing().interact_size.y],
                        egui::Slider::new(&mut settings.brush_sensitivity, 0.0..=100.0)
                            .step_by(5.0)
                            .show_value(false),
                    )
                    .on_hover_text(
                        "Percent removed from each touched voxel per stroke. \
                         Each voxel is affected once per stroke.",
                    )
                    .track(self);
                    ui.label(format!("{:.0}%", settings.brush_sensitivity));
                });
            });

        }
    }
}
