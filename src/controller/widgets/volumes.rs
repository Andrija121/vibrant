use std::{collections::HashMap, iter::zip};

use egui::{ComboBox, Grid, ScrollArea, Ui};
use itertools::Itertools;
use strum::IntoEnumIterator;

use crate::{
    asset::{
        colormap::ColormapSelection, volume_fraction::VolumeFractionBuffer,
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
    // The active volume's resection layer is edited by the erase brush.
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
        let mut mask_owners = volumes
            .iter()
            .filter_map(|volume| {
                volume
                    .settings()
                    .paired_mask_id
                    .map(|mask_id| (mask_id, volume.settings().id))
            })
            .collect::<HashMap<_, _>>();

        ScrollArea::new([false, true]).show(ui, |ui| {
            for (index, (volume, open)) in zip(volumes.iter_mut(), open).enumerate() {
                let volume_id = volume.settings().id;
                let previous_mask_id = volume.settings().paired_mask_id;
                if self.selected_volume.is_none() && volume.settings().visible {
                    self.selected_volume = Some(volume_id);
                }

                ui.frame(|ui| {
                    let title = volume.settings().name.clone();
                    let response = ui.collapse(title, open, |ui| {
                        self.show_volume(ui, gpu, settings, volume, masks, &mask_owners);
                    });

                    if response.clicked() && volume.settings().visible {
                        self.selected_volume = Some(volume_id);
                    }

                    ui.inline(&response, |ui| {
                        let volume = volume.settings_mut();
                        let is_erase_target = self.selected_volume == Some(volume.id);
                        ui.add_enabled_ui(volume.visible, |ui| {
                            let brush_selected = settings.erase_brush && is_erase_target;
                            if ui
                                .selectable_label(brush_selected, icons::regular::ERASER)
                                .on_hover_text(if brush_selected {
                                    "Disable the brush (Ctrl+Shift)"
                                } else {
                                    "Select this volume; brush edits it and its paired mask (Ctrl+Shift)"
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

                let current_mask_id = volume.settings().paired_mask_id;
                if previous_mask_id != current_mask_id {
                    if let Some(mask_id) = previous_mask_id {
                        if mask_owners.get(&mask_id) == Some(&volume_id) {
                            mask_owners.remove(&mask_id);
                        }
                    }
                    if let Some(mask_id) = current_mask_id {
                        mask_owners.insert(mask_id, volume_id);
                    }
                }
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

    pub fn brush_volume_index(&self, volumes: &[VolumeFractionBuffer]) -> Option<usize> {
        let selected = self.selected_volume?;
        volumes
            .iter()
            .position(|volume| volume.settings().id == selected && volume.settings().visible)
    }

    pub fn active_volume_index(&self, volumes: &[VolumeFractionBuffer]) -> Option<usize> {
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
        volume: &mut VolumeFractionBuffer,
        masks: &mut [VolumeMaskBuffer],
        mask_owners: &HashMap<u64, u64>,
    ) {
        let volume_id = volume.settings().id;
        let volume_settings = volume.settings_mut();
        self.transfer.show(ui, volume_settings);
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
                ui.slider(&mut volume_settings.opacity, 0.0..=1.0)
                    .track(self);
                ui.end_row();

                ui.label("Brush mask")
                    .on_hover_text("Each brush stroke edits this mask and the selected volume.");
                let paired_mask_id = volume_settings.paired_mask_id;
                let paired_mask_name = paired_mask_id
                    .and_then(|id| masks.iter().find(|mask| mask.settings().id == id))
                    .map(|mask| mask.settings().name.as_str())
                    .unwrap_or("None");
                let mut pairing_changed = false;
                egui::ComboBox::from_id_salt(format!("{}_BrushMask", volume_settings.name))
                    .width(ui.available_width())
                    .selected_text(paired_mask_name)
                    .show_ui(ui, |ui| {
                        pairing_changed |= ui
                            .selectable_value(&mut volume_settings.paired_mask_id, None, "None")
                            .changed();
                        for mask in masks.iter().filter(|mask| mask.settings().name != "None") {
                            let id = mask.settings().id;
                            let paired_elsewhere = mask_owners
                                .get(&id)
                                .is_some_and(|owner| *owner != volume_id);
                            let label = if paired_elsewhere {
                                format!("{} (already paired)", mask.settings().name)
                            } else {
                                mask.settings().name.clone()
                            };
                            ui.add_enabled_ui(!paired_elsewhere, |ui| {
                                pairing_changed |= ui
                                    .selectable_value(
                                        &mut volume_settings.paired_mask_id,
                                        Some(id),
                                        label,
                                    )
                                    .changed();
                            });
                        }
                    });
                self.changed |= pairing_changed;
                ui.end_row();

                ui.label("Colormap").on_hover_text(
                    "Recolour this volume with a perceptually uniform colormap \
                     (useful for scalar maps). Applied after the transfer \
                     function and lighting.",
                );
                ui.horizontal(|ui| {
                    ui.checkbox(&mut volume_settings.use_colormap, "")
                        .on_hover_text("Turn the colormap on or off for this volume.")
                        .track(self);
                    ComboBox::from_id_salt(format!("{}_VolumeColormap", volume_settings.name))
                        .width(ui.available_width())
                        .selected_text(format!("{:?}", volume_settings.colormap))
                        .show_ui(ui, |ui| {
                            for map in ColormapSelection::iter() {
                                ui.selectable_value(
                                    &mut volume_settings.colormap,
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
                    ui.label("Volume history");
                    let resection = volume.resection_mask_mut();
                    if ui
                        .add_enabled(resection.can_undo(), egui::Button::new("Undo"))
                        .on_hover_text("Undo the last volume-removal stroke")
                        .clicked()
                        && resection.undo(gpu)
                    {
                        self.track();
                    }
                    if ui
                        .add_enabled(resection.can_redo(), egui::Button::new("Redo"))
                        .on_hover_text("Redo the last undone volume-removal stroke")
                        .clicked()
                        && resection.redo(gpu)
                    {
                        self.track();
                    }
                    if ui
                        .add_enabled(resection.can_reset(), egui::Button::new("Reset"))
                        .on_hover_text("Restore this volume to its original state")
                        .clicked()
                        && resection.reset(gpu)
                    {
                        self.track();
                    }
                });

                if let Some(mask_id) = volume.settings().paired_mask_id {
                    if let Some(mask) = masks.iter_mut().find(|mask| mask.settings().id == mask_id)
                    {
                        ui.horizontal(|ui| {
                            ui.label("Mask history");
                            if ui
                                .add_enabled(mask.can_undo(), egui::Button::new("Undo"))
                                .on_hover_text("Undo the last stroke on the paired mask")
                                .clicked()
                                && mask.undo(gpu)
                            {
                                self.track();
                            }
                            if ui
                                .add_enabled(mask.can_redo(), egui::Button::new("Redo"))
                                .on_hover_text("Redo the last undone paired-mask stroke")
                                .clicked()
                                && mask.redo(gpu)
                            {
                                self.track();
                            }
                            if ui
                                .add_enabled(mask.can_reset(), egui::Button::new("Reset"))
                                .on_hover_text("Restore the paired mask to its original state")
                                .clicked()
                                && mask.reset(gpu)
                            {
                                self.track();
                            }
                        });
                    }
                }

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
