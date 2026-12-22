//! The Chunks tab: how each document was cut into passages, and exactly
//! what is indexed for each one.

use eframe::egui::{self, RichText};
use egui_extras::{Column, TableBuilder};
use egui_plot::{Bar, BarChart, Plot};

use super::{ACCENT, Action, BAD, InspectorApp, WARN, stat};
use crate::index::{Doc, Index};

/// The short status shown beside a document.
fn doc_status(doc: &Doc) -> Vec<(String, egui::Color32, String)> {
    let mut out = Vec::new();
    if !doc.duplicate_of.is_empty() {
        out.push(("duplicate".to_string(), WARN, format!("Same content as {}. Not indexed.", doc.duplicate_of)));
    }
    if !doc.superseded_by.is_empty() {
        out.push(("superseded".to_string(), WARN, format!("Replaced by {}. Left out of search.", doc.superseded_by)));
    }
    if !doc.groups.is_empty() {
        out.push(("restricted".to_string(), ACCENT, format!("Readable only by: {}", doc.groups.join(", "))));
    }
    if !doc.amended_by.is_empty() {
        let who: Vec<String> = doc
            .amended_by
            .iter()
            .map(|a| if a.section.is_empty() { a.doc_no.clone() } else { format!("{} (section {})", a.doc_no, a.section) })
            .collect();
        out.push(("amended".to_string(), ACCENT, format!("Changed in part by: {}", who.join(", "))));
    }
    if !doc.warnings.is_empty() {
        out.push(("warning".to_string(), BAD, doc.warnings.join("\n")));
    }
    out
}

impl InspectorApp {
    pub(super) fn chunks_tab(&mut self, ui: &mut egui::Ui, index: &Index) {
        if self.doc_selected.as_ref().is_none_or(|id| !index.docs.contains_key(id)) {
            // Start on the selected passage's document, else the first with passages.
            self.doc_selected = self
                .selected
                .filter(|&c| c < index.chunks.len())
                .map(|c| index.chunks[c].doc_id.clone())
                .or_else(|| index.docs.values().find(|d| d.chunks > 0).map(|d| d.id.clone()));
        }
        egui::Panel::left("documents").resizable(true).default_size(430.0).min_size(300.0).show(ui, |ui| {
            self.size_overview(ui, index);
            ui.separator();
            self.document_list(ui, index);
        });
        egui::CentralPanel::default().show(ui, |ui| self.document_view(ui, index));
    }

    /// How big the passages are across the whole index.
    fn size_overview(&self, ui: &mut egui::Ui, index: &Index) {
        let mut words: Vec<usize> = index.chunks.iter().map(|c| c.words()).collect();
        words.sort_unstable();
        if words.is_empty() {
            ui.label(RichText::new("The index has no passages.").color(WARN));
            return;
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            stat(ui, "Passages", &words.len().to_string(), None, "");
            stat(ui, "Median words", &words[words.len() / 2].to_string(), None, "Half the passages are shorter than this.");
            stat(ui, "Shortest", &words[0].to_string(), None, "Very short passages carry little meaning for vector search.");
            stat(ui, "Longest", &words[words.len() - 1].to_string(), None, "Long passages blur several topics into one vector.");
        });
        const BUCKET: usize = 20;
        let top = words[words.len() - 1] / BUCKET;
        let bars: Vec<Bar> = (0..=top)
            .map(|b| {
                let count = words.iter().filter(|w| **w / BUCKET == b).count();
                Bar::new((b * BUCKET) as f64 + BUCKET as f64 / 2.0, count as f64).width(BUCKET as f64 * 0.9)
            })
            .collect();
        ui.label(RichText::new("Passages by length in words").size(11.5).weak());
        Plot::new("size_histogram")
            .height(90.0)
            .include_y(0.0)
            .allow_drag(false)
            .allow_zoom(false)
            .allow_scroll(false)
            .allow_boxed_zoom(false)
            .show_grid(false)
            .label_formatter(|_| None)
            .show(ui, |plot| plot.bar_chart(BarChart::new("passages", bars).color(ACCENT)));
    }

    fn document_list(&mut self, ui: &mut egui::Ui, index: &Index) {
        let row_height = ui.text_style_height(&egui::TextStyle::Body) + 6.0;
        let mut pick: Option<String> = None;
        let selectable = super::rows_take_the_pointer(ui);
        TableBuilder::new(ui)
            .id_salt("document_list")
            .striped(true)
            .sense(egui::Sense::click())
            .column(Column::remainder().at_least(160.0).clip(true))
            .column(Column::exact(64.0))
            .column(Column::exact(140.0).clip(true))
            .header(22.0, |mut header| {
                for title in ["Document", "Passages", "Status"] {
                    header.col(|ui| {
                        ui.strong(title);
                    });
                }
            })
            .body(|mut body| {
                for doc in index.docs.values() {
                    body.row(row_height, |mut row| {
                        row.set_selected(self.doc_selected.as_deref() == Some(doc.id.as_str()));
                        row.col(|ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("●").color(Self::doc_colour(index, &doc.id)));
                                ui.add(egui::Label::new(&doc.id).truncate()).on_hover_text(&doc.id);
                            });
                        });
                        row.col(|ui| {
                            ui.label(doc.chunks.to_string());
                        });
                        row.col(|ui| {
                            ui.horizontal(|ui| {
                                for (text, colour, hover) in doc_status(doc) {
                                    ui.label(RichText::new(text).size(11.5).color(colour)).on_hover_text(hover);
                                }
                            });
                        });
                        if row.response().clicked() {
                            pick = Some(doc.id.clone());
                        }
                    });
                }
            });
        super::text_selection_back(ui, selectable);
        if pick.is_some() {
            self.doc_selected = pick;
        }
    }

    fn document_view(&mut self, ui: &mut egui::Ui, index: &Index) {
        let Some(doc) = self.doc_selected.as_ref().and_then(|id| index.docs.get(id)) else {
            ui.label(RichText::new("Choose a document on the left.").weak());
            return;
        };
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("●").color(Self::doc_colour(index, &doc.id)));
            ui.heading(&doc.id);
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("{} · {}", doc.kind, doc.label())).weak());
            if doc.pages > 0 {
                ui.label(RichText::new(format!("{} pages", doc.pages)).weak());
            }
            for (text, colour, hover) in doc_status(doc) {
                ui.label(RichText::new(format!("{text}: {hover}")).color(colour));
            }
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.show_search_text, "Show what is indexed").on_hover_text(
                "The text keyword search and the embedding model actually get: the passage with its document title \
                 and section path in front, plus hints such as turbine ranges written out.",
            );
            ui.checkbox(&mut self.show_tokens, "Show keyword tokens").on_hover_text(
                "The words this passage can be found by, after docqa's tokenizer: lowercased, plural s dropped, \
                 part numbers kept whole and in pieces, likely OCR mistakes also indexed in corrected form.",
            );
        });
        ui.separator();

        let positions: Vec<usize> = (0..index.chunks.len()).filter(|&i| index.chunks[i].doc_id == doc.id).collect();
        if positions.is_empty() {
            ui.label(RichText::new("This document has no passages in the index.").weak());
            return;
        }
        let mut pick: Option<usize> = None;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            for &position in &positions {
                let c = &index.chunks[position];
                let chosen = self.selected == Some(position);
                let frame = egui::Frame::group(ui.style()).fill(if chosen { ui.visuals().selection.bg_fill.gamma_multiply(0.25) } else { egui::Color32::TRANSPARENT });
                let response = frame
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(format!("{}", index.place_in_doc(position).0)).strong());
                            if !c.section.is_empty() {
                                ui.label(RichText::new(format!("§ {}", c.section)).strong());
                            }
                            if c.page > 0 {
                                ui.label(RichText::new(format!("page {}", c.page)).weak());
                            }
                            ui.label(RichText::new(format!("{} words · {} index tokens", c.words(), index.bm25.doc_len(position))).weak());
                            if c.quoted {
                                ui.label(RichText::new("quoted email history").color(WARN));
                            }
                        });
                        let text = if self.show_search_text { &c.search_text } else { &c.text };
                        ui.add(egui::Label::new(text).wrap());
                        if self.show_tokens {
                            let tokens: Vec<String> = index
                                .bm25
                                .tokens_of(position)
                                .into_iter()
                                .map(|(token, count)| if count > 1 { format!("{token}×{count}") } else { token })
                                .collect();
                            ui.add(egui::Label::new(RichText::new(tokens.join("  ")).monospace().size(11.5).weak()).wrap());
                        }
                    })
                    .response;
                if response.interact(egui::Sense::click()).clicked() {
                    pick = Some(position);
                }
                ui.add_space(2.0);
            }
        });
        if let Some(position) = pick {
            self.actions.push(Action::Select(position));
        }
    }
}
