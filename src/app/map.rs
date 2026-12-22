//! The Map tab: every passage's embedding flattened to two dimensions, with
//! the question placed among them.

use eframe::egui::{self, Color32, RichText};
use egui_plot::{Line, MarkerShape, Plot, PlotPoint, Points, Text};

use super::{Action, GOOD, InspectorApp, VECTOR, WARN, passage_name};
use crate::index::Index;

impl InspectorApp {
    pub(super) fn map_tab(&mut self, ui: &mut egui::Ui, index: &Index) {
        egui::Panel::right("map_side").resizable(true).default_size(380.0).min_size(260.0).show(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| self.map_side(ui, index));
        });
        egui::CentralPanel::default().show(ui, |ui| {
            let Some(map) = &self.projection else {
                ui.add_space(20.0);
                ui.label(RichText::new("No map: the index has no vectors, or too few passages.").color(WARN));
                ui.label("Run ingest with an embedding model to get vectors.");
                return;
            };
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut self.map_lines, "Lines to the top vector hits");
                ui.checkbox(&mut self.map_show_excluded, "Show superseded documents");
                ui.separator();
                ui.label(RichText::new(format!("These two axes hold {:.0}% of the spread", map.explained * 100.0)).weak()).on_hover_text(
                    "The vectors have hundreds of dimensions; this picture keeps the two in which the passages differ most \
                     (principal component analysis). Use it for the broad layout: which documents sit together, where the \
                     question lands. Passages that look close here may not be close, and the reverse. Exact similarities \
                     are in the Query tab's vector list.",
                );
            });

            let found = self.result.as_ref();
            let question = self.asked.as_ref().and_then(|a| self.cache.get(&a.question)).and_then(|v| map.place(v));
            let selected = self.selected;
            let show_excluded = self.map_show_excluded;
            let visible = |chunk: usize| show_excluded || index.doc_of(chunk).superseded_by.is_empty();

            let response = Plot::new("embedding_map")
                .data_aspect(1.0)
                .show_axes(false)
                .show_grid(false)
                .show_x(false)
                .show_y(false)
                .label_formatter(|_| None)
                .show(ui, |plot| {
                    // One series per document, so each keeps its colour.
                    for doc in index.docs.values() {
                        let points: Vec<[f64; 2]> = index
                            .chunks
                            .iter()
                            .enumerate()
                            .filter(|(i, c)| c.doc_id == doc.id && visible(*i))
                            .map(|(i, _)| map.points[i])
                            .collect();
                        if points.is_empty() {
                            continue;
                        }
                        let current = doc.superseded_by.is_empty();
                        plot.points(
                            Points::new(doc.short(), points)
                                .radius(if current { 5.0 } else { 4.0 })
                                .filled(current)
                                .color(Self::doc_colour(index, &doc.id))
                                .allow_hover(false),
                        );
                    }
                    if let (Some(found), Some(q)) = (found, question) {
                        if self.map_lines {
                            for (chunk, _) in found.vector_all.iter().take(5) {
                                plot.line(Line::new("", vec![q, map.points[*chunk]]).color(VECTOR.gamma_multiply(0.55)).width(1.0).allow_hover(false));
                            }
                        }
                        let chosen: Vec<[f64; 2]> = found.chosen_hits().filter(|h| visible(h.chunk)).map(|h| map.points[h.chunk]).collect();
                        plot.points(Points::new("handed to the model", chosen).radius(9.0).filled(false).color(GOOD).allow_hover(false));
                    }
                    if let Some(q) = question {
                        plot.points(
                            Points::new("question", vec![q]).shape(MarkerShape::Diamond).radius(9.0).color(Color32::from_rgb(240, 240, 240)).allow_hover(false),
                        );
                        plot.points(Points::new("question", vec![q]).shape(MarkerShape::Diamond).radius(6.0).color(VECTOR).allow_hover(false));
                    }
                    if let Some(chunk) = selected.filter(|&c| c < map.points.len() && visible(c)) {
                        plot.points(Points::new("selected", vec![map.points[chunk]]).radius(12.0).filled(false).color(Color32::from_rgb(240, 240, 240)).allow_hover(false));
                    }

                    // The passage under the pointer.
                    let reach = plot.plot_bounds().width() * 0.025;
                    let hovered = plot.pointer_coordinate().and_then(|at| {
                        (0..map.points.len())
                            .filter(|&i| visible(i))
                            .map(|i| (i, (map.points[i][0] - at.x).hypot(map.points[i][1] - at.y)))
                            .filter(|(_, distance)| *distance <= reach)
                            .min_by(|a, b| a.1.total_cmp(&b.1))
                            .map(|(i, _)| i)
                    });
                    if let Some(chunk) = hovered {
                        let [x, y] = map.points[chunk];
                        plot.text(Text::new("", PlotPoint::new(x, y + reach * 1.6), RichText::new(passage_name(index, chunk)).strong()));
                    }
                    (hovered, plot.response().clicked())
                });
            if let (Some(chunk), true) = response.inner {
                self.actions.push(Action::Select(chunk));
            }
        });
    }

    fn map_side(&mut self, ui: &mut egui::Ui, index: &Index) {
        ui.add_space(4.0);
        ui.label(RichText::new("Reading the map").strong());
        ui.label(
            RichText::new(
                "Each dot is a passage, coloured by document. Dots near each other mean roughly the same thing to the \
                 embedding model. The diamond is the question on the Query tab; green rings are the passages handed to \
                 the model. Click a dot to inspect it.",
            )
            .size(11.5)
            .weak(),
        );
        ui.add_space(6.0);
        if self.asked.is_none() {
            ui.label(RichText::new("Ask a question on the Query tab to place it here.").size(11.5).color(WARN));
        } else if self.asked.as_ref().is_some_and(|a| self.cache.get(&a.question).is_none()) {
            ui.label(RichText::new("The question has no embedding, so it cannot be placed.").size(11.5).color(WARN));
        }
        ui.separator();
        ui.label(RichText::new("Documents").strong());
        let mut show: Option<String> = None;
        for doc in index.docs.values().filter(|d| d.chunks > 0) {
            ui.horizontal(|ui| {
                ui.label(RichText::new(if doc.superseded_by.is_empty() { "●" } else { "○" }).color(Self::doc_colour(index, &doc.id)));
                if ui.link(RichText::new(doc.short()).size(11.5)).on_hover_text(&doc.id).clicked() {
                    show = Some(doc.id.clone());
                }
                ui.label(RichText::new(format!("{}", doc.chunks)).size(11.5).weak());
                if !doc.superseded_by.is_empty() {
                    ui.label(RichText::new("superseded").size(11.5).color(WARN));
                }
            });
        }
        if let Some(doc) = show {
            self.actions.push(Action::ShowDocument(doc));
        }
        ui.separator();
        self.passage_detail_compact(ui, index);
    }

    /// The selected passage's text and nearest neighbours, for narrow panels.
    pub(super) fn passage_detail_compact(&mut self, ui: &mut egui::Ui, index: &Index) {
        let Some(chunk) = self.selected.filter(|&c| c < index.chunks.len()) else {
            ui.label(RichText::new("No passage selected.").weak());
            return;
        };
        let c = &index.chunks[chunk];
        let doc = index.doc_of(chunk);
        ui.label(RichText::new(passage_name(index, chunk)).strong().color(Self::doc_colour(index, &doc.id)));
        let (nth, of) = index.place_in_doc(chunk);
        ui.label(RichText::new(format!("{} · passage {nth} of {of} · {} words", doc.label(), c.words())).size(11.5).weak());
        if let Some(found) = &self.result {
            ui.label(
                RichText::new(format!(
                    "For the question: keyword {}, vector {}",
                    super::rank_text(found.keyword_rank_of(chunk)),
                    super::rank_text(found.vector_rank_of(chunk))
                ))
                .size(11.5),
            );
        }
        ui.add_space(4.0);
        ui.add(egui::Label::new(&c.text).wrap().selectable(true));
        ui.add_space(6.0);
        ui.label(RichText::new("Closest passages").strong());
        let mut jump = None;
        for (other, similarity) in index.neighbours(chunk, 6) {
            let text = format!("{similarity:.3}  {}", passage_name(index, other));
            if ui.add(egui::Label::new(RichText::new(text).size(11.5)).truncate().sense(egui::Sense::click())).clicked() {
                jump = Some(other);
            }
        }
        if let Some(other) = jump {
            self.actions.push(Action::Select(other));
        }
        if ui.small_button("Open in Query tab").clicked() {
            self.actions.push(Action::Show(super::Tab::Query));
        }
    }
}
