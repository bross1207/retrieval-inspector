//! The Evals tab: the project's golden questions scored under the settings
//! on the left, a pinned baseline to compare with, and a sweep of one
//! setting to see where the scores turn.

use eframe::egui::{self, Color32, RichText};
use egui_extras::{Column, TableBuilder};
use egui_plot::{HLine, Legend, Line, Plot, VLine};

use super::{ACCENT, Action, BAD, Baseline, GOOD, InspectorApp, KEYWORD, Tab, VECTOR, WARN, percent, rank_text, stat};
use crate::evals::{CaseResult, Sweep, TARGET_HIT_RATE};
use crate::index::Index;

/// How a case moved against the baseline.
fn change(now: &CaseResult, before: &CaseResult) -> Option<(&'static str, Color32)> {
    match (before.passed(), now.passed()) {
        (false, true) => Some(("fixed", GOOD)),
        (true, false) => Some(("broke", BAD)),
        _ if now.rank != before.rank && now.rank > 0 && before.rank > 0 => {
            if now.rank < before.rank { Some(("higher", GOOD)) } else { Some(("lower", WARN)) }
        }
        _ => None,
    }
}

impl InspectorApp {
    pub(super) fn evals_tab(&mut self, ui: &mut egui::Ui, index: &Index) {
        // Embed the eval questions once, without being asked.
        let missing = self.missing_eval_vectors();
        if index.has_vectors() && !missing.is_empty() && !self.eval_embed_tried && self.pending.is_empty() {
            self.eval_embed_tried = true;
            self.actions.push(Action::EmbedEvalQuestions);
        }

        egui::Panel::right("eval_side").resizable(true).default_size(400.0).min_size(300.0).show(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| self.eval_side(ui));
        });
        egui::CentralPanel::default().show(ui, |ui| {
            if self.cases.is_empty() {
                ui.add_space(20.0);
                ui.label(RichText::new("No eval questions.").color(WARN));
                ui.label(self.cases_error.clone().unwrap_or_else(|| "The project has no eval/questions.jsonl.".into()));
                return;
            }
            let Some((_, summary)) = &self.eval else { return };

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let base = self.baseline.as_ref().map(|b| &b.summary);
                let delta = |now: Option<f64>, before: Option<f64>| match (now, before) {
                    (Some(now), Some(before)) if (now - before).abs() > 1e-9 => format!("  ({:+.1})", (now - before) * 100.0),
                    _ => String::new(),
                };
                let hit_colour = if summary.hit_rate.unwrap_or(0.0) >= TARGET_HIT_RATE { GOOD } else { BAD };
                stat(
                    ui,
                    "Hit rate",
                    &format!("{}{}", percent(summary.hit_rate), delta(summary.hit_rate, base.and_then(|b| b.hit_rate))),
                    Some(hit_colour),
                    "Of the questions with an expected document: how often one of them was among the passages handed to the model. docqa's target is 90%.",
                );
                stat(
                    ui,
                    "MRR",
                    &format!("{}{}", summary.mrr.map_or("–".into(), |m| format!("{m:.3}")), delta(summary.mrr, base.and_then(|b| b.mrr)).replace(")", " pts)")),
                    None,
                    "Mean reciprocal rank: 1 when the expected document is first, 0.5 when second, 0 when missed, averaged. It moves when a document climbs or drops, even if the hit rate doesn't.",
                );
                stat(ui, "Passed", &format!("{} / {}", summary.passed, summary.cases), None, "Cases with no failure of any kind.");
                stat(
                    ui,
                    "Restricted leaks",
                    &summary.restricted_leaks.to_string(),
                    Some(if summary.restricted_leaks == 0 { GOOD } else { BAD }),
                    "Cases where a document the user may not read was retrieved. Must be 0.",
                );
                stat(
                    ui,
                    "Superseded returned",
                    &summary.superseded_returned.to_string(),
                    Some(if summary.superseded_returned == 0 { GOOD } else { BAD }),
                    "Cases where an old revision came back. 0 unless superseded documents are included.",
                );
                let (text, colour) = if summary.targets_met { ("Targets met", GOOD) } else { ("Targets missed", BAD) };
                ui.label(RichText::new(text).color(colour).strong());
            });

            if summary.without_vector > 0 {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "{} question(s) have no embedding, so they were scored with keyword search only. These numbers are not the hybrid result.",
                            summary.without_vector
                        ))
                        .color(WARN),
                    );
                    if !index.has_vectors() {
                        ui.label(RichText::new("(The index has no vectors.)").weak());
                    } else if !self.pending.is_empty() {
                        ui.spinner();
                    } else if ui.button("Embed them now").clicked() {
                        self.actions.push(Action::EmbedEvalQuestions);
                    }
                });
                if let Some(error) = &self.embed_error {
                    ui.label(RichText::new(error).size(11.5).color(WARN));
                }
            }

            ui.horizontal(|ui| {
                match &self.baseline {
                    None => {
                        ui.label(RichText::new("No baseline pinned.").weak());
                    }
                    Some(baseline) => {
                        ui.label(RichText::new("Baseline:").strong());
                        ui.label(RichText::new(baseline.params.describe()).weak());
                    }
                }
                ui.checkbox(&mut self.only_problems, "Only failures and changes");
            });
            ui.separator();
            self.case_table(ui, index);
        });
    }

    fn case_table(&mut self, ui: &mut egui::Ui, index: &Index) {
        let Some((results, _)) = &self.eval else { return };
        let before = self.baseline.as_ref().map(|b| &b.results);
        let rows: Vec<usize> = (0..results.len())
            .filter(|&i| {
                let moved = before.and_then(|b| b.get(i)).and_then(|b| change(&results[i], b)).is_some();
                !self.only_problems || !results[i].passed() || moved
            })
            .collect();
        if rows.is_empty() {
            ui.label(RichText::new("Nothing failed and nothing changed.").color(GOOD));
            return;
        }
        let row_height = ui.text_style_height(&egui::TextStyle::Body) + 6.0;
        let mut open: Option<usize> = None;
        let selectable = super::rows_take_the_pointer(ui);
        TableBuilder::new(ui)
            .id_salt("eval_cases")
            .striped(true)
            .sense(egui::Sense::click())
            .column(Column::initial(180.0).at_least(120.0).clip(true).resizable(true))
            .column(Column::initial(170.0).at_least(90.0).clip(true).resizable(true))
            .column(Column::exact(54.0))
            .column(Column::exact(62.0))
            .column(Column::exact(52.0))
            .column(Column::exact(50.0))
            .column(Column::exact(66.0))
            .column(Column::exact(62.0))
            .column(Column::remainder().at_least(80.0).clip(true))
            .header(22.0, |mut header| {
                let titles = [
                    ("Case", "Click a row to open the question in the Query tab."),
                    ("Result", ""),
                    ("Change", "Against the pinned baseline."),
                    ("Keyword", "Best rank of the expected document's passages in the full keyword ranking."),
                    ("Vector", "Best rank in the full vector ranking."),
                    ("Fused", "Position after fusion, before the cut and the per-document cap."),
                    ("Doc rank", "Where the expected document sits among the documents handed to the model. This is what the eval scores."),
                    ("User", ""),
                    ("Tags", ""),
                ];
                for (title, hover) in titles {
                    header.col(|ui| {
                        let label = ui.strong(title);
                        if !hover.is_empty() {
                            label.on_hover_text(hover);
                        }
                    });
                }
            })
            .body(|body| {
                body.rows(row_height, rows.len(), |mut row| {
                    let i = rows[row.index()];
                    let (result, case) = (&results[i], &self.cases[i]);
                    let unscored = !result.scored;
                    row.col(|ui| {
                        ui.label(&case.id).on_hover_text(&case.question);
                    });
                    row.col(|ui| {
                        if result.passed() {
                            let pass = ui.label(RichText::new(if unscored { "pass (no leak)" } else { "pass" }).color(GOOD));
                            if unscored {
                                pass.on_hover_text("This case expects no document. It passes when nothing restricted or superseded comes back.");
                            }
                        } else {
                            ui.label(RichText::new(result.failures.join("; ")).color(BAD));
                        }
                    });
                    row.col(|ui| {
                        if let Some((text, colour)) = before.and_then(|b| b.get(i)).and_then(|b| change(result, b)) {
                            ui.label(RichText::new(text).color(colour));
                        }
                    });
                    let cell = |text: String, colour: Color32| if unscored { RichText::new("").weak() } else { RichText::new(text).color(colour) };
                    row.col(|ui| {
                        ui.label(cell(rank_text(result.keyword_rank), KEYWORD));
                    });
                    row.col(|ui| {
                        ui.label(cell(rank_text(result.vector_rank), VECTOR));
                    });
                    row.col(|ui| {
                        ui.label(cell(rank_text(result.fused_rank), ui.visuals().text_color()));
                    });
                    row.col(|ui| {
                        let rank = (result.rank > 0).then_some(result.rank);
                        ui.label(cell(rank_text(rank), if rank.is_some() { GOOD } else { BAD }));
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(&case.user).weak());
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(case.tags.join(", ")).size(11.5).weak());
                    });
                    if row.response().clicked() {
                        open = Some(i);
                    }
                });
            });
        super::text_selection_back(ui, selectable);
        let _ = index;
        if let Some(i) = open {
            let case = &self.cases[i];
            self.actions.push(Action::Ask { question: case.question.clone(), user: case.user.clone() });
            self.actions.push(Action::Show(Tab::Query));
        }
    }

    fn eval_side(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.label(RichText::new("Compare").strong());
        ui.label(
            RichText::new("Pin the current result, change settings on the left, and see which cases move.").size(11.5).weak(),
        );
        ui.horizontal(|ui| {
            if ui.button("Pin as baseline").clicked() {
                if let Some((results, summary)) = &self.eval {
                    self.baseline = Some(Baseline { params: self.params.clone(), results: results.clone(), summary: summary.clone() });
                }
            }
            if self.baseline.is_some() {
                if ui.button("Back to baseline settings").clicked() {
                    self.params = self.baseline.as_ref().map(|b| b.params.clone()).unwrap_or_default();
                    self.computed_for = None;
                }
                if ui.button("Clear").clicked() {
                    self.baseline = None;
                }
            }
        });
        if let (Some(baseline), Some((results, _))) = (&self.baseline, &self.eval) {
            let moved = |name: &str| results.iter().zip(&baseline.results).filter(|(now, before)| change(now, before).is_some_and(|(text, _)| text == name)).count();
            ui.label(format!("{} fixed, {} broke, {} ranked higher, {} lower", moved("fixed"), moved("broke"), moved("higher"), moved("lower")));
        }

        ui.add_space(8.0);
        ui.separator();
        ui.label(RichText::new("Sweep one setting").strong());
        ui.label(RichText::new("Everything else stays as set on the left. The vertical line is the current value.").size(11.5).weak());
        let before = self.sweep_which;
        egui::ComboBox::from_id_salt("sweep_which").selected_text(self.sweep_which.label()).width(260.0).show_ui(ui, |ui| {
            for which in Sweep::ALL {
                ui.selectable_value(&mut self.sweep_which, which, which.label());
            }
        });
        if self.sweep_which != before {
            self.computed_for = None;
        }
        if !self.sweep.is_empty() {
            let hit: Vec<[f64; 2]> = self.sweep.iter().map(|p| [p.value, p.hit_rate * 100.0]).collect();
            let mrr: Vec<[f64; 2]> = self.sweep.iter().map(|p| [p.value, p.mrr * 100.0]).collect();
            let current = self.sweep_which.current(&self.params);
            Plot::new("sweep")
                .height(230.0)
                .include_y(0.0)
                .include_y(100.0)
                .allow_drag(false)
                .allow_zoom(false)
                .allow_scroll(false)
                .allow_boxed_zoom(false)
                .legend(Legend::default().position(egui_plot::Corner::RightBottom))
                .show(ui, |plot| {
                    plot.hline(HLine::new("target 90%", TARGET_HIT_RATE * 100.0).color(Color32::GRAY).width(1.0));
                    plot.vline(VLine::new("current", current).color(WARN).width(1.0));
                    plot.line(Line::new("Hit rate %", hit).color(GOOD).width(2.0));
                    plot.line(Line::new("MRR × 100", mrr).color(ACCENT).width(2.0));
                });
            // Where the hit rate is highest, and whether the current value is there.
            let best = self.sweep.iter().map(|p| p.hit_rate).fold(0.0, f64::max);
            let at: Vec<String> = self.sweep.iter().filter(|p| (p.hit_rate - best).abs() < 1e-9).map(|p| format!("{}", p.value)).collect();
            let range = if at.len() > 6 { format!("{} … {} ({} values)", at[0], at[at.len() - 1], at.len()) } else { at.join(", ") };
            ui.label(RichText::new(format!("Best hit rate {:.1}% at: {range}", best * 100.0)).size(11.5));
            ui.label(
                RichText::new(format!(
                    "{} questions is a small set: one question is {:.1} points of hit rate. Treat a single-step difference as noise.",
                    self.cases.iter().filter(|c| !c.sources.is_empty()).count(),
                    100.0 / self.cases.iter().filter(|c| !c.sources.is_empty()).count().max(1) as f64
                ))
                .size(11.5)
                .weak(),
            );
        }

        ui.add_space(8.0);
        ui.separator();
        ui.label(RichText::new("By tag").strong());
        if let Some((_, summary)) = &self.eval {
            let base = self.baseline.as_ref().map(|b| &b.summary.by_tag);
            egui::Grid::new("by_tag").num_columns(3).spacing([14.0, 2.0]).show(ui, |ui| {
                for (tag, (passed, total)) in &summary.by_tag {
                    ui.label(tag);
                    ui.label(RichText::new(format!("{passed}/{total}")).color(if passed == total { GOOD } else { BAD }));
                    match base.and_then(|b| b.get(tag)) {
                        Some((before, _)) if before != passed => {
                            let diff = *passed as i64 - *before as i64;
                            ui.label(RichText::new(format!("{diff:+}")).color(if diff > 0 { GOOD } else { BAD }));
                        }
                        _ => {
                            ui.label("");
                        }
                    }
                    ui.end_row();
                }
            });
        }
    }
}
