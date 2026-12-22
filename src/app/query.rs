//! The Query tab: one question taken apart. Three ranked lists side by side
//! (keyword, vector, after fusion) and, for the selected passage, where its
//! score came from.

use eframe::egui::{self, Color32, RichText};
use egui_extras::{Column, TableBuilder};

use super::{ACCENT, Action, BAD, GOOD, InspectorApp, KEYWORD, VECTOR, WARN, passage_name, rank_text};
use crate::bm25::Bm25;
use crate::evals::{self, CaseResult};
use crate::index::{Index, Project};
use crate::retrieve::{Method, Mode, Params, Retrieval, Status};

/// How many rows of a full ranking are listed.
const LIST_LIMIT: usize = 80;

/// Says in a sentence why the expected document was or was not retrieved.
pub fn diagnose(result: &CaseResult, found: &Retrieval, index: &Index, sources: &[String], params: &Params) -> (String, Color32) {
    if !result.scored {
        return ("This eval case expects no particular document.".into(), Color32::GRAY);
    }
    if result.rank > 0 {
        return (format!("Retrieved: the expected document is number {} of those handed to the model.", result.rank), GOOD);
    }
    let expected = |chunk: usize| sources.contains(&index.chunks[chunk].doc_id);
    let capped = found.fused.iter().any(|f| expected(f.chunk) && f.status == Status::PerDocCap);
    let text = match (result.keyword_rank, result.vector_rank, result.fused_rank) {
        (None, None, _) if found.mode_used == Some(Mode::Keyword) => {
            "Missed: no word of the question is in the expected document, and vector search did not run.".to_string()
        }
        (None, None, _) => "Missed: neither search method found the expected document at all.".to_string(),
        (_, _, Some(_)) if capped => format!(
            "Missed: its passage ranked high enough after fusion, but the document already had its {} passages.",
            params.max_per_doc
        ),
        (keyword, vector, Some(fused)) => {
            let mut text = format!(
                "Missed: fusion put its best passage at #{fused}, below the top {}. Keyword had it at {}, vector at {}.",
                params.top_k,
                rank_text(keyword),
                rank_text(vector)
            );
            let one_sided = matches!((keyword, vector), (None, Some(v)) if v <= 3) || matches!((keyword, vector), (Some(k), None) if k <= 3);
            if one_sided && params.method == Method::Rrf {
                text.push_str(
                    " One method ranks it near the top and the other never lists it; rank fusion rewards passages on \
                     both lists. Try fewer candidates, a score floor, or score blending.",
                );
            }
            text
        }
        (keyword, vector, None) => format!(
            "Missed: it was outside the {} candidates of both methods (keyword {}, vector {} in the full rankings).",
            params.candidates,
            rank_text(keyword),
            rank_text(vector)
        ),
    };
    (text, BAD)
}

impl InspectorApp {
    pub(super) fn query_tab(&mut self, ui: &mut egui::Ui, index: &Index, project: &Project) {
        egui::Panel::bottom("passage_detail").resizable(true).default_size(270.0).min_size(120.0).show(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| self.passage_detail(ui, index));
        });
        egui::CentralPanel::default().show(ui, |ui| {
            self.question_row(ui, project);
            let Some(asked) = self.asked.clone() else {
                ui.add_space(20.0);
                ui.label("Type a question and press Enter, or pick one of the project's eval questions.");
                ui.label(
                    RichText::new(
                        "You will see what keyword search and vector search each ranked, how the two lists were fused, \
                         and which passages would be handed to the model.",
                    )
                    .weak(),
                );
                return;
            };
            self.query_words(ui, index, &asked.question);
            self.status_line(ui, index, project);
            ui.separator();
            self.ranked_lists(ui, index);
        });
    }

    fn question_row(&mut self, ui: &mut egui::Ui, project: &Project) {
        let mut go = false;
        ui.horizontal(|ui| {
            let width = (ui.available_width() - 470.0).max(220.0);
            let edit = ui.add(
                egui::TextEdit::singleline(&mut self.question).desired_width(width).hint_text("Ask the documents a question"),
            );
            go |= edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            egui::ComboBox::from_id_salt("user")
                .selected_text(format!("as {}", self.user))
                .show_ui(ui, |ui| {
                    for name in project.user_names() {
                        let groups = project.groups_of(&name).join(", ");
                        if ui.selectable_value(&mut self.user, name.clone(), format!("{name}  ({groups})")).clicked() {
                            go = true;
                        }
                    }
                })
                .response
                .on_hover_text("Who is asking. Documents restricted to other groups are removed before any search.");
            go |= ui.button("Search").clicked();

            let mut pick = None;
            egui::ComboBox::from_id_salt("eval_questions").selected_text("Eval questions").width(120.0).show_ui(ui, |ui| {
                ui.set_min_width(560.0);
                if self.cases.is_empty() {
                    ui.label(RichText::new(self.cases_error.clone().unwrap_or_else(|| "No eval questions found.".into())).weak());
                }
                for case in &self.cases {
                    let label = format!("{}  ·  {}", case.id, case.question);
                    if ui.selectable_label(false, label).clicked() {
                        pick = Some((case.question.clone(), case.user.clone()));
                    }
                }
            });
            egui::ComboBox::from_id_salt("recent_questions").selected_text("Recent").width(70.0).show_ui(ui, |ui| {
                ui.set_min_width(560.0);
                if self.recent.is_empty() {
                    ui.label(RichText::new("No questions found in the Runboard traces (~/.runboard/runs).").weak());
                }
                for asked in &self.recent {
                    if ui.selectable_label(false, format!("[{}]  {}", asked.user, asked.question)).clicked() {
                        pick = Some((asked.question.clone(), asked.user.clone()));
                    }
                }
            })
            .response
            .on_hover_text("Questions asked of this project recently, from its Runboard traces.");
            if let Some((question, user)) = pick {
                self.actions.push(Action::Ask { question, user });
            }
        });
        if go {
            self.actions.push(Action::Ask { question: self.question.clone(), user: self.user.clone() });
        }
    }

    /// The words keyword search will look for, and how many passages hold each.
    fn query_words(&self, ui: &mut egui::Ui, index: &Index, question: &str) {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Keyword search looks for:").weak()).on_hover_text(
                "The question after docqa's tokenizer: lowercased, common words dropped, plural s removed. \
                 The number is how many passages in the whole index contain the word. \
                 A word in no passage can only be matched by meaning, which is vector search's job.",
            );
            let terms = Bm25::query_terms(question);
            if terms.is_empty() {
                ui.label(RichText::new("nothing: every word is a common word").color(WARN));
            }
            for term in terms {
                let df = index.bm25.df(&term);
                let text = RichText::new(format!("{term} ({df})")).monospace();
                ui.label(if df == 0 { text.color(BAD) } else { text });
            }
        });
    }

    fn status_line(&self, ui: &mut egui::Ui, index: &Index, project: &Project) {
        let (Some(found), Some(asked)) = (&self.result, &self.asked) else { return };
        ui.horizontal_wrapped(|ui| {
            if found.fell_back_to_keyword {
                let why = if !index.has_vectors() {
                    "the index has no vectors".to_string()
                } else if self.pending.contains(&asked.question) {
                    "waiting for the question's embedding".to_string()
                } else {
                    "the question has no embedding (is the embedding server running?)".to_string()
                };
                ui.label(RichText::new(format!("Keyword search only: {why}.")).color(WARN));
            }
            if !found.hidden_docs.is_empty() {
                ui.label(RichText::new(format!("{} document(s) hidden from {}", found.hidden_docs.len(), asked.user)).color(ACCENT))
                    .on_hover_text(found.hidden_docs.iter().cloned().collect::<Vec<_>>().join("\n"));
            }
            if !found.superseded_docs.is_empty() {
                ui.label(RichText::new(format!("{} superseded document(s) left out", found.superseded_docs.len())).weak())
                    .on_hover_text(found.superseded_docs.iter().cloned().collect::<Vec<_>>().join("\n"));
            }
        });
        if let Some(case) = self.current_case() {
            let vector = self.cache.get(&asked.question).map(Vec::as_slice);
            let scored = evals::run_case(index, project, case, vector, &self.params);
            let (text, colour) = diagnose(&scored, found, index, &case.sources, &self.params);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("Eval case {}", case.id)).strong());
                if !case.sources.is_empty() {
                    ui.label(RichText::new(format!("expects ★ {}", case.sources.join("  or  "))).weak());
                }
                if case.abstain {
                    ui.label(RichText::new("(the right answer is \"not in the documents\")").weak());
                }
            });
            ui.label(RichText::new(text).color(colour));
            for failure in scored.failures.iter().filter(|f| f.as_str() != evals::MISS) {
                ui.label(RichText::new(format!("Also: {failure}")).color(BAD));
            }
        }
    }

    fn ranked_lists(&mut self, ui: &mut egui::Ui, index: &Index) {
        let Some(found) = &self.result else { return };
        let selected = self.selected;
        let expected: Vec<bool> = (0..index.chunks.len()).map(|chunk| self.is_expected(index, chunk)).collect();
        let row_height = ui.text_style_height(&egui::TextStyle::Body) + 5.0;
        let list_height = (ui.available_height() - 52.0).max(120.0);
        let mut clicked: Option<usize> = None;

        // One list of (chunk, score) with a line where the candidates end.
        let list = |ui: &mut egui::Ui, salt: &str, rows: &[(usize, f64)], used: usize, decimals: usize| -> Option<usize> {
            let mut picked = None;
            let selectable = super::rows_take_the_pointer(ui);
            TableBuilder::new(ui)
                .id_salt(salt)
                .striped(true)
                .sense(egui::Sense::click())
                .column(Column::exact(30.0))
                .column(Column::exact(52.0))
                .column(Column::remainder().clip(true))
                .min_scrolled_height(list_height)
                .max_scroll_height(list_height)
                .body(|body| {
                    body.rows(row_height, rows.len().min(LIST_LIMIT), |mut row| {
                        let position = row.index();
                        let (chunk, score) = rows[position];
                        let in_fusion = position < used;
                        row.set_selected(selected == Some(chunk));
                        let paint = |text: String| {
                            let text = RichText::new(text);
                            if in_fusion { text } else { text.weak() }
                        };
                        row.col(|ui| {
                            ui.label(paint(format!("{}", position + 1)));
                        });
                        row.col(|ui| {
                            ui.label(paint(format!("{score:.decimals$}")).monospace());
                        });
                        row.col(|ui| {
                            let star = if expected[chunk] { "★ " } else { "" };
                            let name = paint(format!("{star}{}", passage_name(index, chunk)));
                            ui.label(if expected[chunk] { name.color(GOOD) } else { name });
                        });
                        if row.response().clicked() {
                            picked = Some(chunk);
                        }
                    });
                });
            super::text_selection_back(ui, selectable);
            picked
        };

        ui.columns(3, |columns| {
            let ui = &mut columns[0];
            ui.label(RichText::new("Keyword (BM25)").strong().color(KEYWORD));
            ui.label(RichText::new(format!("{} matched · top {} go to fusion", found.keyword_all.len(), found.keyword_used)).size(11.5).weak())
                .on_hover_text("Passages sharing words with the question, scored by BM25: rare words count for more. Greyed rows are past the candidate cut or under the keyword floor.");
            if found.mode_used == Some(Mode::Vector) {
                ui.label(RichText::new("Not used in vector-only mode.").weak());
            } else if found.keyword_all.is_empty() {
                ui.label(RichText::new("No passage shares a word with the question.").color(WARN));
            } else {
                clicked = clicked.or(list(ui, "keyword_list", &found.keyword_all, found.keyword_used, 2));
            }

            let ui = &mut columns[1];
            ui.label(RichText::new("Vector (cosine)").strong().color(VECTOR));
            ui.label(RichText::new(format!("{} scored · top {} go to fusion", found.vector_all.len(), found.vector_used)).size(11.5).weak())
                .on_hover_text("Passages closest in meaning to the question: cosine similarity of the embeddings, 1 = identical direction. Look at the gap between first and second: a wide gap is a confident match.");
            if found.vector_all.is_empty() {
                let why = if found.mode_used == Some(Mode::Keyword) && self.params.mode == Mode::Keyword {
                    "Not used in keyword-only mode."
                } else {
                    "Not available for this question."
                };
                ui.label(RichText::new(why).weak());
            } else {
                clicked = clicked.or(list(ui, "vector_list", &found.vector_all, found.vector_used, 3));
            }

            let ui = &mut columns[2];
            ui.label(RichText::new("After fusion").strong());
            let chosen = found.chosen.len();
            ui.label(RichText::new(format!("{} fused · {} handed to the model", found.fused.len(), chosen)).size(11.5).weak())
                .on_hover_text("Both lists merged. K and V are the passage's rank on each list (– = not on it). ✔ = handed to the model.");
            let selectable = super::rows_take_the_pointer(ui);
            TableBuilder::new(ui)
                .id_salt("fused_list")
                .striped(true)
                .sense(egui::Sense::click())
                .column(Column::exact(22.0))
                .column(Column::exact(26.0))
                .column(Column::exact(54.0))
                .column(Column::exact(30.0))
                .column(Column::exact(30.0))
                .column(Column::remainder().clip(true))
                .min_scrolled_height(list_height)
                .max_scroll_height(list_height)
                .body(|body| {
                    body.rows(row_height, found.fused.len().min(LIST_LIMIT), |mut row| {
                        let position = row.index();
                        let hit = &found.fused[position];
                        let kept = matches!(hit.status, Status::Selected | Status::Amendment(_));
                        row.set_selected(selected == Some(hit.chunk));
                        let paint = |text: String| {
                            let text = RichText::new(text);
                            if kept { text } else { text.weak() }
                        };
                        row.col(|ui| {
                            match &hit.status {
                                Status::Selected => ui.label(RichText::new("✔").color(GOOD)).on_hover_text("Handed to the model."),
                                Status::Amendment(note) => ui
                                    .label(RichText::new("＋").color(ACCENT))
                                    .on_hover_text(format!("Added because it {note}. The model sees the change beside what it changes.")),
                                Status::PerDocCap => ui
                                    .label(RichText::new("⊘").color(WARN))
                                    .on_hover_text("Ranked high enough, but its document already had its share of passages."),
                                Status::BelowCut => ui.label(""),
                            };
                        });
                        row.col(|ui| {
                            ui.label(paint(format!("{}", position + 1)));
                        });
                        row.col(|ui| {
                            ui.label(paint(format!("{:.4}", hit.score)).monospace());
                        });
                        let rank = |r: usize| if r == 0 { "–".to_string() } else { r.to_string() };
                        row.col(|ui| {
                            ui.label(paint(rank(hit.keyword_rank)).color(KEYWORD));
                        });
                        row.col(|ui| {
                            ui.label(paint(rank(hit.vector_rank)).color(VECTOR));
                        });
                        row.col(|ui| {
                            let star = if expected[hit.chunk] { "★ " } else { "" };
                            let name = paint(format!("{star}{}", passage_name(index, hit.chunk)));
                            ui.label(if expected[hit.chunk] { name.color(GOOD) } else { name });
                        });
                        if row.response().clicked() {
                            clicked = Some(hit.chunk);
                        }
                    });
                });
            super::text_selection_back(ui, selectable);
        });
        if let Some(chunk) = clicked {
            self.actions.push(Action::Select(chunk));
        }
    }

    /// Everything about the selected passage: its text, and where each of
    /// its scores for the question on screen came from.
    pub(super) fn passage_detail(&mut self, ui: &mut egui::Ui, index: &Index) {
        let Some(chunk) = self.selected.filter(|&c| c < index.chunks.len()) else {
            ui.add_space(8.0);
            ui.label(RichText::new("Click a passage in any list to see its text and where its score came from.").weak());
            return;
        };
        let c = &index.chunks[chunk];
        let doc = index.doc_of(chunk);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("●").color(Self::doc_colour(index, &doc.id)));
            if ui.link(RichText::new(&doc.id).strong()).on_hover_text("Show this document in the Chunks tab.").clicked() {
                self.actions.push(Action::ShowDocument(doc.id.clone()));
            }
            if !c.section.is_empty() {
                ui.label(format!("§ {}", c.section));
            }
            if c.page > 0 {
                ui.label(RichText::new(format!("page {}", c.page)).weak());
            }
            let (nth, of) = index.place_in_doc(chunk);
            ui.label(RichText::new(format!("passage {nth} of {of} · {} words", c.words())).weak());
            ui.label(RichText::new(doc.label()).weak());
            if !doc.superseded_by.is_empty() {
                ui.label(RichText::new("superseded").color(WARN)).on_hover_text(format!("Replaced by {}", doc.superseded_by));
            }
            if !doc.groups.is_empty() {
                ui.label(RichText::new(format!("restricted to {}", doc.groups.join(", "))).color(ACCENT));
            }
            if c.quoted {
                ui.label(RichText::new("quoted email history").color(WARN));
            }
            if self.is_expected(index, chunk) {
                ui.label(RichText::new("★ expected by the eval case").color(GOOD));
            }
        });
        ui.add_space(2.0);
        ui.add(egui::Label::new(&c.text).wrap().selectable(true));
        ui.add_space(6.0);

        let (Some(found), Some(asked)) = (&self.result, &self.asked) else { return };
        let mut jump: Option<usize> = None;
        ui.columns(4, |columns| {
            // --- keyword -----------------------------------------------------
            let ui = &mut columns[0];
            ui.label(RichText::new("Keyword").strong().color(KEYWORD));
            let parts = index.bm25.explain(&asked.question, chunk);
            match found.keyword_rank_of(chunk) {
                Some(rank) => {
                    let score: f64 = parts.iter().map(|p| p.score).sum();
                    ui.label(format!("Rank #{rank}, score {score:.2}"));
                }
                None if found.mode_used == Some(Mode::Vector) => {
                    ui.label(RichText::new("Keyword search not used.").weak());
                }
                None if parts.is_empty() => {
                    ui.label(RichText::new("No word of the question is in this passage.").color(WARN));
                }
                None => {
                    ui.label(RichText::new("Not ranked (hidden or superseded).").weak());
                }
            }
            if !parts.is_empty() {
                egui::Grid::new("keyword_terms").num_columns(4).spacing([10.0, 2.0]).show(ui, |ui| {
                    for title in ["word", "here", "in", "points"] {
                        ui.label(RichText::new(title).size(11.5).weak());
                    }
                    ui.end_row();
                    for part in &parts {
                        ui.label(RichText::new(&part.term).monospace());
                        ui.label(format!("×{}", part.tf));
                        ui.label(format!("{} passages", part.df)).on_hover_text(format!("Rarity weight (idf) {:.2}", part.idf));
                        ui.label(format!("{:.2}", part.score));
                        ui.end_row();
                    }
                });
            }
            let absent: Vec<String> =
                Bm25::query_terms(&asked.question).into_iter().filter(|t| !parts.iter().any(|p| &p.term == t)).collect();
            if !absent.is_empty() {
                ui.label(RichText::new(format!("Not in this passage: {}", absent.join(", "))).size(11.5).weak());
            }

            // --- vector ------------------------------------------------------
            let ui = &mut columns[1];
            ui.label(RichText::new("Vector").strong().color(VECTOR));
            match found.vector_rank_of(chunk) {
                Some(rank) => {
                    let score = found.vector_all[rank - 1].1;
                    let best = found.vector_all[0].1;
                    ui.label(format!("Rank #{rank}, similarity {score:.3}"));
                    if rank == 1 {
                        if let Some((_, second)) = found.vector_all.get(1) {
                            ui.label(RichText::new(format!("Ahead of #2 by {:.3}", score - second)).weak()).on_hover_text(
                                "The gap to the runner-up. Rank fusion does not see it: first by 0.1 and first by 0.001 earn the same.",
                            );
                        }
                    } else {
                        ui.label(RichText::new(format!("Behind #1 by {:.3}", best - score)).weak());
                    }
                }
                None => {
                    ui.label(RichText::new("No vector score for this question.").weak());
                }
            }

            // --- fusion ------------------------------------------------------
            let ui = &mut columns[2];
            ui.label(RichText::new("Fusion").strong());
            match found.fused_position(chunk) {
                Some(position) => {
                    let hit = &found.fused[position];
                    ui.label(format!("Position #{} of {}, score {:.4}", position + 1, found.fused.len(), hit.score));
                    let part = |weight: f64, rank: usize, value: f64, name: &str| -> String {
                        if rank == 0 {
                            return format!("{name}: not on the list → 0");
                        }
                        match self.params.method {
                            Method::Rrf if weight == 1.0 => format!("{name}: 1 / ({} + {rank}) = {value:.4}", self.params.rrf_k),
                            Method::Rrf => format!("{name}: {weight} / ({} + {rank}) = {value:.4}", self.params.rrf_k),
                            Method::ScoreBlend => format!("{name}: {weight} × rescaled score = {value:.4}"),
                        }
                    };
                    ui.label(RichText::new(part(self.params.keyword_weight, hit.keyword_rank, hit.keyword_part, "keyword")).monospace().size(11.5));
                    ui.label(RichText::new(part(self.params.vector_weight, hit.vector_rank, hit.vector_part, "vector")).monospace().size(11.5));
                    let (text, colour) = match &hit.status {
                        Status::Selected => ("Handed to the model.".to_string(), GOOD),
                        Status::Amendment(note) => (format!("Added because it {note}."), ACCENT),
                        Status::PerDocCap => (format!("Dropped: its document already had {} passages.", self.params.max_per_doc), WARN),
                        Status::BelowCut => (format!("Below the top {}.", self.params.top_k), Color32::GRAY),
                    };
                    ui.label(RichText::new(text).color(colour));
                }
                None => {
                    ui.label(RichText::new("Not among the candidates of either method, so fusion never saw it.").weak());
                }
            }

            // --- neighbours --------------------------------------------------
            let ui = &mut columns[3];
            ui.label(RichText::new("Closest passages").strong()).on_hover_text(
                "The passages whose embeddings are nearest this one, whatever the question. \
                 Near-duplicates and old revisions show up here.",
            );
            let near = index.neighbours(chunk, 5);
            if near.is_empty() {
                ui.label(RichText::new("The index has no vectors.").weak());
            }
            for (other, similarity) in near {
                let text = format!("{similarity:.3}  {}", passage_name(index, other));
                if ui.add(egui::Label::new(RichText::new(text).size(11.5)).truncate().sense(egui::Sense::click())).clicked() {
                    jump = Some(other);
                }
            }
        });
        if let Some(chunk) = jump {
            self.actions.push(Action::Select(chunk));
        }
    }
}
