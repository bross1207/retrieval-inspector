//! The window: shared state, the top bar, the settings panel, and the
//! background work. Each tab's drawing is in its own file.

mod chunks;
mod evals;
mod map;
mod query;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};

use eframe::egui::{self, Color32, RichText};

use crate::embed::{self, Cache, Endpoint};
use crate::evals::{Case, CaseResult, Summary, Sweep, SweepPoint};
use crate::index::{Index, Project};
use crate::pca::Projection;
use crate::recent::{self, Asked};
use crate::retrieve::{self, Method, Mode, Params, Retrieval};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub const GOOD: Color32 = Color32::from_rgb(64, 168, 96);
pub const BAD: Color32 = Color32::from_rgb(220, 80, 72);
pub const WARN: Color32 = Color32::from_rgb(214, 148, 40);
pub const ACCENT: Color32 = Color32::from_rgb(86, 148, 232);
pub const KEYWORD: Color32 = Color32::from_rgb(196, 132, 60);
pub const VECTOR: Color32 = Color32::from_rgb(124, 110, 220);

/// One colour per document on the map and in lists.
const PALETTE: [Color32; 12] = [
    Color32::from_rgb(86, 148, 232),
    Color32::from_rgb(232, 126, 62),
    Color32::from_rgb(74, 176, 110),
    Color32::from_rgb(214, 84, 96),
    Color32::from_rgb(150, 118, 220),
    Color32::from_rgb(160, 116, 84),
    Color32::from_rgb(226, 132, 196),
    Color32::from_rgb(128, 136, 146),
    Color32::from_rgb(196, 182, 52),
    Color32::from_rgb(60, 184, 200),
    Color32::from_rgb(244, 172, 92),
    Color32::from_rgb(110, 200, 160),
];

/// Where to start. Everything is optional.
#[derive(Clone, Debug, Default)]
pub struct Config {
    /// The docqa project folder to open.
    pub project: Option<PathBuf>,
    /// Where question embeddings and the last-opened project are kept.
    /// None keeps them in memory only (used by the tests).
    pub data_dir: Option<PathBuf>,
    /// A question to ask as soon as the project is open: (question, user).
    pub question: Option<(String, String)>,
    /// The tab to start on.
    pub tab: Option<Tab>,
    /// The id of a passage to select at the start.
    pub passage: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Query,
    Map,
    Chunks,
    Evals,
}

impl Tab {
    pub fn from_name(name: &str) -> Option<Tab> {
        match name.to_lowercase().as_str() {
            "query" => Some(Tab::Query),
            "map" => Some(Tab::Map),
            "chunks" => Some(Tab::Chunks),
            "evals" | "eval" => Some(Tab::Evals),
            _ => None,
        }
    }
}

/// Results coming back from background threads.
enum Msg {
    Embedded { texts: Vec<String>, endpoint: Endpoint, result: Result<Vec<Vec<f64>>, String> },
}

/// Things a tab asks for while drawing, carried out after the frame's drawing.
enum Action {
    Select(usize),
    Ask { question: String, user: String },
    Show(Tab),
    ShowDocument(String),
    EmbedEvalQuestions,
}

/// An eval run kept for comparison.
pub struct Baseline {
    pub params: Params,
    pub results: Vec<CaseResult>,
    pub summary: Summary,
}

pub struct InspectorApp {
    config: Config,
    project: Option<Project>,
    index: Option<Index>,
    load_error: Option<String>,
    cases: Vec<Case>,
    cases_error: Option<String>,
    endpoint: Endpoint,
    cache: Cache,
    projection: Option<Projection>,
    recent: Vec<Asked>,

    /// The retrieval settings every tab works with.
    params: Params,
    /// The settings `result`, `eval` and `sweep` were computed with.
    computed_for: Option<Params>,

    // Query
    question: String,
    user: String,
    asked: Option<Asked>,
    result: Option<Retrieval>,
    /// The chunk under inspection, shared by every tab.
    selected: Option<usize>,

    // Background embedding
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    wake: Arc<dyn Fn() + Send + Sync>,
    pending: Vec<String>,
    embed_error: Option<String>,
    eval_embed_tried: bool,

    // Evals
    eval: Option<(Vec<CaseResult>, Summary)>,
    baseline: Option<Baseline>,
    sweep_which: Sweep,
    sweep: Vec<SweepPoint>,
    only_problems: bool,

    // Chunks and map
    doc_selected: Option<String>,
    show_search_text: bool,
    show_tokens: bool,
    map_lines: bool,
    map_show_excluded: bool,

    pub tab: Tab,
    actions: Vec<Action>,
}

fn settings_file(data_dir: &Path) -> PathBuf {
    data_dir.join("settings.json")
}

/// The project to open: asked for explicitly, else the last one, else the
/// usual place if it exists.
fn starting_project(config: &Config) -> Option<PathBuf> {
    if let Some(path) = &config.project {
        return Some(path.clone());
    }
    let saved = config.data_dir.as_ref().and_then(|dir| {
        let text = std::fs::read_to_string(settings_file(dir)).ok()?;
        let value: serde_json::Value = serde_json::from_str(&text).ok()?;
        value["project"].as_str().map(PathBuf::from)
    });
    if let Some(path) = saved.filter(|p| p.is_dir()) {
        return Some(path);
    }
    let home = dirs::home_dir()?;
    ["AI_PROD/messy_docs_retrieval", "ai_prod/messy_docs_retrieval"].iter().map(|p| home.join(p)).find(|p| p.is_dir())
}

impl InspectorApp {
    pub fn new(ctx: &egui::Context, config: Config) -> Self {
        let ctx = ctx.clone();
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || ctx.request_repaint());
        let (tx, rx) = mpsc::channel();
        let endpoint = Endpoint { base_url: String::new(), api_key: String::new(), model: String::new(), query_prefix: String::new() };
        let mut app = InspectorApp {
            cache: Cache::open(None, &endpoint),
            endpoint,
            project: None,
            index: None,
            load_error: None,
            cases: Vec::new(),
            cases_error: None,
            projection: None,
            recent: Vec::new(),
            params: Params::default(),
            computed_for: None,
            question: String::new(),
            user: "tech".into(),
            asked: None,
            result: None,
            selected: None,
            tx,
            rx,
            wake,
            pending: Vec::new(),
            embed_error: None,
            eval_embed_tried: false,
            eval: None,
            baseline: None,
            sweep_which: Sweep::Candidates,
            sweep: Vec::new(),
            only_problems: false,
            doc_selected: None,
            show_search_text: false,
            show_tokens: false,
            map_lines: true,
            map_show_excluded: true,
            tab: Tab::Query,
            actions: Vec::new(),
            config: config.clone(),
        };
        match starting_project(&config) {
            Some(path) => app.open_project(&path),
            None => app.load_error = Some("No project open. Choose a docqa project folder with \"Open project…\".".into()),
        }
        if let Some((question, user)) = config.question.clone() {
            let user = if user.is_empty() { app.user.clone() } else { user };
            app.ask(question, user);
        }
        app.tab = config.tab.unwrap_or(Tab::Query);
        if let (Some(id), Some(index)) = (&config.passage, &app.index) {
            app.selected = index.chunks.iter().position(|c| &c.id == id);
        }
        app
    }

    /// Opens (or reloads) a project folder and everything that depends on it.
    pub fn open_project(&mut self, root: &Path) {
        let project = Project::open(root);
        self.index = None;
        self.projection = None;
        self.result = None;
        self.eval = None;
        self.baseline = None;
        self.sweep.clear();
        self.selected = None;
        self.doc_selected = None;
        self.computed_for = None;
        self.embed_error = None;
        self.eval_embed_tried = false;
        self.pending.clear();

        match Index::load(&project.index_path) {
            Ok(index) => {
                self.projection = Projection::fit(&index.vectors);
                self.load_error = None;
                self.index = Some(index);
            }
            Err(error) => self.load_error = Some(error),
        }
        match crate::evals::load_cases(&project.questions_path) {
            Ok(cases) => {
                self.cases = cases;
                self.cases_error = None;
            }
            Err(error) => {
                self.cases.clear();
                self.cases_error = Some(error);
            }
        }
        // Questions are embedded with the model the index was built with.
        let index_model = self.index.as_ref().map(Index::embed_model).unwrap_or_default();
        let model = if index_model.is_empty() { project.settings.embed_model.clone() } else { index_model };
        let query_prefix = if model == project.settings.embed_model {
            project.settings.query_prefix.clone()
        } else {
            crate::index::default_query_prefix(&model).to_string()
        };
        self.endpoint = Endpoint {
            base_url: project.settings.embed_base_url.clone(),
            api_key: project.settings.api_key.clone(),
            model,
            query_prefix,
        };
        self.cache = Cache::open(self.config.data_dir.clone(), &self.endpoint);
        self.params = Params {
            candidates: project.settings.candidates,
            top_k: project.settings.top_k,
            max_per_doc: project.settings.max_per_doc,
            ..Params::default()
        };
        if !project.users.contains_key(&self.user) {
            self.user = project.user_names().into_iter().next().unwrap_or_else(|| "tech".into());
        }
        self.recent = recent::runs_folder().map(|folder| recent::questions(&folder, 25)).unwrap_or_default();
        if let Some(dir) = &self.config.data_dir {
            let _ = std::fs::create_dir_all(dir);
            let _ = std::fs::write(settings_file(dir), serde_json::json!({ "project": root }).to_string());
        }
        self.project = Some(project);
        // Re-run the question on screen against the new index.
        if let Some(asked) = self.asked.clone() {
            self.ask(asked.question, asked.user);
        }
    }

    pub fn index(&self) -> Option<&Index> {
        self.index.as_ref()
    }

    pub fn result(&self) -> Option<&Retrieval> {
        self.result.as_ref()
    }

    pub fn eval_summary(&self) -> Option<&Summary> {
        self.eval.as_ref().map(|(_, summary)| summary)
    }

    pub fn params_mut(&mut self) -> &mut Params {
        &mut self.params
    }

    /// Puts a question's embedding in the cache (what the server would return).
    pub fn remember_vector(&mut self, question: &str, vector: Vec<f64>) {
        self.cache.insert(question.to_string(), vector);
        self.computed_for = None;
    }

    /// The passage picked in the tables and the map, if any.
    pub fn selected(&self) -> Option<usize> {
        self.selected
    }

    pub fn clear_selection(&mut self) {
        self.selected = None;
    }

    pub fn select(&mut self, chunk: usize) {
        self.selected = Some(chunk);
    }

    /// Makes a question the one under inspection and fetches its embedding if needed.
    pub fn ask(&mut self, question: String, user: String) {
        let question = question.trim().to_string();
        if question.is_empty() {
            return;
        }
        self.question = question.clone();
        self.user = user.clone();
        self.asked = Some(Asked { question: question.clone(), user });
        self.computed_for = None;
        let wants_vector = self.index.as_ref().is_some_and(Index::has_vectors);
        if wants_vector && self.cache.get(&question).is_none() {
            self.fetch(vec![question]);
        }
    }

    /// Embeds questions on a background thread.
    fn fetch(&mut self, texts: Vec<String>) {
        let texts: Vec<String> = texts.into_iter().filter(|t| !self.pending.contains(t)).collect();
        if texts.is_empty() {
            return;
        }
        self.embed_error = None;
        self.pending.extend(texts.iter().cloned());
        let (tx, wake, endpoint) = (self.tx.clone(), self.wake.clone(), self.endpoint.clone());
        std::thread::spawn(move || {
            let result = embed::fetch(&endpoint, &texts);
            let _ = tx.send(Msg::Embedded { texts, endpoint, result });
            wake();
        });
    }

    fn receive(&mut self) {
        while let Ok(Msg::Embedded { texts, endpoint, result }) = self.rx.try_recv() {
            self.pending.retain(|p| !texts.contains(p));
            if endpoint != self.endpoint {
                continue; // The project changed while this was in flight.
            }
            match result {
                Ok(vectors) => {
                    for (text, vector) in texts.into_iter().zip(vectors) {
                        self.cache.insert(text, vector);
                    }
                    self.cache.save();
                    self.computed_for = None;
                }
                Err(error) => self.embed_error = Some(error),
            }
        }
    }

    /// Eval questions that have no embedding yet.
    fn missing_eval_vectors(&self) -> Vec<String> {
        self.cases.iter().filter(|c| self.cache.get(&c.question).is_none()).map(|c| c.question.clone()).collect()
    }

    /// Brings `result`, `eval` and `sweep` up to date with the settings.
    fn recompute(&mut self, index: &Index, project: &Project) {
        if self.computed_for.as_ref() == Some(&self.params) {
            return;
        }
        self.result = self.asked.as_ref().map(|asked| {
            let vector = self.cache.get(&asked.question).map(Vec::as_slice);
            retrieve::search(index, &asked.question, vector, &project.groups_of(&asked.user), &self.params)
        });
        if !self.cases.is_empty() {
            self.eval = Some(crate::evals::run(index, project, &self.cases, self.cache.all(), &self.params));
            self.sweep = crate::evals::sweep(index, project, &self.cases, self.cache.all(), &self.params, self.sweep_which);
        }
        self.computed_for = Some(self.params.clone());
    }

    fn apply(&mut self, action: Action) {
        match action {
            Action::Select(chunk) => self.selected = Some(chunk),
            Action::Ask { question, user } => self.ask(question, user),
            Action::Show(tab) => self.tab = tab,
            Action::ShowDocument(doc) => {
                self.doc_selected = Some(doc);
                self.tab = Tab::Chunks;
            }
            Action::EmbedEvalQuestions => {
                let missing = self.missing_eval_vectors();
                self.fetch(missing);
            }
        }
    }

    // ---- top bar -----------------------------------------------------------

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        let mut open: Option<PathBuf> = None;
        ui.horizontal(|ui| {
            ui.label(RichText::new("Retrieval Inspector").strong());
            ui.separator();
            match &self.project {
                Some(project) => {
                    ui.label(RichText::new(project.root.display().to_string()).weak())
                        .on_hover_text("The docqa project being inspected. Nothing in it is ever changed.");
                }
                None => {
                    ui.label(RichText::new("no project").weak());
                }
            }
            if ui.button("Open project…").on_hover_text("Choose a docqa project folder (the one holding index/ and .env).").clicked() {
                open = rfd::FileDialog::new().set_title("Choose a docqa project folder").pick_folder();
            }
            let changed = self.index.as_ref().is_some_and(Index::changed_on_disk);
            let reload = if changed { RichText::new("Reload (index changed)").color(WARN) } else { RichText::new("Reload") };
            if ui.button(reload).on_hover_text("Read the index, questions and settings again, for example after a new ingest.").clicked() {
                open = self.project.as_ref().map(|p| p.root.clone());
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(format!("v{VERSION}")).weak());
                ui.separator();
                self.embedding_status(ui);
            });
        });
        if let Some(index) = &self.index {
            ui.horizontal(|ui| {
                let current = index.docs.values().filter(|d| d.superseded_by.is_empty() && d.duplicate_of.is_empty()).count();
                let vectors = if index.has_vectors() {
                    format!("vectors from {} ({} dimensions)", index.embed_model(), index.dimensions())
                } else {
                    "no vectors: keyword search only".to_string()
                };
                ui.label(
                    RichText::new(format!(
                        "{} passages from {} documents ({} current)  ·  {}  ·  built {}",
                        index.chunks.len(),
                        index.docs.len(),
                        current,
                        vectors,
                        index.built_at().replace('T', " ").trim_end_matches("+00:00"),
                    ))
                    .weak(),
                );
            });
        }
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.tab, Tab::Query, "Query")
                .on_hover_text("One question: what each search method ranked, how the lists were fused, and why.");
            ui.selectable_value(&mut self.tab, Tab::Map, "Map").on_hover_text("Every passage's embedding flattened to 2D.");
            ui.selectable_value(&mut self.tab, Tab::Chunks, "Chunks")
                .on_hover_text("How each document was cut into passages, and what is indexed for each.");
            let label = match &self.eval {
                Some((_, summary)) => format!("Evals ({}/{})", summary.passed, summary.cases),
                None => "Evals".to_string(),
            };
            ui.selectable_value(&mut self.tab, Tab::Evals, label)
                .on_hover_text("The project's golden questions under the current settings, with a baseline to compare against.");
        });
        if let Some(path) = open {
            self.open_project(&path);
        }
    }

    fn embedding_status(&mut self, ui: &mut egui::Ui) {
        if !self.pending.is_empty() {
            ui.spinner();
            ui.label(format!("Embedding {} question(s)…", self.pending.len()));
        } else if let Some(error) = &self.embed_error {
            ui.label(RichText::new("Embedding server not available").color(WARN)).on_hover_text(format!(
                "{error}\n\nQuestions whose embedding is already saved still work in full. \
                 New ones fall back to keyword search until {} can be reached with {} loaded.",
                self.endpoint.base_url, self.endpoint.model
            ));
        } else if self.endpoint.model.is_empty() {
            ui.label(RichText::new("No embedding model").weak());
        } else {
            ui.label(RichText::new(format!("{} · {} saved question vectors", self.endpoint.model, self.cache.len())).weak())
                .on_hover_text(format!(
                    "Questions are embedded by {} at {} with the prefix {:?}, the same way docqa does it, \
                     and saved so each is embedded only once.",
                    self.endpoint.model, self.endpoint.base_url, self.endpoint.query_prefix
                ));
        }
    }

    // ---- settings panel ----------------------------------------------------

    fn settings_panel(&mut self, ui: &mut egui::Ui, chunk_count: usize, project: &Project) {
        let before = self.params.clone();
        let p = &mut self.params;
        ui.add_space(4.0);
        ui.label(RichText::new("Retrieval settings").strong());
        ui.label(RichText::new("Changes apply at once to the question and the evals.").size(11.5).weak());
        ui.add_space(6.0);

        ui.label("Search");
        for mode in Mode::ALL {
            ui.radio_value(&mut p.mode, mode, mode.label());
        }
        ui.add_space(6.0);

        let hybrid = p.mode == Mode::Hybrid;
        ui.add(egui::Slider::new(&mut p.candidates, 1..=chunk_count.clamp(40, 200)).text("candidates")).on_hover_text(
            "How many passages each search method hands to fusion (DOCQA_CANDIDATES). \
             If this is a large share of the whole index, nearly every passage is on both lists \
             and being on both stops meaning anything.",
        );
        ui.add(egui::Slider::new(&mut p.top_k, 1..=20).text("to the model"))
            .on_hover_text("Passages given to the answer model (DOCQA_TOP_K).");
        ui.add(egui::Slider::new(&mut p.max_per_doc, 1..=10).text("per document"))
            .on_hover_text("At most this many passages from one document (DOCQA_MAX_PER_DOC).");
        ui.checkbox(&mut p.include_superseded, "Include superseded documents")
            .on_hover_text("Search old revisions too, as `ask --include-superseded` does.");

        ui.add_space(8.0);
        ui.separator();
        ui.label(RichText::new("Fusion").strong());
        ui.add_enabled_ui(hybrid, |ui| {
            for method in Method::ALL {
                ui.radio_value(&mut p.method, method, method.label()).on_hover_text(match method {
                    Method::Rrf => {
                        "Reciprocal rank fusion, what docqa uses. Each list gives a passage weight / (k + rank). \
                         Only positions count: a wide lead in score earns nothing extra."
                    }
                    Method::ScoreBlend => {
                        "Each list's scores are rescaled to 0..1 (best = 1) and added with the weights. \
                         A passage far ahead on one list keeps that lead."
                    }
                });
            }
            ui.add_enabled(p.method == Method::Rrf, egui::Slider::new(&mut p.rrf_k, 1.0..=200.0).step_by(1.0).text("k"))
                .on_hover_text("The k in 1 / (k + rank). Small k makes rank 1 worth far more than rank 5; large k flattens them. docqa uses 60.");
            ui.add(egui::Slider::new(&mut p.keyword_weight, 0.0..=4.0).step_by(0.05).text("keyword weight"));
            ui.add(egui::Slider::new(&mut p.vector_weight, 0.0..=4.0).step_by(0.05).text("vector weight"));
        });

        ui.add_space(8.0);
        ui.separator();
        ui.label(RichText::new("Score floors").strong());
        ui.label(RichText::new("Drop weak candidates before fusion.").size(11.5).weak());
        let mut floor = p.keyword_floor * 100.0;
        ui.add_enabled(p.mode != Mode::Vector, egui::Slider::new(&mut floor, 0.0..=95.0).step_by(5.0).suffix("%").text("keyword floor"))
            .on_hover_text("Keep a keyword candidate only if its score is at least this share of the best keyword score. 0 = keep all.");
        p.keyword_floor = floor / 100.0;
        ui.add_enabled(p.mode != Mode::Keyword, egui::Slider::new(&mut p.vector_margin, 0.0..=0.30).step_by(0.01).text("vector margin"))
            .on_hover_text("Keep a vector candidate only if its similarity is within this distance of the best one. 0 = keep all.");

        ui.add_space(10.0);
        ui.horizontal(|ui| {
            if ui.button("docqa defaults").on_hover_text("candidates 20, top 6, 3 per document, RRF with k = 60.").clicked() {
                *p = Params::default();
            }
            if ui.button("Project's .env").on_hover_text("The values this project is set to run with.").clicked() {
                *p = Params {
                    candidates: project.settings.candidates,
                    top_k: project.settings.top_k,
                    max_per_doc: project.settings.max_per_doc,
                    ..Params::default()
                };
            }
        });

        ui.add_space(8.0);
        ui.separator();
        let env = format!("DOCQA_CANDIDATES={}\nDOCQA_TOP_K={}\nDOCQA_MAX_PER_DOC={}", p.candidates, p.top_k, p.max_per_doc);
        if p.docqa_can_run() {
            ui.label(RichText::new("docqa can run these settings").color(GOOD));
            ui.label(RichText::new("Put this in the project's .env:").size(11.5).weak());
            ui.add(egui::Label::new(RichText::new(&env).monospace()).selectable(true));
            if ui.small_button("Copy").clicked() {
                ui.ctx().copy_text(env);
            }
        } else {
            ui.label(RichText::new("docqa cannot run these yet").color(WARN)).on_hover_text(
                "Weights, k, score floors and score blending exist only in this app. \
                 If they help here, they are changes to make in docqa/retrieve.py.",
            );
            ui.label(RichText::new(p.describe()).size(11.5).weak());
        }
        if *p != before {
            self.computed_for = None;
        }
    }

    // ---- shared pieces -------------------------------------------------------

    /// A steady colour for a document, by its position among the documents.
    fn doc_colour(index: &Index, doc_id: &str) -> Color32 {
        let position = index.docs.keys().position(|id| id == doc_id).unwrap_or(0);
        PALETTE[position % PALETTE.len()]
    }

    /// Is this chunk in a document the question on screen is expected to find?
    fn is_expected(&self, index: &Index, chunk: usize) -> bool {
        self.current_case().is_some_and(|case| case.sources.contains(&index.chunks[chunk].doc_id))
    }

    /// The eval case whose question is the one on screen, if any.
    fn current_case(&self) -> Option<&Case> {
        let asked = self.asked.as_ref()?;
        self.cases.iter().find(|c| c.question == asked.question && c.user == asked.user)
    }
}

/// "file.pdf › 5.2 Temperature limits": a passage named in one line.
/// For tables whose rows are clickable. Text in egui can normally be
/// selected with the mouse, which means each piece of text claims the
/// pointer: a row would only take clicks in the gaps between its words.
/// This turns text selection off for what is drawn next in `ui`, so the
/// whole row responds, and returns the setting to hand to
/// [`text_selection_back`] once the table is drawn.
pub fn rows_take_the_pointer(ui: &mut egui::Ui) -> bool {
    std::mem::replace(&mut ui.style_mut().interaction.selectable_labels, false)
}

pub fn text_selection_back(ui: &mut egui::Ui, before: bool) {
    ui.style_mut().interaction.selectable_labels = before;
}

pub fn passage_name(index: &Index, chunk: usize) -> String {
    let c = &index.chunks[chunk];
    let doc = index.doc_of(chunk).short();
    let section = c.section.rsplit(" > ").next().unwrap_or("");
    let mut name = if section.is_empty() { format!("{doc} #{}", c.ord) } else { format!("{doc} › {section}") };
    if c.quoted {
        name.push_str(" (quoted)");
    }
    name
}

pub fn percent(value: Option<f64>) -> String {
    value.map_or("–".to_string(), |v| format!("{:.1}%", v * 100.0))
}

pub fn rank_text(rank: Option<usize>) -> String {
    rank.map_or("–".to_string(), |r| format!("#{r}"))
}

/// A readout: small label, large value.
pub fn stat(ui: &mut egui::Ui, label: &str, value: &str, colour: Option<Color32>, hover: &str) {
    let response = ui
        .vertical(|ui| {
            ui.label(RichText::new(label).size(11.5).weak());
            let text = RichText::new(value).size(19.0);
            ui.label(match colour {
                Some(colour) => text.color(colour),
                None => text,
            });
        })
        .response;
    if !hover.is_empty() {
        response.on_hover_text(hover);
    }
    ui.add_space(18.0);
}

impl eframe::App for InspectorApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.receive();
        egui::Panel::top("top_bar").show(ui, |ui| self.top_bar(ui));

        // Lend the index and project out for the frame, so drawing code can
        // read them while it changes the rest of the state.
        let (index, project) = (self.index.take(), self.project.take());
        match (&index, &project) {
            (Some(index), Some(project)) => {
                self.recompute(index, project);
                if matches!(self.tab, Tab::Query | Tab::Evals) {
                    egui::Panel::left("settings").resizable(false).exact_size(268.0).show(ui, |ui| {
                        egui::ScrollArea::vertical().show(ui, |ui| self.settings_panel(ui, index.chunks.len(), project));
                    });
                }
                match self.tab {
                    Tab::Query => self.query_tab(ui, index, project),
                    Tab::Map => self.map_tab(ui, index),
                    Tab::Chunks => self.chunks_tab(ui, index),
                    Tab::Evals => self.evals_tab(ui, index),
                }
            }
            _ => {
                egui::CentralPanel::default().show(ui, |ui| {
                    ui.add_space(24.0);
                    ui.heading("Nothing to inspect yet");
                    ui.add_space(6.0);
                    if let Some(error) = &self.load_error {
                        ui.label(RichText::new(error).color(WARN));
                    }
                    ui.add_space(6.0);
                    ui.label(
                        "This app reads the index a docqa project builds (index/docs.db). In the project, run \
                         `make ingest`, then use Reload above; or choose another project with \"Open project…\".",
                    );
                });
            }
        }
        self.index = index;
        self.project = project;
        for action in std::mem::take(&mut self.actions) {
            self.apply(action);
        }
    }
}
