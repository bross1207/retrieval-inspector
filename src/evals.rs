//! The project's golden questions, scored for retrieval the way
//! `docqa/evaluate.py` scores them, plus where each expected document sat in
//! the keyword and vector rankings so a miss can be traced to its cause.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use serde::Deserialize;

use crate::index::{Index, Project};
use crate::retrieve::{self, Mode, Params};

fn default_user() -> String {
    "tech".into()
}

#[derive(Clone, Debug, Deserialize)]
pub struct Case {
    pub id: String,
    pub question: String,
    #[serde(default = "default_user")]
    pub user: String,
    #[serde(default)]
    pub tags: Vec<String>,
    /// Documents that hold the answer; any one counts.
    #[serde(default)]
    pub sources: Vec<String>,
    /// Documents that must not be retrieved for this user.
    #[serde(default)]
    pub never_sources: Vec<String>,
    /// True when the right answer is "not in the documents".
    #[serde(default)]
    pub abstain: bool,
    /// The right answer in words.
    #[serde(default)]
    pub answer: String,
}

pub fn load_cases(path: &Path) -> Result<Vec<Case>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut cases = Vec::new();
    for (number, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        cases.push(serde_json::from_str(line).map_err(|e| format!("{} line {}: {e}", path.display(), number + 1))?);
    }
    Ok(cases)
}

pub const MISS: &str = "retrieval miss";
pub const LEAK: &str = "restricted document retrieved";
pub const SUPERSEDED: &str = "superseded document retrieved";

#[derive(Clone, Debug, PartialEq)]
pub struct CaseResult {
    pub id: String,
    /// Rank, among retrieved documents, of the first expected one. 0 = not retrieved.
    pub rank: usize,
    pub failures: Vec<String>,
    /// Document ids in the order the model would first see them.
    pub retrieved: Vec<String>,
    /// Does this case have expected documents (so it counts for hit rate)?
    pub scored: bool,
    /// Best position of any expected document's passage in the full keyword
    /// ranking, before the candidate cut. None = no query word matched it.
    pub keyword_rank: Option<usize>,
    pub vector_rank: Option<usize>,
    /// Position of its best passage after fusion, before the cut and the per-document cap.
    pub fused_rank: Option<usize>,
    /// The question had no embedding, so vector search could not run.
    pub no_vector: bool,
}

impl CaseResult {
    pub fn passed(&self) -> bool {
        self.failures.is_empty()
    }

    /// Reciprocal rank: 1 for first, 0.5 for second, 0 for a miss.
    pub fn score(&self) -> f64 {
        if self.rank > 0 { 1.0 / self.rank as f64 } else { 0.0 }
    }
}

/// docqa's targets for the retrieval eval (`TARGETS` in evaluate.py).
pub const TARGET_HIT_RATE: f64 = 0.90;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Summary {
    pub cases: usize,
    pub passed: usize,
    /// Of the cases with expected documents: share where one came back.
    pub hit_rate: Option<f64>,
    /// Mean reciprocal rank over the same cases.
    pub mrr: Option<f64>,
    pub restricted_leaks: usize,
    pub superseded_returned: usize,
    /// Tag -> (passed, total).
    pub by_tag: BTreeMap<String, (usize, usize)>,
    pub targets_met: bool,
    pub without_vector: usize,
}

/// Scores one question. `query_vector` is its embedding, if known.
pub fn run_case(index: &Index, project: &Project, case: &Case, query_vector: Option<&[f64]>, params: &Params) -> CaseResult {
    let groups = project.groups_of(&case.user);
    let found = retrieve::search(index, &case.question, query_vector, &groups, params);
    let retrieved: Vec<String> = found.chosen_docs(index).into_iter().map(String::from).collect();

    let mut failures = Vec::new();
    let rank = case.sources.iter().filter_map(|d| retrieved.iter().position(|r| r == d)).min().map_or(0, |p| p + 1);
    if !case.sources.is_empty() && rank == 0 {
        failures.push(MISS.to_string());
    }
    if case.never_sources.iter().any(|d| retrieved.contains(d)) {
        failures.push(LEAK.to_string());
    }
    if retrieved.iter().any(|d| !index.docs[d].superseded_by.is_empty()) {
        failures.push(SUPERSEDED.to_string());
    }

    let is_expected = |chunk: usize| case.sources.contains(&index.chunks[chunk].doc_id);
    let first = |list: &[(usize, f64)]| list.iter().position(|(c, _)| is_expected(*c)).map(|p| p + 1);
    CaseResult {
        id: case.id.clone(),
        rank,
        failures,
        retrieved,
        scored: !case.sources.is_empty(),
        keyword_rank: first(&found.keyword_all),
        vector_rank: first(&found.vector_all),
        fused_rank: found.fused.iter().position(|f| is_expected(f.chunk)).map(|p| p + 1),
        no_vector: found.fell_back_to_keyword && params.mode != Mode::Keyword,
    }
}

pub fn summarise(cases: &[Case], results: &[CaseResult]) -> Summary {
    let scored: Vec<&CaseResult> = results.iter().filter(|r| r.scored).collect();
    let share = |total: f64| if scored.is_empty() { None } else { Some(total / scored.len() as f64) };
    let mut by_tag: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (case, result) in cases.iter().zip(results) {
        let untagged = ["untagged".to_string()];
        let tags: &[String] = if case.tags.is_empty() { &untagged } else { &case.tags };
        for tag in tags {
            let entry = by_tag.entry(tag.clone()).or_insert((0, 0));
            entry.0 += result.passed() as usize;
            entry.1 += 1;
        }
    }
    let hit_rate = share(scored.iter().filter(|r| r.rank > 0).count() as f64);
    let restricted_leaks = results.iter().filter(|r| r.failures.iter().any(|f| f == LEAK)).count();
    let superseded_returned = results.iter().filter(|r| r.failures.iter().any(|f| f == SUPERSEDED)).count();
    Summary {
        cases: results.len(),
        passed: results.iter().filter(|r| r.passed()).count(),
        hit_rate,
        mrr: share(scored.iter().map(|r| r.score()).sum()),
        restricted_leaks,
        superseded_returned,
        by_tag,
        targets_met: hit_rate.unwrap_or(0.0) >= TARGET_HIT_RATE && restricted_leaks == 0 && superseded_returned == 0,
        without_vector: results.iter().filter(|r| r.no_vector).count(),
    }
}

/// Runs every case. `vectors` maps a question's text to its embedding.
pub fn run(
    index: &Index,
    project: &Project,
    cases: &[Case],
    vectors: &HashMap<String, Vec<f64>>,
    params: &Params,
) -> (Vec<CaseResult>, Summary) {
    let results: Vec<CaseResult> = cases
        .iter()
        .map(|case| run_case(index, project, case, vectors.get(&case.question).map(Vec::as_slice), params))
        .collect();
    let summary = summarise(cases, &results);
    (results, summary)
}

/// A setting that can be swept to see how the eval responds to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sweep {
    Candidates,
    TopK,
    MaxPerDoc,
    RrfK,
    VectorWeight,
    KeywordFloor,
    VectorMargin,
}

impl Sweep {
    pub const ALL: [Sweep; 7] = [
        Sweep::Candidates,
        Sweep::TopK,
        Sweep::MaxPerDoc,
        Sweep::RrfK,
        Sweep::VectorWeight,
        Sweep::KeywordFloor,
        Sweep::VectorMargin,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Sweep::Candidates => "Candidates per method",
            Sweep::TopK => "Passages to the model (top k)",
            Sweep::MaxPerDoc => "Max passages per document",
            Sweep::RrfK => "RRF constant k",
            Sweep::VectorWeight => "Vector weight (keyword stays 1)",
            Sweep::KeywordFloor => "Keyword floor (share of best)",
            Sweep::VectorMargin => "Vector margin (below best)",
        }
    }

    /// The values tried, given how many chunks the index has.
    pub fn values(self, chunks: usize) -> Vec<f64> {
        let ints = |range: std::ops::RangeInclusive<usize>| range.map(|v| v as f64).collect::<Vec<_>>();
        match self {
            Sweep::Candidates => ints(1..=chunks.clamp(1, 40)),
            Sweep::TopK => ints(1..=12),
            Sweep::MaxPerDoc => ints(1..=6),
            Sweep::RrfK => vec![1.0, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 150.0, 200.0],
            Sweep::VectorWeight => (0..=16).map(|i| i as f64 * 0.25).collect(),
            Sweep::KeywordFloor => (0..=18).map(|i| i as f64 * 0.05).collect(),
            Sweep::VectorMargin => (0..=20).map(|i| i as f64 * 0.01).collect(),
        }
    }

    pub fn apply(self, params: &Params, value: f64) -> Params {
        let mut p = params.clone();
        match self {
            Sweep::Candidates => p.candidates = value as usize,
            Sweep::TopK => p.top_k = value as usize,
            Sweep::MaxPerDoc => p.max_per_doc = value as usize,
            Sweep::RrfK => p.rrf_k = value,
            Sweep::VectorWeight => p.vector_weight = value,
            Sweep::KeywordFloor => p.keyword_floor = value,
            Sweep::VectorMargin => p.vector_margin = value,
        }
        p
    }

    pub fn current(self, params: &Params) -> f64 {
        match self {
            Sweep::Candidates => params.candidates as f64,
            Sweep::TopK => params.top_k as f64,
            Sweep::MaxPerDoc => params.max_per_doc as f64,
            Sweep::RrfK => params.rrf_k,
            Sweep::VectorWeight => params.vector_weight,
            Sweep::KeywordFloor => params.keyword_floor,
            Sweep::VectorMargin => params.vector_margin,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SweepPoint {
    pub value: f64,
    pub hit_rate: f64,
    pub mrr: f64,
    pub passed: usize,
}

/// The eval summary at each value of one setting, everything else as in `params`.
pub fn sweep(
    index: &Index,
    project: &Project,
    cases: &[Case],
    vectors: &HashMap<String, Vec<f64>>,
    params: &Params,
    which: Sweep,
) -> Vec<SweepPoint> {
    which
        .values(index.chunks.len())
        .into_iter()
        .map(|value| {
            let (_, summary) = run(index, project, cases, vectors, &which.apply(params, value));
            SweepPoint {
                value,
                hit_rate: summary.hit_rate.unwrap_or(0.0),
                mrr: summary.mrr.unwrap_or(0.0),
                passed: summary.passed,
            }
        })
        .collect()
}
