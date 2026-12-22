//! Retrieval, stage by stage, keeping everything each stage produced.
//!
//! With `Params::default()` this is `docqa/retrieve.py` exactly: access
//! filter, superseded filter, BM25 and vector candidates, reciprocal rank
//! fusion, per-document cap, amendments. The parity tests hold it to that.
//!
//! The other settings are what docqa does not have yet, for trying ideas
//! before changing the project: weights per method, a different RRF
//! constant, score floors that drop weak candidates before fusion, and a
//! score-based fusion method.

use std::collections::{BTreeSet, HashMap};

use crate::index::Index;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Hybrid,
    Keyword,
    Vector,
}

impl Mode {
    pub const ALL: [Mode; 3] = [Mode::Hybrid, Mode::Keyword, Mode::Vector];

    pub fn label(self) -> &'static str {
        match self {
            Mode::Hybrid => "Hybrid",
            Mode::Keyword => "Keyword only",
            Mode::Vector => "Vector only",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Reciprocal rank fusion: each list gives 1 / (k + rank). Scores are ignored.
    Rrf,
    /// Each list's scores are rescaled to 0..1 and added. Margins survive.
    ScoreBlend,
}

impl Method {
    pub const ALL: [Method; 2] = [Method::Rrf, Method::ScoreBlend];

    pub fn label(self) -> &'static str {
        match self {
            Method::Rrf => "Rank fusion (RRF)",
            Method::ScoreBlend => "Score blend",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    pub mode: Mode,
    pub method: Method,
    /// How many passages each search method contributes to fusion.
    pub candidates: usize,
    /// The k in 1 / (k + rank). Larger flattens the difference between ranks.
    pub rrf_k: f64,
    pub keyword_weight: f64,
    pub vector_weight: f64,
    /// Drop keyword candidates scoring below this share of the best one. 0 = off.
    pub keyword_floor: f64,
    /// Drop vector candidates more than this far below the best one. 0 = off.
    pub vector_margin: f64,
    /// At most this many passages from one document.
    pub max_per_doc: usize,
    /// Passages handed to the model.
    pub top_k: usize,
    pub include_superseded: bool,
}

impl Default for Params {
    /// docqa's defaults.
    fn default() -> Self {
        Params {
            mode: Mode::Hybrid,
            method: Method::Rrf,
            candidates: 20,
            rrf_k: 60.0,
            keyword_weight: 1.0,
            vector_weight: 1.0,
            keyword_floor: 0.0,
            vector_margin: 0.0,
            max_per_doc: 3,
            top_k: 6,
            include_superseded: false,
        }
    }
}

impl Params {
    /// Is this something docqa can do today (through its settings and --mode)?
    pub fn docqa_can_run(&self) -> bool {
        let d = Params::default();
        self.method == d.method
            && self.rrf_k == d.rrf_k
            && self.keyword_weight == d.keyword_weight
            && self.vector_weight == d.vector_weight
            && self.keyword_floor == d.keyword_floor
            && self.vector_margin == d.vector_margin
    }

    /// One line naming every setting that differs from docqa's defaults.
    pub fn describe(&self) -> String {
        let d = Params::default();
        let mut parts = vec![self.mode.label().to_lowercase()];
        if self.method != d.method {
            parts.push(self.method.label().to_lowercase());
        }
        parts.push(format!("candidates {}", self.candidates));
        parts.push(format!("top {}", self.top_k));
        parts.push(format!("{} per doc", self.max_per_doc));
        if self.rrf_k != d.rrf_k {
            parts.push(format!("k {}", self.rrf_k));
        }
        if self.keyword_weight != 1.0 || self.vector_weight != 1.0 {
            parts.push(format!("weights {}:{}", self.keyword_weight, self.vector_weight));
        }
        if self.keyword_floor > 0.0 {
            parts.push(format!("keyword floor {:.0}%", self.keyword_floor * 100.0));
        }
        if self.vector_margin > 0.0 {
            parts.push(format!("vector margin {:.2}", self.vector_margin));
        }
        if self.include_superseded {
            parts.push("with superseded".into());
        }
        parts.join(", ")
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Status {
    /// Handed to the model.
    Selected,
    /// Ranked high enough, but its document already had its share.
    PerDocCap,
    /// Fused, but below the cut.
    BelowCut,
    /// Not ranked in; added because it changes a selected passage.
    Amendment(String),
}

#[derive(Clone, Debug)]
pub struct Fused {
    pub chunk: usize,
    pub score: f64,
    /// 1 = best; 0 = that method did not contribute this passage.
    pub keyword_rank: usize,
    pub vector_rank: usize,
    /// The two parts of `score`.
    pub keyword_part: f64,
    pub vector_part: f64,
    pub status: Status,
}

#[derive(Clone, Debug, Default)]
pub struct Retrieval {
    /// Every readable chunk with a keyword score above 0, best first.
    pub keyword_all: Vec<(usize, f64)>,
    pub vector_all: Vec<(usize, f64)>,
    /// How many of each list went into fusion (after candidates and floors).
    pub keyword_used: usize,
    pub vector_used: usize,
    /// Everything fusion scored, best first, with what became of it.
    pub fused: Vec<Fused>,
    /// What the model would get, in order: positions into `fused`.
    pub chosen: Vec<usize>,
    pub hidden_docs: BTreeSet<String>,
    pub superseded_docs: BTreeSet<String>,
    /// Hybrid or vector was asked for but there was no query vector or no vectors in the index.
    pub fell_back_to_keyword: bool,
    pub mode_used: Option<Mode>,
}

impl Retrieval {
    pub fn chosen_hits(&self) -> impl Iterator<Item = &Fused> {
        self.chosen.iter().map(|&i| &self.fused[i])
    }

    /// Documents in the order the model would first see them.
    pub fn chosen_docs<'a>(&self, index: &'a Index) -> Vec<&'a str> {
        let mut out: Vec<&str> = Vec::new();
        for hit in self.chosen_hits() {
            let doc = index.chunks[hit.chunk].doc_id.as_str();
            if !out.contains(&doc) {
                out.push(doc);
            }
        }
        out
    }

    /// 1-based rank of a chunk in the full keyword ranking.
    pub fn keyword_rank_of(&self, chunk: usize) -> Option<usize> {
        self.keyword_all.iter().position(|(c, _)| *c == chunk).map(|p| p + 1)
    }

    pub fn vector_rank_of(&self, chunk: usize) -> Option<usize> {
        self.vector_all.iter().position(|(c, _)| *c == chunk).map(|p| p + 1)
    }

    pub fn fused_position(&self, chunk: usize) -> Option<usize> {
        self.fused.iter().position(|f| f.chunk == chunk)
    }
}

/// Is a passage inside section `number` ("4.2") of its document? An
/// amendment with no section number touches the whole document.
fn touches(section_path: &str, number: &str) -> bool {
    if number.is_empty() {
        return true;
    }
    let prefix = format!("{number}.");
    section_path.split(" > ").any(|part| {
        let first = part.split(' ').next().unwrap_or("");
        first.trim_end_matches('.') == number || part.starts_with(&prefix)
    })
}

/// Allowed chunks with a score above 0, best first. Ties keep index order.
fn ranked(scores: &[f64], allowed: &[usize]) -> Vec<(usize, f64)> {
    let mut out: Vec<(usize, f64)> = allowed.iter().filter(|&&i| scores[i] > 0.0).map(|&i| (i, scores[i])).collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

pub fn vector_scores(index: &Index, query: &[f64], allowed: &[usize]) -> Vec<f64> {
    let mut scores = vec![0.0; index.chunks.len()];
    for &i in allowed {
        scores[i] = query.iter().zip(&index.vectors[i]).map(|(q, v)| q * *v as f64).sum();
    }
    scores
}

/// Runs the whole pipeline for one question and one user.
///
/// `query_vector` is the question's embedding (unit length), if there is one.
pub fn search(index: &Index, question: &str, query_vector: Option<&[f64]>, groups: &[String], params: &Params) -> Retrieval {
    let mut out = Retrieval::default();

    let mut mode = params.mode;
    let usable_vector = query_vector.filter(|q| index.has_vectors() && q.len() == index.dimensions());
    if mode != Mode::Keyword && usable_vector.is_none() {
        out.fell_back_to_keyword = true;
        mode = Mode::Keyword;
    }
    out.mode_used = Some(mode);

    // Access first, so restricted text can't reach any ranking.
    let mut allowed = Vec::new();
    for (i, chunk) in index.chunks.iter().enumerate() {
        let doc = &index.docs[&chunk.doc_id];
        if !doc.readable_by(groups) {
            out.hidden_docs.insert(doc.id.clone());
        } else if !doc.superseded_by.is_empty() && !params.include_superseded {
            out.superseded_docs.insert(doc.id.clone());
        } else {
            allowed.push(i);
        }
    }

    let mut keyword: Vec<(usize, f64)> = Vec::new();
    let mut vector: Vec<(usize, f64)> = Vec::new();
    if mode != Mode::Vector {
        out.keyword_all = ranked(&index.bm25.scores(question), &allowed);
        keyword = out.keyword_all.iter().take(params.candidates).copied().collect();
        if params.keyword_floor > 0.0 {
            if let Some(&(_, best)) = keyword.first() {
                keyword.retain(|(_, score)| *score >= best * params.keyword_floor);
            }
        }
    }
    if mode != Mode::Keyword {
        let q = usable_vector.expect("checked above");
        out.vector_all = ranked(&vector_scores(index, q, &allowed), &allowed);
        vector = out.vector_all.iter().take(params.candidates).copied().collect();
        if params.vector_margin > 0.0 {
            if let Some(&(_, best)) = vector.first() {
                vector.retain(|(_, score)| *score >= best - params.vector_margin);
            }
        }
    }
    out.keyword_used = keyword.len();
    out.vector_used = vector.len();

    // Fuse. Insertion order (keyword list, then new ones from the vector
    // list) is what breaks ties, as in docqa.
    let mut fused: Vec<Fused> = Vec::new();
    let mut slot: HashMap<usize, usize> = HashMap::new();
    let vector_low = vector.last().map_or(0.0, |(_, s)| *s);
    let vector_high = vector.first().map_or(0.0, |(_, s)| *s);
    let keyword_high = keyword.first().map_or(0.0, |(_, s)| *s);
    for (is_keyword, list) in [(true, &keyword), (false, &vector)] {
        for (position, &(chunk, score)) in list.iter().enumerate() {
            let rank = position + 1;
            let part = match params.method {
                Method::Rrf => {
                    let weight = if is_keyword { params.keyword_weight } else { params.vector_weight };
                    weight * (1.0 / (params.rrf_k + rank as f64))
                }
                Method::ScoreBlend if is_keyword => {
                    params.keyword_weight * if keyword_high > 0.0 { score / keyword_high } else { 0.0 }
                }
                Method::ScoreBlend => {
                    let span = vector_high - vector_low;
                    params.vector_weight * if span > 0.0 { (score - vector_low) / span } else { 1.0 }
                }
            };
            let at = *slot.entry(chunk).or_insert_with(|| {
                fused.push(Fused {
                    chunk,
                    score: 0.0,
                    keyword_rank: 0,
                    vector_rank: 0,
                    keyword_part: 0.0,
                    vector_part: 0.0,
                    status: Status::BelowCut,
                });
                fused.len() - 1
            });
            let hit = &mut fused[at];
            hit.score += part;
            if is_keyword {
                hit.keyword_rank = rank;
                hit.keyword_part = part;
            } else {
                hit.vector_rank = rank;
                hit.vector_part = part;
            }
        }
    }
    fused.sort_by(|a, b| b.score.total_cmp(&a.score));

    // Spread: at most a few passages per document, until top_k are chosen.
    let mut per_doc: HashMap<&str, usize> = HashMap::new();
    let mut chosen: Vec<usize> = Vec::new();
    for (i, hit) in fused.iter_mut().enumerate() {
        if chosen.len() >= params.top_k {
            break;
        }
        let doc = index.chunks[hit.chunk].doc_id.as_str();
        let count = per_doc.entry(doc).or_insert(0);
        if *count >= params.max_per_doc {
            hit.status = Status::PerDocCap;
            continue;
        }
        *count += 1;
        hit.status = Status::Selected;
        chosen.push(i);
    }

    // Amend: if a chosen passage sits in a section a later document changes,
    // bring that document's best passage along.
    for at in chosen.clone() {
        let chunk = &index.chunks[fused[at].chunk];
        let target = &index.docs[&chunk.doc_id];
        for change in &target.amended_by {
            if !touches(&chunk.section, &change.section) {
                continue;
            }
            let Some(by) = index.docs.get(&change.by) else { continue };
            let already = chosen.iter().any(|&c| index.chunks[fused[c].chunk].doc_id == change.by);
            if already || !by.readable_by(groups) {
                continue;
            }
            let name = if target.doc_no.is_empty() { &target.title } else { &target.doc_no };
            let mut note = format!("changes {name}");
            if !change.section.is_empty() {
                note.push_str(&format!(" section {}", change.section));
            }
            let best = fused.iter().position(|f| index.chunks[f.chunk].doc_id == change.by);
            let position = match best {
                Some(position) => position,
                None => {
                    let Some(first) = index.chunks.iter().position(|c| c.doc_id == change.by) else { continue };
                    fused.push(Fused {
                        chunk: first,
                        score: 0.0,
                        keyword_rank: 0,
                        vector_rank: 0,
                        keyword_part: 0.0,
                        vector_part: 0.0,
                        status: Status::BelowCut,
                    });
                    fused.len() - 1
                }
            };
            fused[position].status = Status::Amendment(note);
            chosen.push(position);
        }
    }

    out.fused = fused;
    out.chosen = chosen;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn section_matching_follows_the_numbering() {
        assert!(touches("4 Yaw system > 4.2 Brake caliper bolts", "4.2"));
        assert!(touches("4 Yaw system > 4.2.1 Torque", "4.2"));
        assert!(!touches("4 Yaw system > 4.3 Brake pads", "4.2"));
        assert!(!touches("14 Tower > 14.2 Ladder", "4.2"));
        assert!(touches("anything", ""));
    }

    #[test]
    fn describing_defaults_names_only_the_basics() {
        assert_eq!(Params::default().describe(), "hybrid, candidates 20, top 6, 3 per doc");
        let tuned = Params { keyword_floor: 0.5, vector_weight: 2.0, ..Params::default() };
        assert!(tuned.describe().contains("weights 1:2"));
        assert!(tuned.describe().contains("keyword floor 50%"));
        assert!(!tuned.docqa_can_run());
        assert!(Params { candidates: 6, ..Params::default() }.docqa_can_run());
    }
}
