//! BM25 keyword scoring, the same formula and constants as `docqa/bm25.py`,
//! plus an explanation of each score term by term.

use std::collections::{BTreeSet, HashMap};

use crate::tokenize::tokenize;

pub struct Bm25 {
    k1: f64,
    b: f64,
    /// Per indexed text: how often each token occurs, and the token count.
    docs: Vec<(HashMap<String, u32>, u32)>,
    df: HashMap<String, u32>,
    avg_len: f64,
}

/// One query word's share of a passage's keyword score.
#[derive(Clone, Debug)]
pub struct TermScore {
    pub term: String,
    /// Times the word occurs in the passage.
    pub tf: u32,
    /// Passages in the whole index that contain the word.
    pub df: u32,
    /// Rarity weight: high for a word few passages contain.
    pub idf: f64,
    pub score: f64,
}

impl Bm25 {
    pub fn new<'a>(texts: impl Iterator<Item = &'a str>) -> Self {
        let mut docs = Vec::new();
        let mut df: HashMap<String, u32> = HashMap::new();
        for text in texts {
            let mut counts: HashMap<String, u32> = HashMap::new();
            for token in tokenize(text, true) {
                *counts.entry(token).or_insert(0) += 1;
            }
            for token in counts.keys() {
                *df.entry(token.clone()).or_insert(0) += 1;
            }
            let length = counts.values().sum();
            docs.push((counts, length));
        }
        let n = docs.len();
        let avg_len = if n > 0 { docs.iter().map(|(_, len)| *len as f64).sum::<f64>() / n as f64 } else { 0.0 };
        Bm25 { k1: 1.5, b: 0.75, docs, df, avg_len }
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn avg_len(&self) -> f64 {
        self.avg_len
    }

    /// Number of indexed tokens in one passage.
    pub fn doc_len(&self, position: usize) -> u32 {
        self.docs[position].1
    }

    pub fn df(&self, token: &str) -> u32 {
        self.df.get(token).copied().unwrap_or(0)
    }

    pub fn idf(&self, token: &str) -> f64 {
        let df = self.df(token) as f64;
        if df == 0.0 {
            return 0.0;
        }
        (1.0 + (self.docs.len() as f64 - df + 0.5) / (df + 0.5)).ln()
    }

    /// The distinct words a query is searched by, sorted.
    pub fn query_terms(query: &str) -> Vec<String> {
        tokenize(query, false).into_iter().collect::<BTreeSet<_>>().into_iter().collect()
    }

    fn term_score(&self, position: usize, term: &str) -> Option<TermScore> {
        let (counts, length) = &self.docs[position];
        let tf = *counts.get(term)?;
        let avg = if self.avg_len == 0.0 { 1.0 } else { self.avg_len };
        let tf_f = tf as f64;
        let norm = tf_f + self.k1 * (1.0 - self.b + self.b * *length as f64 / avg);
        let idf = self.idf(term);
        Some(TermScore { term: term.to_string(), tf, df: self.df(term), idf, score: idf * tf_f * (self.k1 + 1.0) / norm })
    }

    /// One score per indexed text, in index order. 0 means no query word matched.
    pub fn scores(&self, query: &str) -> Vec<f64> {
        let terms = Self::query_terms(query);
        (0..self.docs.len())
            .map(|position| terms.iter().filter_map(|term| self.term_score(position, term)).map(|t| t.score).sum())
            .collect()
    }

    /// Which query words matched one passage and what each contributed, largest first.
    pub fn explain(&self, query: &str, position: usize) -> Vec<TermScore> {
        let mut parts: Vec<TermScore> =
            Self::query_terms(query).iter().filter_map(|term| self.term_score(position, term)).collect();
        parts.sort_by(|a, b| b.score.total_cmp(&a.score));
        parts
    }

    /// The tokens one passage is indexed under, most frequent first.
    pub fn tokens_of(&self, position: usize) -> Vec<(String, u32)> {
        let mut tokens: Vec<(String, u32)> = self.docs[position].0.iter().map(|(t, n)| (t.clone(), *n)).collect();
        tokens.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rare_words_outweigh_common_ones() {
        let index = Bm25::new(["oil filter", "oil pump", "oil seal gasket"].into_iter());
        assert!(index.idf("gasket") > index.idf("oil"));
        let scores = index.scores("oil gasket");
        assert!(scores[2] > scores[0] && scores[0] > 0.0);
    }

    #[test]
    fn explanation_adds_up_to_the_score() {
        let index = Bm25::new(["gearbox oil sump temperature", "yaw brake pads"].into_iter());
        let total: f64 = index.explain("oil temperature of the gearbox", 0).iter().map(|t| t.score).sum();
        assert!((total - index.scores("oil temperature of the gearbox")[0]).abs() < 1e-12);
        assert!(index.explain("oil", 1).is_empty());
    }
}
