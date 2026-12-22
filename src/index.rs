//! Loads a docqa index (`index/docs.db`) and the project files around it.
//!
//! The index is one SQLite file with three tables; INDEX_FORMAT.md in this
//! repo describes it. It is opened read-only: this app never changes a project.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use rusqlite::{Connection, OpenFlags};
use serde::Deserialize;
use serde_json::Value;

use crate::bm25::Bm25;

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Amendment {
    /// Id of the document making the change.
    pub by: String,
    pub doc_no: String,
    /// Section number it changes ("4.2"); empty means the whole document.
    pub section: String,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Doc {
    /// Path inside the corpus folder.
    pub id: String,
    pub title: String,
    pub kind: String,
    pub doc_no: String,
    pub revision: String,
    pub effective: String,
    pub supersedes: Vec<String>,
    /// Id of the document that replaced this one; empty when current.
    pub superseded_by: String,
    pub amended_by: Vec<Amendment>,
    /// Who may read it; empty means everyone.
    pub groups: Vec<String>,
    pub duplicate_of: String,
    pub pages: i64,
    pub chunks: i64,
    pub warnings: Vec<String>,
}

impl Doc {
    pub fn readable_by(&self, groups: &[String]) -> bool {
        self.groups.is_empty() || self.groups.iter().any(|g| groups.contains(g))
    }

    /// Short name for lists: the file name without its folders.
    pub fn short(&self) -> &str {
        self.id.rsplit('/').next().unwrap_or(&self.id)
    }

    /// What this document is and how current it is.
    pub fn label(&self) -> String {
        let mut name = if self.doc_no.is_empty() { self.title.clone() } else { self.doc_no.clone() };
        if !self.revision.is_empty() {
            name.push_str(&format!(" revision {}", self.revision));
        }
        if !self.effective.is_empty() {
            name.push_str(&format!(", dated {}", self.effective));
        }
        name
    }
}

#[derive(Clone, Debug)]
pub struct Chunk {
    pub id: String,
    pub doc_id: String,
    pub ord: i64,
    pub section: String,
    pub page: i64,
    /// What a person and the model see.
    pub text: String,
    /// What is indexed: the text with title and section in front, plus hints.
    pub search_text: String,
    /// Quoted history in an email, as opposed to the message itself.
    pub quoted: bool,
}

impl Chunk {
    pub fn words(&self) -> usize {
        self.text.split_whitespace().count()
    }
}

pub struct Index {
    pub path: PathBuf,
    pub modified: Option<SystemTime>,
    pub docs: BTreeMap<String, Doc>,
    /// Ordered by document id, then position in the document.
    pub chunks: Vec<Chunk>,
    /// One unit-length vector per chunk, or empty for a keyword-only index.
    pub vectors: Vec<Vec<f32>>,
    pub meta: BTreeMap<String, Value>,
    pub bm25: Bm25,
}

impl Index {
    pub fn load(path: &Path) -> Result<Index, String> {
        if !path.is_file() {
            return Err(format!("No index at {}. Run ingest in the project first.", path.display()));
        }
        let db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX)
            .map_err(|e| format!("Could not open {}: {e}", path.display()))?;
        let fail = |e: rusqlite::Error| format!("{} is not a docqa index: {e}", path.display());

        let mut meta = BTreeMap::new();
        {
            let mut statement = db.prepare("SELECT key, value FROM meta").map_err(fail)?;
            let rows = statement.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))).map_err(fail)?;
            for row in rows {
                let (key, value) = row.map_err(fail)?;
                let parsed = serde_json::from_str(&value).unwrap_or(Value::String(value));
                meta.insert(key, parsed);
            }
        }

        if let Some(format) = meta.get("format").and_then(Value::as_u64).filter(|f| *f > 1) {
            return Err(format!("{} is index format {format}; this app reads format 1 (see INDEX_FORMAT.md).", path.display()));
        }

        let mut docs = BTreeMap::new();
        {
            let mut statement = db.prepare("SELECT id, body FROM docs").map_err(fail)?;
            let rows = statement.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))).map_err(fail)?;
            for row in rows {
                let (id, body) = row.map_err(fail)?;
                let mut doc: Doc = serde_json::from_str(&body).map_err(|e| format!("document {id}: {e}"))?;
                doc.id = id.clone();
                docs.insert(id, doc);
            }
        }

        let mut chunks = Vec::new();
        let mut vectors: Vec<Vec<f32>> = Vec::new();
        {
            let mut statement = db
                .prepare(
                    "SELECT id, doc_id, ord, section, page, text, search_text, quoted, vector \
                     FROM chunks ORDER BY doc_id, ord",
                )
                .map_err(fail)?;
            let mut rows = statement.query([]).map_err(fail)?;
            while let Some(r) = rows.next().map_err(fail)? {
                chunks.push(Chunk {
                    id: r.get(0).map_err(fail)?,
                    doc_id: r.get(1).map_err(fail)?,
                    ord: r.get::<_, Option<i64>>(2).map_err(fail)?.unwrap_or(0),
                    section: r.get::<_, Option<String>>(3).map_err(fail)?.unwrap_or_default(),
                    page: r.get::<_, Option<i64>>(4).map_err(fail)?.unwrap_or(0),
                    text: r.get::<_, Option<String>>(5).map_err(fail)?.unwrap_or_default(),
                    search_text: r.get::<_, Option<String>>(6).map_err(fail)?.unwrap_or_default(),
                    quoted: r.get::<_, Option<i64>>(7).map_err(fail)?.unwrap_or(0) != 0,
                });
                if let Some(blob) = r.get::<_, Option<Vec<u8>>>(8).map_err(fail)? {
                    vectors.push(blob.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect());
                }
            }
        }
        // As in docqa: vectors count only when every chunk has one.
        if vectors.len() != chunks.len() {
            vectors.clear();
        }
        for chunk in &chunks {
            if !docs.contains_key(&chunk.doc_id) {
                return Err(format!("chunk {} belongs to a document that is not in the index", chunk.id));
            }
        }

        let bm25 = Bm25::new(chunks.iter().map(|c| c.search_text.as_str()));
        let modified = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        Ok(Index { path: path.to_path_buf(), modified, docs, chunks, vectors, meta, bm25 })
    }

    pub fn has_vectors(&self) -> bool {
        !self.vectors.is_empty()
    }

    pub fn dimensions(&self) -> usize {
        self.vectors.first().map_or(0, Vec::len)
    }

    pub fn embed_model(&self) -> String {
        self.meta.get("embed_model").and_then(Value::as_str).unwrap_or("").to_string()
    }

    pub fn built_at(&self) -> String {
        self.meta.get("built_at").and_then(Value::as_str).unwrap_or("").to_string()
    }

    pub fn doc_of(&self, position: usize) -> &Doc {
        &self.docs[&self.chunks[position].doc_id]
    }

    /// A chunk's place within its document, counted from 1, and how many the document has.
    pub fn place_in_doc(&self, position: usize) -> (usize, usize) {
        let doc = &self.chunks[position].doc_id;
        let before = self.chunks[..position].iter().rev().take_while(|c| &c.doc_id == doc).count();
        let after = self.chunks[position + 1..].iter().take_while(|c| &c.doc_id == doc).count();
        (before + 1, before + 1 + after)
    }

    /// Has the file been rewritten (by a new ingest) since it was loaded?
    pub fn changed_on_disk(&self) -> bool {
        let now = std::fs::metadata(&self.path).and_then(|m| m.modified()).ok();
        now.is_some() && now != self.modified
    }

    /// Cosine similarity of two chunks (their vectors are unit length).
    pub fn similarity(&self, a: usize, b: usize) -> f64 {
        self.vectors[a].iter().zip(&self.vectors[b]).map(|(x, y)| *x as f64 * *y as f64).sum()
    }

    /// The chunks closest in meaning to one chunk, nearest first.
    pub fn neighbours(&self, position: usize, limit: usize) -> Vec<(usize, f64)> {
        if !self.has_vectors() {
            return Vec::new();
        }
        let mut all: Vec<(usize, f64)> =
            (0..self.chunks.len()).filter(|&i| i != position).map(|i| (i, self.similarity(position, i))).collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all.truncate(limit);
        all
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct User {
    pub name: String,
    pub groups: Vec<String>,
}

/// Settings docqa reads from the project's `.env` and the environment.
#[derive(Clone, Debug)]
pub struct ProjectSettings {
    pub embed_base_url: String,
    pub api_key: String,
    pub embed_model: String,
    pub query_prefix: String,
    pub candidates: usize,
    pub top_k: usize,
    pub max_per_doc: usize,
}

/// A docqa project folder: the index plus the files that give it meaning.
pub struct Project {
    pub root: PathBuf,
    pub index_path: PathBuf,
    pub users: BTreeMap<String, User>,
    pub settings: ProjectSettings,
    pub questions_path: PathBuf,
}

/// `KEY=value` lines; a comment after " #" is dropped. Same rules as docqa.
pub fn parse_dotenv(text: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else { continue };
        let value = value.split(" #").next().unwrap_or("").trim().trim_matches('"').trim_matches('\'');
        out.insert(key.trim().to_string(), value.to_string());
    }
    out
}

/// nomic-embed-text is trained with a task prefix on each text; most models want none.
pub fn default_query_prefix(model: &str) -> &'static str {
    if model.contains("nomic-embed-text") && !model.contains("v2") { "search_query: " } else { "" }
}

impl Project {
    /// `root` is the project folder (the one holding `docqa/`, `index/`, `.env`).
    /// A real environment variable wins over the same name in `.env`, as in docqa.
    pub fn open(root: &Path) -> Project {
        let dotenv = std::fs::read_to_string(root.join(".env")).map(|t| parse_dotenv(&t)).unwrap_or_default();
        let get = |name: &str| -> Option<String> {
            std::env::var(name).ok().or_else(|| dotenv.get(name).cloned()).filter(|v| !v.trim().is_empty())
        };
        let resolve = |name: &str, default: &str| -> PathBuf {
            let raw = get(name).unwrap_or_else(|| default.to_string());
            let expanded = match raw.strip_prefix("~/") {
                Some(rest) => dirs::home_dir().map(|h| h.join(rest)).unwrap_or_else(|| PathBuf::from(&raw)),
                None => PathBuf::from(&raw),
            };
            if expanded.is_absolute() { expanded } else { root.join(expanded) }
        };
        let number = |name: &str, default: usize| get(name).and_then(|v| v.trim().parse().ok()).unwrap_or(default);

        let base = get("DOCQA_LLM_BASE_URL").unwrap_or_else(|| "http://localhost:11434/v1".into());
        let embed_model = std::env::var("DOCQA_EMBED_MODEL")
            .ok()
            .or_else(|| dotenv.get("DOCQA_EMBED_MODEL").cloned())
            .unwrap_or_else(|| "nomic-embed-text".into())
            .trim()
            .to_string();
        let query_prefix = std::env::var("DOCQA_EMBED_QUERY_PREFIX")
            .ok()
            .or_else(|| dotenv.get("DOCQA_EMBED_QUERY_PREFIX").cloned())
            .unwrap_or_else(|| default_query_prefix(&embed_model).to_string());
        let settings = ProjectSettings {
            embed_base_url: get("DOCQA_EMBED_BASE_URL").unwrap_or(base).trim_end_matches('/').to_string(),
            api_key: get("DOCQA_API_KEY").unwrap_or_else(|| "local".into()),
            embed_model,
            query_prefix,
            candidates: number("DOCQA_CANDIDATES", 20),
            top_k: number("DOCQA_TOP_K", 6),
            max_per_doc: number("DOCQA_MAX_PER_DOC", 3),
        };

        let users_file = resolve("DOCQA_USERS_FILE", "users.json");
        let users = std::fs::read_to_string(users_file)
            .ok()
            .and_then(|text| serde_json::from_str::<BTreeMap<String, User>>(&text).ok())
            .unwrap_or_default();

        Project {
            root: root.to_path_buf(),
            index_path: resolve("DOCQA_INDEX_DIR", "index").join("docs.db"),
            users,
            settings,
            questions_path: root.join("eval").join("questions.jsonl"),
        }
    }

    /// The groups a user belongs to. Unknown users get none, so they see
    /// only documents that are open to everyone.
    pub fn groups_of(&self, user: &str) -> Vec<String> {
        self.users.get(user).map(|u| u.groups.clone()).unwrap_or_default()
    }

    pub fn user_names(&self) -> Vec<String> {
        self.users.keys().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dotenv_drops_comments_and_quotes() {
        let env = parse_dotenv("# note\nDOCQA_TOP_K=4   # passages\nNAME=\"qwen: 27b\"\n\nbroken line\n");
        assert_eq!(env["DOCQA_TOP_K"], "4");
        assert_eq!(env["NAME"], "qwen: 27b");
        assert_eq!(env.len(), 2);
    }

    #[test]
    fn nomic_gets_its_query_prefix() {
        assert_eq!(default_query_prefix("nomic-embed-text"), "search_query: ");
        assert_eq!(default_query_prefix("nomic-embed-text-v2-moe"), "");
        assert_eq!(default_query_prefix("mxbai-embed-large"), "");
    }

    #[test]
    fn restricted_documents_need_a_shared_group() {
        let doc = Doc { groups: vec!["finance".into()], ..Default::default() };
        assert!(doc.readable_by(&["finance".into(), "management".into()]));
        assert!(!doc.readable_by(&["technicians".into()]));
        assert!(Doc::default().readable_by(&[]));
    }
}
