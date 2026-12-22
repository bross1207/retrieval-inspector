//! Question embeddings: fetched from the project's embedding server and kept
//! on disk, so a question is embedded once and every later run, eval and
//! sweep is instant and works with the server off.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

use serde_json::{Value, json};

/// Where the request goes and how the text is prepared. Taken from the project's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Endpoint {
    /// OpenAI-compatible base URL, e.g. `http://localhost:11434/v1`.
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    /// Put in front of each question (nomic-embed-text wants "search_query: ").
    pub query_prefix: String,
}

/// Scales a vector to length 1, so a dot product is the cosine similarity.
pub fn normalize(vector: &mut [f64]) {
    let length = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
    if length > 0.0 {
        vector.iter_mut().for_each(|x| *x /= length);
    }
}

/// One unit-length vector per text, in order. Blocking; call it off the UI thread.
pub fn fetch(endpoint: &Endpoint, texts: &[String]) -> Result<Vec<Vec<f64>>, String> {
    if endpoint.model.is_empty() {
        return Err("The project has no embedding model set (DOCQA_EMBED_MODEL).".into());
    }
    let agent = ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(3)))
            .timeout_global(Some(Duration::from_secs(120)))
            .http_status_as_error(false)
            .build(),
    );
    let url = format!("{}/embeddings", endpoint.base_url);
    let mut out = Vec::with_capacity(texts.len());
    for batch in texts.chunks(32) {
        let input: Vec<String> = batch.iter().map(|t| format!("{}{t}", endpoint.query_prefix)).collect();
        let body = json!({ "model": endpoint.model, "input": input });
        let mut response = agent
            .post(&url)
            .header("Content-Type", "application/json")
            .header("Authorization", &format!("Bearer {}", endpoint.api_key))
            .send(body.to_string())
            .map_err(|e| format!("Could not reach the embedding server at {}: {e}", endpoint.base_url))?;
        let status = response.status();
        let text = response.body_mut().read_to_string().map_err(|e| e.to_string())?;
        if !status.is_success() {
            let detail = serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|v| v["error"]["message"].as_str().or(v["error"].as_str()).map(str::to_string))
                .unwrap_or_else(|| text.chars().take(200).collect());
            return Err(format!("HTTP {} from {url}: {detail}", status.as_u16()));
        }
        let parsed: Value = serde_json::from_str(&text).map_err(|e| format!("Unexpected reply from {url}: {e}"))?;
        let mut rows: Vec<&Value> = parsed["data"].as_array().map(|a| a.iter().collect()).unwrap_or_default();
        rows.sort_by_key(|row| row["index"].as_u64().unwrap_or(0));
        if rows.len() != batch.len() {
            return Err(format!("{} returned {} vectors for {} texts", endpoint.model, rows.len(), batch.len()));
        }
        for row in rows {
            let mut vector: Vec<f64> =
                row["embedding"].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
            if vector.is_empty() {
                return Err(format!("{} returned an empty vector", endpoint.model));
            }
            normalize(&mut vector);
            out.push(vector);
        }
    }
    Ok(out)
}

/// Question vectors on disk, one file per model and prefix.
pub struct Cache {
    path: Option<PathBuf>,
    vectors: HashMap<String, Vec<f64>>,
}

fn file_name(endpoint: &Endpoint) -> String {
    let safe = |text: &str| -> String {
        text.trim().chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '_' }).collect()
    };
    let prefix = safe(endpoint.query_prefix.trim_end_matches([':', ' ']));
    if prefix.is_empty() { format!("questions-{}.json", safe(&endpoint.model)) } else { format!("questions-{}-{prefix}.json", safe(&endpoint.model)) }
}

impl Cache {
    /// `folder` of None keeps the cache in memory only.
    pub fn open(folder: Option<PathBuf>, endpoint: &Endpoint) -> Cache {
        let path = folder.map(|f| f.join(file_name(endpoint)));
        let vectors = path
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default();
        Cache { path, vectors }
    }

    /// The default folder: the platform's data folder for this app.
    pub fn default_folder() -> Option<PathBuf> {
        match std::env::var_os("RETRIEVAL_INSPECTOR_DATA") {
            Some(path) if !path.is_empty() => Some(path.into()),
            _ => dirs::data_dir().map(|d| d.join("retrieval-inspector")),
        }
    }

    pub fn get(&self, question: &str) -> Option<&Vec<f64>> {
        self.vectors.get(question)
    }

    pub fn all(&self) -> &HashMap<String, Vec<f64>> {
        &self.vectors
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    pub fn insert(&mut self, question: String, vector: Vec<f64>) {
        self.vectors.insert(question, vector);
    }

    pub fn clear(&mut self) {
        self.vectors.clear();
        self.save();
    }

    /// Writes the file. A failure is ignored: the cache is a convenience.
    pub fn save(&self) {
        let Some(path) = &self.path else { return };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(text) = serde_json::to_string(&self.vectors) {
            let _ = std::fs::write(path, text);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn endpoint() -> Endpoint {
        Endpoint {
            base_url: "http://127.0.0.1:9/v1".into(),
            api_key: "local".into(),
            model: "nomic-embed-text".into(),
            query_prefix: "search_query: ".into(),
        }
    }

    #[test]
    fn normalizing_gives_unit_length() {
        let mut v = vec![3.0, 4.0];
        normalize(&mut v);
        assert_eq!(v, vec![0.6, 0.8]);
    }

    #[test]
    fn cache_survives_a_restart_and_is_per_model() {
        let folder = std::env::temp_dir().join(format!("ri-cache-test-{}", std::process::id()));
        let mut cache = Cache::open(Some(folder.clone()), &endpoint());
        cache.insert("How hot?".into(), vec![0.6, 0.8]);
        cache.save();
        assert_eq!(Cache::open(Some(folder.clone()), &endpoint()).get("How hot?"), Some(&vec![0.6, 0.8]));
        let other = Endpoint { model: "mxbai-embed-large".into(), ..endpoint() };
        assert_eq!(Cache::open(Some(folder.clone()), &other).len(), 0);
        let _ = std::fs::remove_dir_all(folder);
    }

    #[test]
    fn an_unreachable_server_is_an_error_not_a_panic() {
        let error = fetch(&endpoint(), &["hello".into()]).unwrap_err();
        assert!(error.contains("Could not reach"), "{error}");
    }
}
