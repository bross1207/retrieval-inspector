//! Questions already asked of the project, read from its Runboard traces
//! (`~/.runboard/runs/*.jsonl`), so a run seen in Runboard can be re-examined
//! here without retyping it. Only the first line of each file is read.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use serde_json::Value;

/// The solution name docqa reports under.
pub const SOLUTION: &str = "docs-retrieval";

#[derive(Clone, Debug, PartialEq)]
pub struct Asked {
    pub question: String,
    pub user: String,
}

pub fn runs_folder() -> Option<PathBuf> {
    match std::env::var_os("RUNBOARD_DIR") {
        Some(path) if !path.is_empty() => Some(path.into()),
        _ => dirs::home_dir().map(|home| home.join(".runboard").join("runs")),
    }
}

/// A run's question, if the run is a single question asked of docqa.
fn question_of(first_line: &str) -> Option<Asked> {
    let event: Value = serde_json::from_str(first_line).ok()?;
    if event["kind"] != "run.start" || event["solution"] != SOLUTION || event["run_type"] != "agent" {
        return None;
    }
    let attrs = &event["attrs"];
    // Ingest runs are agent runs too; a question has a user and a mode.
    let user = attrs["user"].as_str()?;
    attrs["mode"].as_str()?;
    let question = event["title"].as_str()?.trim();
    (!question.is_empty()).then(|| Asked { question: question.to_string(), user: user.to_string() })
}

/// The most recent distinct questions, newest first.
pub fn questions(folder: &Path, limit: usize) -> Vec<Asked> {
    let Ok(entries) = std::fs::read_dir(folder) else { return Vec::new() };
    // Run ids start with a UTC timestamp, so names sort by start time.
    let mut names: Vec<PathBuf> =
        entries.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "jsonl")).collect();
    names.sort();
    let mut out: Vec<Asked> = Vec::new();
    for path in names.iter().rev().take(400) {
        let Ok(file) = std::fs::File::open(path) else { continue };
        let mut line = String::new();
        if BufReader::new(file).read_line(&mut line).is_err() {
            continue;
        }
        if let Some(asked) = question_of(&line) {
            if !out.contains(&asked) {
                out.push(asked);
                if out.len() == limit {
                    break;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_questions_and_skips_other_runs() {
        let folder = std::env::temp_dir().join(format!("ri-recent-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let start = |title: &str, solution: &str, run_type: &str, attrs: &str| {
            format!(
                r#"{{"v":1,"ts":"2026-12-22T16:56:46.000Z","run":"r","kind":"run.start","run_type":"{run_type}","solution":"{solution}","title":"{title}","attrs":{attrs}}}"#
            )
        };
        let ask = r#"{"user":"tech","mode":"hybrid"}"#;
        std::fs::write(folder.join("20261222-100000-aaaa.jsonl"), start("Old question?", SOLUTION, "agent", ask)).unwrap();
        std::fs::write(folder.join("20261222-110000-bbbb.jsonl"), start("Ingest corpus", SOLUTION, "agent", r#"{"corpus":"c"}"#)).unwrap();
        std::fs::write(folder.join("20261222-120000-cccc.jsonl"), start("Eval", SOLUTION, "eval", ask)).unwrap();
        std::fs::write(folder.join("20261222-130000-dddd.jsonl"), start("Other app", "quality-investigator", "agent", ask)).unwrap();
        std::fs::write(folder.join("20261222-140000-eeee.jsonl"), start("New question?", SOLUTION, "agent", r#"{"user":"manager","mode":"vector"}"#) + "\n{\"more\":1}\n").unwrap();
        std::fs::write(folder.join("20261222-150000-ffff.jsonl"), start("Old question?", SOLUTION, "agent", ask)).unwrap();
        std::fs::write(folder.join("20261222-160000-gggg.jsonl"), "not json\n").unwrap();

        let found = questions(&folder, 10);
        assert_eq!(
            found,
            vec![
                Asked { question: "Old question?".into(), user: "tech".into() },
                Asked { question: "New question?".into(), user: "manager".into() },
            ]
        );
        assert!(questions(&folder.join("missing"), 10).is_empty());
        let _ = std::fs::remove_dir_all(folder);
    }
}
