//! Holds this app to docqa's own results.
//!
//! `tests/fixtures/reference.json` was produced by running docqa's Python
//! code (bm25.py, retrieve.py, evaluate.py) over the index in
//! `tests/fixtures/project`, for all 32 golden questions, three modes and
//! three combinations of settings, with a made-up query vector per question
//! so no embedding model is needed. If these pass, the ranks this app shows
//! are the ranks docqa computes.

use std::path::PathBuf;

use retrieval_inspector::evals::{self, Case};
use retrieval_inspector::index::{Index, Project};
use retrieval_inspector::retrieve::{self, Mode, Params, Status};
use retrieval_inspector::tokenize::tokenize;
use serde_json::Value;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures")
}

fn load() -> (Project, Index, Vec<Case>, Value) {
    let project = Project::open(&fixtures().join("project"));
    let index = Index::load(&project.index_path).expect("fixture index loads");
    let cases = evals::load_cases(&project.questions_path).expect("fixture questions load");
    let reference: Value = serde_json::from_str(&std::fs::read_to_string(fixtures().join("reference.json")).unwrap()).unwrap();
    (project, index, cases, reference)
}

fn strings(value: &Value) -> Vec<String> {
    value.as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect()
}

#[test]
fn index_loads_as_docqa_sees_it() {
    let (project, index, cases, _) = load();
    assert_eq!(index.chunks.len(), 39);
    assert_eq!(index.docs.len(), 12);
    assert!(index.has_vectors());
    assert_eq!(index.dimensions(), 768);
    assert_eq!(index.embed_model(), "nomic-embed-text");
    assert_eq!(cases.len(), 32);
    assert_eq!(project.groups_of("manager"), vec!["technicians", "management"]);
    assert!(project.groups_of("nobody").is_empty());
    // Vectors are unit length, so a chunk's similarity with itself is 1.
    assert!((index.similarity(3, 3) - 1.0).abs() < 1e-5);
}

#[test]
fn tokenizer_matches_python() {
    let (_, _, _, reference) = load();
    for sample in reference["tokens"].as_array().unwrap() {
        let text = sample["text"].as_str().unwrap();
        for (key, ocr) in [("doc", true), ("query", false)] {
            let mut mine = tokenize(text, ocr);
            mine.sort();
            assert_eq!(mine, strings(&sample[key]), "tokenize({text:?}, ocr={ocr})");
        }
    }
}

#[test]
fn keyword_scores_match_python() {
    let (_, index, _, reference) = load();
    for case in reference["cases"].as_array().unwrap() {
        let mine = index.bm25.scores(case["question"].as_str().unwrap());
        let theirs = case["bm25"].as_array().unwrap();
        assert_eq!(mine.len(), theirs.len());
        for (position, (a, b)) in mine.iter().zip(theirs).enumerate() {
            let b = b.as_f64().unwrap();
            assert!((a - b).abs() < 1e-9, "{}: chunk {position}: {a} vs {b}", case["id"]);
        }
    }
}

#[test]
fn retrieval_and_eval_scoring_match_python() {
    let (project, index, cases, reference) = load();
    let mut compared = 0;
    for (case, expected) in cases.iter().zip(reference["cases"].as_array().unwrap()) {
        assert_eq!(case.id, expected["id"].as_str().unwrap());
        let query: Vec<f64> = expected["qvec"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let groups = project.groups_of(&case.user);
        for (key, want) in expected["modes"].as_object().unwrap() {
            let parts: Vec<&str> = key.split('/').collect();
            let params = Params {
                mode: match parts[0] {
                    "hybrid" => Mode::Hybrid,
                    "keyword" => Mode::Keyword,
                    _ => Mode::Vector,
                },
                candidates: parts[1].parse().unwrap(),
                top_k: parts[2].parse().unwrap(),
                max_per_doc: parts[3].parse().unwrap(),
                ..Params::default()
            };
            let context = format!("{} [{key}]", case.id);
            let found = retrieve::search(&index, &case.question, Some(&query), &groups, &params);
            let want_chosen = want["chosen"].as_array().unwrap();
            let mine: Vec<_> = found.chosen_hits().collect();
            assert_eq!(mine.len(), want_chosen.len(), "{context}: number of passages");
            for (hit, row) in mine.iter().zip(want_chosen) {
                assert_eq!(index.chunks[hit.chunk].id, row[0].as_str().unwrap(), "{context}: order");
                assert!((hit.score - row[1].as_f64().unwrap()).abs() < 1e-12, "{context}: score of {}", row[0]);
                assert_eq!(hit.keyword_rank as u64, row[2].as_u64().unwrap(), "{context}: keyword rank of {}", row[0]);
                assert_eq!(hit.vector_rank as u64, row[3].as_u64().unwrap(), "{context}: vector rank of {}", row[0]);
                let note = match &hit.status {
                    Status::Amendment(note) => format!("added: {note}"),
                    _ => String::new(),
                };
                assert_eq!(note, row[4].as_str().unwrap(), "{context}: note on {}", row[0]);
            }
            let result = evals::run_case(&index, &project, case, Some(&query), &params);
            assert_eq!(result.failures, strings(&want["failures"]), "{context}: failures");
            assert_eq!(result.rank as u64, want["rank"].as_u64().unwrap(), "{context}: rank");
            compared += 1;
        }
    }
    assert_eq!(compared, 32 * 9);
}

#[test]
fn restricted_documents_never_reach_a_ranking() {
    let (project, index, _, reference) = load();
    let expected = &reference["cases"].as_array().unwrap()[0];
    let query: Vec<f64> = expected["qvec"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let contract = "contracts/service-agreement-summary.pdf";
    let all = Params { candidates: 1000, top_k: 1000, max_per_doc: 1000, ..Params::default() };
    let question = "annual fee service agreement availability guarantee";

    let tech = retrieve::search(&index, question, Some(&query), &project.groups_of("tech"), &all);
    assert!(tech.hidden_docs.contains(contract));
    for (chunk, _) in tech.keyword_all.iter().chain(&tech.vector_all) {
        assert_ne!(index.chunks[*chunk].doc_id, contract);
    }

    let manager = retrieve::search(&index, question, Some(&query), &project.groups_of("manager"), &all);
    assert!(manager.hidden_docs.is_empty());
    assert_eq!(index.chunks[manager.keyword_all[0].0].doc_id, contract);
}

#[test]
fn superseded_documents_stay_out_unless_asked_for() {
    let (project, index, _, _) = load();
    let groups = project.groups_of("tech");
    let keyword = Params { mode: Mode::Keyword, candidates: 1000, top_k: 1000, max_per_doc: 1000, ..Params::default() };
    let old = "manuals/old/T3-maintenance-manual-rev-B.pdf";
    let current = retrieve::search(&index, "yaw brake caliper bolt torque", None, &groups, &keyword);
    assert!(current.superseded_docs.contains(old));
    assert!(current.keyword_all.iter().all(|(c, _)| index.chunks[*c].doc_id != old));
    let with_old = Params { include_superseded: true, ..keyword };
    let everything = retrieve::search(&index, "yaw brake caliper bolt torque", None, &groups, &with_old);
    assert!(everything.keyword_all.iter().any(|(c, _)| index.chunks[*c].doc_id == old));
}

#[test]
fn no_query_vector_falls_back_to_keyword() {
    let (project, index, _, _) = load();
    let found = retrieve::search(&index, "gearbox oil", None, &project.groups_of("tech"), &Params::default());
    assert!(found.fell_back_to_keyword);
    assert_eq!(found.mode_used, Some(Mode::Keyword));
    assert!(found.vector_all.is_empty());
    assert!(!found.chosen.is_empty());
}

/// The case that started this app: one method ranks the right passage first
/// by a wide margin, the other never lists it, and with half the corpus as
/// candidates rank fusion buries it. Score floors bring it back.
#[test]
fn score_floors_rescue_a_passage_only_one_method_finds() {
    let (project, index, _, _) = load();
    let groups = project.groups_of("tech");
    let question = "How hot can the transmission lubricant get before the machine stops itself?";
    let target = index.chunks.iter().position(|c| c.section.ends_with("5.2 Temperature limits")).expect("the 90 °C passage");
    // Stand in for the embedding: a vector close to the target passage itself.
    let mut query: Vec<f64> = index.vectors[target].iter().map(|x| *x as f64).collect();
    for (slot, other) in query.iter_mut().zip(&index.vectors[0]) {
        *slot += 0.05 * *other as f64;
    }
    retrieval_inspector::embed::normalize(&mut query);

    let plain = retrieve::search(&index, question, Some(&query), &groups, &Params::default());
    assert_eq!(plain.vector_rank_of(target), Some(1));
    assert_eq!(plain.keyword_rank_of(target), None, "no query word is in the passage");

    let floored = Params { keyword_floor: 0.5, vector_margin: 0.1, ..Params::default() };
    let rescued = retrieve::search(&index, question, Some(&query), &groups, &floored);
    assert!(rescued.keyword_used < plain.keyword_used);
    assert!(rescued.vector_used < plain.vector_used);
    let position = rescued.chosen_hits().position(|hit| hit.chunk == target).expect("selected");
    assert!(position <= 1, "selected at position {position}");
}

#[test]
fn eval_summary_counts_what_docqa_counts() {
    let (project, index, cases, _) = load();
    let keyword = Params { mode: Mode::Keyword, ..Params::default() };
    let (results, summary) = evals::run(&index, &project, &cases, &Default::default(), &keyword);
    assert_eq!(results.len(), 32);
    assert_eq!(summary.cases, 32);
    assert_eq!(summary.restricted_leaks, 0);
    assert_eq!(summary.superseded_returned, 0);
    let scored = results.iter().filter(|r| r.scored).count();
    let hits = results.iter().filter(|r| r.scored && r.rank > 0).count();
    assert!((summary.hit_rate.unwrap() - hits as f64 / scored as f64).abs() < 1e-12);
    let total: usize = summary.by_tag.values().map(|(_, t)| t).sum();
    assert_eq!(total, cases.iter().map(|c| c.tags.len().max(1)).sum::<usize>());
    // Asking for hybrid with no vectors is reported, not silently scored as hybrid.
    let (_, hybrid) = evals::run(&index, &project, &cases, &Default::default(), &Params::default());
    assert_eq!(hybrid.without_vector, 32);
}

#[test]
fn sweeping_candidates_changes_the_outcome() {
    let (project, index, cases, reference) = load();
    let vectors = reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let q = c["qvec"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            (c["question"].as_str().unwrap().to_string(), q)
        })
        .collect();
    let points = evals::sweep(&index, &project, &cases, &vectors, &Params::default(), evals::Sweep::Candidates);
    assert_eq!(points.len(), 39);
    assert!(points.iter().all(|p| (0.0..=1.0).contains(&p.hit_rate) && (0.0..=1.0).contains(&p.mrr)));
    assert!(points.iter().any(|p| p.hit_rate != points[0].hit_rate), "hit rate should move with candidates");
}
