//! Draws every tab without a window, to catch panics and state that fails
//! to update. It cannot check how anything looks.

use std::path::PathBuf;

use eframe::egui;
use retrieval_inspector::app::{Config, InspectorApp, Tab};
use retrieval_inspector::retrieve::{Method, Mode};
use serde_json::Value;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures")
}

fn frame(ctx: &egui::Context, app: &mut InspectorApp) {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0))),
        ..Default::default()
    };
    let mut frame = eframe::Frame::_new_kittest();
    let mut output = ctx.run_ui(input, |ui| eframe::App::ui(app, ui, &mut frame));
    // Nothing paints these; say so, or egui treats dropping them as a mistake.
    output.textures_delta.clear();
}

fn app(ctx: &egui::Context) -> InspectorApp {
    // Keep the test away from the real Runboard folder.
    unsafe { std::env::set_var("RUNBOARD_DIR", fixtures().join("no-runs")) };
    let config = Config { project: Some(fixtures().join("project")), ..Config::default() };
    let mut app = InspectorApp::new(ctx, config);
    let reference: Value = serde_json::from_str(&std::fs::read_to_string(fixtures().join("reference.json")).unwrap()).unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let vector = case["qvec"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        app.remember_vector(case["question"].as_str().unwrap(), vector);
    }
    app
}

#[test]
fn every_tab_draws_and_settings_reach_the_results() {
    let ctx = egui::Context::default();
    let mut app = app(&ctx);
    assert_eq!(app.index().map(|i| i.chunks.len()), Some(39));

    for tab in [Tab::Query, Tab::Map, Tab::Chunks, Tab::Evals] {
        app.tab = tab;
        frame(&ctx, &mut app);
        frame(&ctx, &mut app);
    }
    assert!(app.result().is_none(), "no question asked yet");
    let summary = app.eval_summary().expect("evals ran").clone();
    assert_eq!(summary.cases, 32);
    assert_eq!(summary.without_vector, 0);

    app.ask("What torque should the yaw brake caliper bolts be tightened to?".into(), "tech".into());
    app.select(4);
    for tab in [Tab::Query, Tab::Map, Tab::Chunks, Tab::Evals] {
        app.tab = tab;
        frame(&ctx, &mut app);
        frame(&ctx, &mut app);
    }
    let found = app.result().expect("question was searched");
    assert_eq!(found.mode_used, Some(Mode::Hybrid));
    assert_eq!(found.chosen.len(), 6);

    // Changing a setting recomputes the question and the evals on the next frame.
    app.params_mut().top_k = 2;
    app.params_mut().method = Method::ScoreBlend;
    app.params_mut().mode = Mode::Keyword;
    app.tab = Tab::Evals;
    frame(&ctx, &mut app);
    assert_eq!(app.result().unwrap().mode_used, Some(Mode::Keyword));
    assert!(app.result().unwrap().chosen.len() <= 3, "top 2 plus at most one amendment");
    assert_ne!(app.eval_summary().unwrap(), &summary);
}

#[test]
fn a_missing_project_shows_a_message_instead_of_failing() {
    let ctx = egui::Context::default();
    unsafe { std::env::set_var("RUNBOARD_DIR", fixtures().join("no-runs")) };
    let config = Config { project: Some(fixtures().join("does-not-exist")), ..Config::default() };
    let mut app = InspectorApp::new(&ctx, config);
    assert!(app.index().is_none());
    for tab in [Tab::Query, Tab::Map, Tab::Chunks, Tab::Evals] {
        app.tab = tab;
        frame(&ctx, &mut app);
    }
}
