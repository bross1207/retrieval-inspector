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

fn pointer_frame(ctx: &egui::Context, app: &mut InspectorApp, events: Vec<egui::Event>) {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0))),
        events,
        ..Default::default()
    };
    let mut frame = eframe::Frame::_new_kittest();
    let mut output = ctx.run_ui(input, |ui| eframe::App::ui(app, ui, &mut frame));
    output.textures_delta.clear();
}

/// Clicks a point and says which passage that selected, if any.
fn click_selects(ctx: &egui::Context, app: &mut InspectorApp, pos: egui::Pos2) -> Option<usize> {
    let button = |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE };
    app.clear_selection();
    pointer_frame(ctx, app, vec![egui::Event::PointerMoved(pos)]);
    pointer_frame(ctx, app, vec![button(true)]);
    pointer_frame(ctx, app, vec![button(false)]);
    pointer_frame(ctx, app, vec![]);
    app.selected()
}

/// A row in the Query tab's two lists must take a click anywhere along it,
/// on its text as much as between it. Text that can be selected with the
/// mouse claims the pointer, which once left rows clickable only in the gaps
/// between words.
#[test]
fn a_result_row_takes_a_click_anywhere_along_it() {
    let ctx = egui::Context::default();
    let mut app = app(&ctx);
    app.ask("What torque should the yaw brake caliper bolts be tightened to?".into(), "tech".into());
    app.tab = Tab::Query;
    frame(&ctx, &mut app);
    frame(&ctx, &mut app);

    // The two lists sit side by side in a 1440-point window; these spans are
    // inside each one, clear of its edges.
    for (list, from, to) in [("left", 670.0, 1024.0), ("right", 1050.0, 1416.0)] {
        // Find the rows by going down the middle of the list.
        let middle = (from + to) / 2.0;
        let mut rows: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut y = 200.0;
        while y < 640.0 {
            if let Some(passage) = click_selects(&ctx, &mut app, egui::pos2(middle, y)) {
                match rows.last_mut() {
                    Some((last, ys)) if *last == passage => ys.push(y),
                    _ => rows.push((passage, vec![y])),
                }
            }
            y += 6.0;
        }
        assert!(rows.len() >= 6, "the {list} list shows {} rows that take a click down its middle", rows.len());

        // Then cross the first few rows through the middle, where the text is.
        // Every frame redraws the whole tab, so this stays a sample.
        for (passage, ys) in rows.iter().take(3) {
            let y = ys[ys.len() / 2];
            let mut dead = Vec::new();
            let mut x = from;
            while x <= to {
                if click_selects(&ctx, &mut app, egui::pos2(x, y)) != Some(*passage) {
                    dead.push(x);
                }
                x += 6.0;
            }
            assert!(dead.is_empty(), "in the {list} list the row for passage {passage} (y={y}) ignores a click at x = {dead:?}");
        }
    }
}
