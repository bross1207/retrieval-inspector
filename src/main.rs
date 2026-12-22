// Don't open a console window alongside the app on Windows release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;

use eframe::egui;
use retrieval_inspector::app::{Config, InspectorApp, Tab};
use retrieval_inspector::embed::Cache;

const USAGE: &str = "\
Usage: retrieval-inspector [PROJECT] [--question TEXT] [--user NAME] [--passage ID]
                           [--tab query|map|chunks|evals]

  PROJECT          a docqa project folder (the one holding index/ and .env).
                   Default: $RETRIEVAL_INSPECTOR_PROJECT, then the last project
                   opened, then ~/AI_PROD/messy_docs_retrieval.
  --question TEXT  ask this as soon as the window opens
  --user NAME      who is asking (default: tech)
  --passage ID     select this passage, by its id in the index
                   (for example 'runbooks/high-wind-shutdown.md#2')
  --tab NAME       the tab to start on

  $RETRIEVAL_INSPECTOR_DATA  where saved question embeddings and the last-opened
                             project are kept (default: the platform's data folder)
";

fn config() -> Result<Config, String> {
    let mut config = Config { data_dir: Cache::default_folder(), ..Config::default() };
    let mut user = String::new();
    let mut question = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().ok_or(format!("{name} needs a value"));
        match arg.as_str() {
            "-h" | "--help" => return Err(String::new()),
            "--question" => question = Some(value("--question")?),
            "--user" => user = value("--user")?,
            "--passage" => config.passage = Some(value("--passage")?),
            "--tab" => {
                let name = value("--tab")?;
                config.tab = Some(Tab::from_name(&name).ok_or(format!("unknown tab {name:?}"))?);
            }
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            path => config.project = Some(PathBuf::from(path)),
        }
    }
    if config.project.is_none() {
        config.project = std::env::var_os("RETRIEVAL_INSPECTOR_PROJECT").filter(|p| !p.is_empty()).map(PathBuf::from);
    }
    config.question = question.map(|q| (q, user));
    Ok(config)
}

/// The app icon, embedded in the binary so it shows in the Dock while running.
fn app_icon() -> egui::IconData {
    eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon-256.png")).expect("assets/icon-256.png is a valid PNG")
}

fn main() -> eframe::Result {
    let config = match config() {
        Ok(config) => config,
        Err(problem) => {
            if !problem.is_empty() {
                eprintln!("{problem}\n");
            }
            eprint!("{USAGE}");
            std::process::exit(if problem.is_empty() { 0 } else { 2 });
        }
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Retrieval Inspector")
            .with_icon(app_icon())
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([1100.0, 680.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Retrieval Inspector",
        options,
        Box::new(move |cc| Ok(Box::new(InspectorApp::new(&cc.egui_ctx, config)))),
    )
}
