# Retrieval Inspector

A desktop app for taking a retrieval pipeline apart: for one question, what
keyword search ranked, what vector search ranked, how the two lists were
fused, which passages reached the model, and why. Written in Rust with
[egui](https://github.com/emilk/egui).

It opens the index a `docqa` project builds (`~/AI_PROD/messy_docs_retrieval`)
and re-runs retrieval itself, so you can change a setting and watch the
ranking and the eval scores move. It never changes the project.

| | |
|---|---|
| [Run](#run) | first start, Mac app |
| [The four tabs](#the-four-tabs) | what each shows and how to read it |
| [A worked example](#a-worked-example) | the question that prompted this app |
| [Settings](#settings) | which are docqa's and which are experiments |
| [How it fits with Runboard and Ollama Dash](#how-it-fits-with-runboard-and-ollama-dash) | |
| [Using it with another project](#using-it-with-another-project) | |
| [What it does not do](#what-it-does-not-do) | |

## Run

    cargo run --release

It opens `~/AI_PROD/messy_docs_retrieval` if that exists, otherwise the last
project you opened. The project needs an index: run `make ingest` there
first. The first build takes a few minutes.

    cargo run --release -- ~/AI_PROD/messy_docs_retrieval \
        --question "How hot can the transmission lubricant get before the machine stops itself?"
    cargo run --release -- --tab evals
    cargo test

To embed a question you have not asked before, the app calls the project's
embedding server (Ollama, with the model the index was built with). Each
question's embedding is saved, so it is fetched once. With the server off,
saved questions still work in full and new ones fall back to keyword search,
with a notice.

### Build a Mac app

    bash scripts/bundle-macos.sh             # builds target/release/bundle/Retrieval Inspector.app
    bash scripts/bundle-macos.sh --install   # also copies it into /Applications

Same script as Runboard and Ollama Dash, including `--release` for signing.
An app opened from Finder does not see variables set in your shell.

## The four tabs

The settings panel on the left belongs to Query and Evals. Every change
applies at once to both.

### Query

Type a question, or pick one from **Eval questions** or **Recent** (questions
found in the project's Runboard traces).

- **Keyword search looks for**: the question after docqa's tokenizer, each
  word with the number of passages that contain it. A word in red is in no
  passage at all, so only vector search can match it.
- **Keyword (BM25)**, **Vector (cosine)**, **After fusion**: the three
  rankings side by side. Grey rows did not make it into the next stage.
  In the fused list, `K` and `V` are the passage's rank on each list, ✔ means
  handed to the model, ⊘ means dropped by the per-document cap, ＋ means added
  because it amends a selected passage.
- **★** marks passages from the document an eval case expects, and a sentence
  above the lists says whether it was retrieved and, if not, at which stage
  it was lost.
- Click any passage for its text and its score broken down: which query
  words matched and what each contributed, its similarity and the gap to the
  runner-up, the fusion arithmetic, and its nearest passages.

### Map

Every passage's embedding flattened to 2D, coloured by document, with the
question placed among them (diamond), lines to its top vector hits, and
green rings on the passages handed to the model.

The flattening is principal component analysis: it keeps the two directions
in which the passages differ most. The header says what share of the spread
that is. Use the map for layout (which documents cluster, where a question
lands), never for exact distances; those are in the Query tab.

### Chunks

How each document was cut up. The left side lists documents with their
status (superseded, duplicate, restricted, amended, warnings) and a histogram
of passage lengths. The right side shows one document's passages in order.

- **Show what is indexed** switches to `search_text`: the passage with its
  title and section path in front, which is what keyword search and the
  embedding model actually get.
- **Show keyword tokens** lists the words a passage can be found by,
  including the corrected forms of likely OCR mistakes.

### Evals

The project's `eval/questions.jsonl`, scored for retrieval exactly as
`python -m docqa eval retrieval` scores it, under the current settings.

- **Hit rate, MRR, leaks, superseded returned** with docqa's targets.
- **Per case**: where the expected document sat in the keyword ranking, the
  vector ranking, after fusion, and among the documents handed to the model.
  Reading across a row shows which stage lost it. Click a row to open the
  question in the Query tab.
- **Compare**: pin the current result as a baseline, change settings, and see
  which cases were fixed, broke, or moved.
- **Sweep one setting**: hit rate and MRR across a range of one setting with
  the rest held. The eval set is small; the note under the chart says how
  many points one question is worth.

## A worked example

Ask: *How hot can the transmission lubricant get before the machine stops
itself?* The answer is in the manual, section 5.2, which says "gearbox oil".

1. The word strip shows `transmission (0)`: keyword search cannot find it.
2. The vector list has section 5.2 first, well ahead of second place.
3. The keyword list is topped by the high-wind runbook, whose section is
   titled "When the turbine stops itself".
4. After fusion, section 5.2 is below the cut. Click it: its fusion score is
   `1 / (60 + 1)` from one list and nothing from the other, while passages
   that are mediocre on both lists score higher.
5. With 20 candidates per method and 39 passages in the index, half the
   corpus is on each list, so being on both means little. Lower
   **candidates** and section 5.2 climbs into the selection.
6. Open **Evals**, pin the baseline, and move the same slider to see what
   else that change does. The sweep chart shows the whole range at once.

## Settings

| Setting | docqa has it | Meaning |
|---|---|---|
| Search: hybrid, keyword, vector | `--mode` | Which methods run. |
| Candidates | `DOCQA_CANDIDATES` | Passages each method hands to fusion. |
| To the model | `DOCQA_TOP_K` | Passages selected. |
| Per document | `DOCQA_MAX_PER_DOC` | Cap on passages from one document. |
| Include superseded | `--include-superseded` | Search old revisions too. |
| RRF constant k | fixed at 60 | Small k makes top ranks worth much more than lower ones. |
| Keyword and vector weight | no | Tilt fusion toward one method. |
| Keyword floor | no | Drop keyword candidates scoring below a share of the best. |
| Vector margin | no | Drop vector candidates more than a distance below the best. |
| Score blend | no | Fuse rescaled scores instead of ranks, so a wide lead survives. |

When the settings are ones docqa can run, the panel shows the `.env` lines
to copy. When they are not, it says so: those are experiments, and one that
helps is a change to make in `docqa/retrieve.py`.

## How it fits with Runboard and Ollama Dash

| App | Answers | Gets its data from |
|---|---|---|
| Runboard | What did this run do, and how did the evals score? | Events the project emits (`~/.runboard/runs`) |
| Ollama Dash | How fast is the model, and what is the machine doing? | Ollama, and its own proxy |
| Retrieval Inspector | Why did retrieval return this, and what would change it? | The project's index file |

This app uses no emitter. A trace records what one run did with one set of
settings, and keeps the top few hits. To replay with different settings the
app needs every passage and vector, so it reads the index and computes the
rankings itself. It reads Runboard's run files for one thing only: the list
of recent questions.

The rankings are docqa's, not an approximation. `tests/parity.rs` checks the
tokenizer, the keyword scores, and the selected passages with their ranks
and scores against docqa's own Python output, for all 32 eval questions in
three modes and three combinations of settings.

## Using it with another project

The app opens any folder that holds `index/docs.db` in the format described
in [INDEX_FORMAT.md](INDEX_FORMAT.md): one SQLite file with documents,
passages and vectors. That document includes a 20-line writer, and a table
of which parts of the scoring are docqa's own (the keyword tokenizer above
all), so you know what another project must match for the ranks shown here
to be the ranks it produces.

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `RETRIEVAL_INSPECTOR_PROJECT` | last opened, then `~/AI_PROD/messy_docs_retrieval` | Project to open. A folder on the command line wins. |
| `RETRIEVAL_INSPECTOR_DATA` | platform data folder | Saved question embeddings and the last-opened project. |
| `RUNBOARD_DIR` | `~/.runboard/runs` | Where recent questions are read from. |

The project's own `.env` supplies the embedding server, model and starting
settings; INDEX_FORMAT.md lists the keys.

## Layout

| File | What it does |
|---|---|
| `src/main.rs` | Command line, window. |
| `src/index.rs` | Reads the index and the project files around it. |
| `src/tokenize.rs`, `src/bm25.rs` | Keyword search, ported from `docqa/bm25.py`, with per-word explanations. |
| `src/retrieve.rs` | The pipeline stage by stage; docqa's behaviour by default, plus the experimental settings. |
| `src/evals.rs` | Eval scoring, summaries and sweeps. |
| `src/embed.rs` | Question embeddings and their on-disk cache. |
| `src/pca.rs` | The 2D projection for the map. |
| `src/recent.rs` | Recent questions from Runboard traces. |
| `src/app/` | The UI: `mod.rs` (state, top bar, settings), one file per tab. |
| `tests/parity.rs` | This app against docqa's output. |
| `tests/ui_smoke.rs` | Draws every tab without a window. |
| `tests/fixtures/` | A copy of the sample index, and `reference.json` from docqa. |
| `tools/make_reference.py` | Rebuilds those fixtures from the docqa project. |
| `INDEX_FORMAT.md` | The index format, for other projects. |

## What it does not do

- **No answers.** It stops at the passages handed to the model. Whether the
  model then answers well is what `docqa eval answers` and Runboard are for.
- **No reranker and no query rewriting**, since docqa has neither. They are
  the natural next experiments to add here.
- **Not for large indexes.** Everything is held in memory and every setting
  change re-scores all eval questions. Fine for a few thousand passages.
- **The map is approximate**, as described above.
- **Fixtures go stale.** `tests/fixtures` is a snapshot. If docqa's tokenizer,
  retrieval or sample corpus changes, the parity tests will (correctly) fail
  until this app is brought back in line. `tools/make_reference.py` rebuilds
  the snapshot from docqa; its header says how to run it.
- **Not yet run on a Mac or against a live embedding server.** It was built
  and tested on Linux: the engine against docqa's output, the UI under a
  virtual display with stand-in question vectors. Embedding through Ollama
  uses the same request docqa makes but has only been tested for the
  "server unreachable" case.

## Ideas to extend

- A reranker stage, with its own column
- Query rewriting, showing the rewritten query beside the original
- Chunking experiments: re-cut a document with a different size and compare
- An event-based input for projects whose search cannot be reproduced here
- Export a comparison (baseline against current) as a Runboard eval run
