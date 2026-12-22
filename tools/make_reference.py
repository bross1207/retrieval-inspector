"""Rebuilds the parity fixtures from docqa itself.

Run it from the docqa project folder, after `make ingest`:

    cd ~/AI_PROD/messy_docs_retrieval
    uv run python ~/dev/retrieval-inspector/tools/make_reference.py

It copies the project's index, users and questions into tests/fixtures/project
and writes tests/fixtures/reference.json: for every eval question, docqa's
keyword scores and what docqa's retrieval selects in three modes and three
combinations of settings. Each question gets a made-up query vector, so no
embedding model is needed; the point is to compare the two implementations
on the same inputs, not to measure retrieval quality.

Do this when docqa's tokenizer, retrieval or sample corpus changes. Then
run `cargo test` here. A failure means this app no longer matches docqa.
"""
import json
import os
import random
import shutil
import sys
from pathlib import Path

os.environ["DOCQA_RUNBOARD"] = "0"
sys.path.insert(0, ".")
from docqa import config, evaluate, retrieve  # noqa: E402
from docqa.bm25 import tokenize  # noqa: E402
from docqa.llm import normalize  # noqa: E402
from docqa.store import Index  # noqa: E402

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
SETTINGS = ((20, 6, 3), (6, 6, 3), (10, 4, 1))      # candidates, top k, max per document
TOKEN_SAMPLES = [
    "Gearb0x oi1 sump temperat ure, recornmended T-14 / SB-2025-03; YB-2210-W pads·bolts 450 N·m (b1ade) class's 0.8kg x3",
    "How hot can the transmission lubricant get before the machine stops itself?",
]


class Stub:
    """Stands in for the embedding client: returns the vector it was given."""
    q = None

    def embed(self, texts, kind="document", batch=32):
        return [self.q]


def main():
    settings = config.load()
    index = Index.load(settings.index_path)
    if not index.has_vectors:
        sys.exit("The index has no vectors. Run ingest with an embedding model first.")
    rng = random.Random(7)
    client = Stub()
    out = {"tokens": [{"text": t, "doc": sorted(tokenize(t)), "query": sorted(tokenize(t, ocr=False))}
                      for t in TOKEN_SAMPLES],
           "cases": []}
    for case in evaluate.load_questions():
        picks = rng.sample(range(len(index.chunks)), 3)
        mixed = [sum(index.vectors[p][d] for p in picks) + rng.gauss(0, 0.02) for d in range(len(index.vectors[0]))]
        client.q = normalize(mixed)
        user = case.get("user", "tech")
        row = {"id": case["id"], "question": case["question"], "user": user, "qvec": client.q,
               "bm25": index.bm25.scores(case["question"]), "modes": {}}
        for mode in retrieve.MODES:
            for candidates, top_k, per_doc in SETTINGS:
                settings.candidates, settings.top_k, settings.max_per_doc = candidates, top_k, per_doc
                hits = retrieve.search(index, client, settings, case["question"], settings.groups_of(user), mode)
                failures, rank = evaluate.retrieval_failures(index, case, hits)
                row["modes"][f"{mode}/{candidates}/{top_k}/{per_doc}"] = {
                    "chosen": [[h.chunk.id, h.score, h.keyword_rank, h.vector_rank, h.note] for h in hits],
                    "failures": failures, "rank": rank}
        out["cases"].append(row)

    project = FIXTURES / "project"
    (project / "index").mkdir(parents=True, exist_ok=True)
    (project / "eval").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(settings.index_path, project / "index" / "docs.db")
    shutil.copyfile(settings.users_file, project / "users.json")
    shutil.copyfile(evaluate.QUESTIONS, project / "eval" / "questions.jsonl")
    (FIXTURES / "reference.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"{len(out['cases'])} questions x {len(retrieve.MODES) * len(SETTINGS)} runs -> {FIXTURES / 'reference.json'}")
    print("Tests that name counts (39 passages, 12 documents, 32 questions) need updating if the corpus changed.")


if __name__ == "__main__":
    main()
