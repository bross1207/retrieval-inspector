# Index format, version 1

What a project has to provide for Retrieval Inspector to open it. It is the
format `docqa` (in `~/AI_PROD/messy_docs_retrieval`) already writes; this
document describes it so another project can write the same thing.

The app only reads. It never changes a project.

The key words MUST, SHOULD and MAY are used as in RFC 2119.

## 1. The project folder

    <project>/
      index/docs.db          required   the index (section 2)
      users.json             optional   who belongs to which group (section 3)
      eval/questions.jsonl   optional   golden questions (section 4)
      .env                   optional   settings (section 5)

Only `index/docs.db` is required. Without `users.json` every user has no
groups, so restricted documents are hidden from everyone. Without
`eval/questions.jsonl` the Evals tab is empty.

## 2. `index/docs.db`

One SQLite file with three tables.

```sql
CREATE TABLE meta   (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE docs   (id TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE chunks (id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, ord INTEGER, section TEXT, page INTEGER,
                     text TEXT, search_text TEXT, quoted INTEGER, vector BLOB);
```

A writer SHOULD build the file under another name and rename it into place,
so a reader never sees it half written.

### 2.1 `meta`

Each `value` is JSON.

| Key | Type | Meaning |
|---|---|---|
| `embed_model` | string | The model the vectors came from. The app embeds questions with this model. Empty or absent for a keyword-only index. |
| `built_at` | string | When the index was built, RFC 3339. Shown in the top bar. |
| `dimensions` | number | Vector length. Informational; the app measures the vectors. |

Other keys are ignored.

### 2.2 `docs`

One row per source document. `id` is the document's path inside the corpus
folder and is what eval questions refer to. `body` is a JSON object; every
field is optional and unknown fields are ignored.

| Field | Type | Meaning |
|---|---|---|
| `title` | string | Display name. |
| `kind` | string | `pdf`, `email`, `html`, `markdown`, `csv`, `text`... Display only. |
| `doc_no`, `revision`, `effective` | string | Document number, revision and date, for the label. |
| `chunks` | number | How many passages it has in `chunks`. |
| `pages` | number | Page count, if it has pages. |
| `superseded_by` | string | `id` of the document that replaced this one. Non-empty means it is left out of search unless superseded documents are included. |
| `duplicate_of` | string | `id` of the document this is a copy of. Such a document has no passages. |
| `groups` | array of strings | Who may read it. Empty means everyone. |
| `amended_by` | array of objects | Documents that change part of this one: `{"by": <doc id>, "doc_no": <string>, "section": <section number or "">}`. |
| `warnings` | array of strings | Problems found at ingest, such as a page with no text layer. |

### 2.3 `chunks`

One row per passage. The app reads them `ORDER BY doc_id, ord`, and a
passage's position in that order is how every ranking refers to it.

| Column | Meaning |
|---|---|
| `id` | Unique. docqa uses `<doc id>#<ord>`. |
| `doc_id` | MUST be an `id` in `docs`. |
| `ord` | Order within the document. Need not start at 0 or be contiguous. |
| `section` | Heading path, levels joined by ` > `, e.g. `5 Gearbox > 5.2 Temperature limits`. MAY be NULL. |
| `page` | Page number, or NULL/0. |
| `text` | What a person and the answer model see. |
| `search_text` | What is indexed for keyword search. docqa puts the title and section in front of the text. |
| `quoted` | 1 if this is quoted history in an email, else 0. |
| `vector` | The embedding: 32-bit floats, little-endian, no header. NULL for a keyword-only index. |

Vectors MUST be unit length: similarity is computed as a plain dot product.
Either every chunk has a vector or the index is treated as having none.

## 3. `users.json`

```json
{
  "tech":    {"name": "Site technician", "groups": ["technicians"]},
  "manager": {"name": "O&M manager",     "groups": ["technicians", "management"]}
}
```

A user may read a document if the document's `groups` is empty or shares at
least one group with the user.

## 4. `eval/questions.jsonl`

One JSON object per line.

| Field | Type | Required | Meaning |
|---|---|---|---|
| `id` | string | yes | Stable name of the case. |
| `question` | string | yes | |
| `user` | string | no | Who asks. Default `tech`. |
| `sources` | array of strings | no | Document ids that hold the answer; retrieving any one counts as a hit. Leave out for a question with no answer in the documents. |
| `never_sources` | array of strings | no | Document ids that must not come back for this user. |
| `tags` | array of strings | no | Kinds of difficulty, for the per-tag breakdown. |
| `abstain` | boolean | no | True when the right answer is "not in the documents". |
| `answer` | string | no | The right answer in words. |

Other fields (docqa has `facts` and `forbid` for its answer eval) are ignored.

## 5. `.env`

`KEY=value` lines. A real environment variable of the same name wins.

| Key | Default | Used for |
|---|---|---|
| `DOCQA_LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible server. |
| `DOCQA_EMBED_BASE_URL` | the above | Where embeddings are served, if elsewhere. |
| `DOCQA_EMBED_MODEL` | `nomic-embed-text` | Used only if the index does not name its model. |
| `DOCQA_EMBED_QUERY_PREFIX` | `search_query: ` for nomic-embed-text, else empty | Put in front of each question before embedding. |
| `DOCQA_API_KEY` | `local` | Sent as a bearer token. |
| `DOCQA_CANDIDATES`, `DOCQA_TOP_K`, `DOCQA_MAX_PER_DOC` | 20, 6, 3 | The settings the app starts with. |
| `DOCQA_INDEX_DIR`, `DOCQA_USERS_FILE` | `index`, `users.json` | If the project keeps them elsewhere. |

Questions are embedded by `POST <base>/embeddings` with
`{"model": ..., "input": [<prefix + question>]}`, and the result is scaled to
unit length.

## 6. What is docqa's own, and what another project must match

The file format is neutral. The scoring the app applies to it is docqa's.
A project whose own search differs in one of these ways will see ranks here
that are not the ranks it produces:

| The app does | So another project must |
|---|---|
| Keyword search: BM25 (k1 = 1.5, b = 0.75) over `search_text`, with docqa's tokenizer (`src/tokenize.rs`, ported from `docqa/bm25.py`). | Use the same tokenizer and constants, or treat the keyword column as this app's opinion. |
| Vector search: dot product with every allowed chunk, no approximate index. | Nothing, if its vectors are unit length. An approximate index may rank slightly differently. |
| Access: documents the user may not read are removed before any search. | Leave `groups` empty if it has no access rules. |
| Superseded documents are left out. | Leave `superseded_by` empty if it has no revisions. |
| Amendments: when a chosen passage is in a section named in `amended_by`, the amending document's best passage is added. | Leave `amended_by` empty if it has none. |
| Fusion, per-document cap, top k: as in `docqa/retrieve.py`. | Nothing; these are the settings the app exists to vary. |

## 7. A minimal writer

```python
import json, sqlite3
from array import array

def write_index(path, docs, chunks, embed_model=""):
    """docs: {doc_id: {"title": ..., ...}}
    chunks: [{"doc_id", "ord", "section", "page", "text", "search_text", "vector" (unit length) or None}]"""
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE docs (id TEXT PRIMARY KEY, body TEXT NOT NULL);
        CREATE TABLE chunks (id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, ord INTEGER, section TEXT, page INTEGER,
                             text TEXT, search_text TEXT, quoted INTEGER, vector BLOB);""")
    db.execute("INSERT INTO meta VALUES ('embed_model', ?)", (json.dumps(embed_model),))
    for doc_id, body in docs.items():
        count = sum(1 for c in chunks if c["doc_id"] == doc_id)
        db.execute("INSERT INTO docs VALUES (?, ?)", (doc_id, json.dumps({**body, "chunks": count})))
    for c in chunks:
        blob = array("f", c["vector"]).tobytes() if c.get("vector") else None   # little-endian on Mac and PC
        db.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)",
                   (f'{c["doc_id"]}#{c["ord"]}', c["doc_id"], c["ord"], c.get("section"), c.get("page"),
                    c["text"], c.get("search_text") or c["text"], blob))
    db.commit()
    db.close()
```

## 8. Versioning

This is version 1. Adding optional tables, columns, `meta` keys or `body`
fields does not change the version; the app ignores what it does not know.
A change an existing reader would misread (a different vector encoding, a
different meaning for a column) is version 2, and a writer SHOULD then set
`meta.format` to `2`.
