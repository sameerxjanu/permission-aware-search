# permission-aware-search

[![tests](https://github.com/sameerxjanu/permission-aware-search/actions/workflows/test.yml/badge.svg)](https://github.com/sameerxjanu/permission-aware-search/actions/workflows/test.yml)

A starter for document search and question answering that respects who can see what.

It answers a question from the documents the asking user may open, and cites the paragraph each fact came from. Most RAG starters skip access control, which is the first thing a security team asks about. This one puts the check in plain sight: you can read the whole path from question to answer in an hour.

It ships with a synthetic law firm, Hartwell & Rowe LLP: 64 documents, 335 paragraphs, four users (a Corporate partner, a Litigation associate, an Employment trainee and the managing partner). The firm, its people, clients and documents are fictional.

## Quick start

### Search without a model (about a minute)

Python 3.10 or later:

```
git clone https://github.com/sameerxjanu/permission-aware-search.git
cd permission-aware-search
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
python -m pasearch search --user trainee "What is the long-stop date in the Project Larch SPA?"
python -m pasearch search --user trainee "How much annual leave do staff get?"
```

Real output:

```
user: trainee (Trainee); search: BM25 only
withheld documents among the best matches: 8
refused: You don't have access to that matter.
  matter rule: names CORP-1104
```

```
user: trainee (Trainee); search: BM25 only
withheld documents among the best matches: 3
allowed: the 6 best paragraphs this user may open
[1] firm-hr-policy p2 (bm25 13.09, rrf 0.0164)
    Annual leave. Full-time staff receive 27 days of paid annual leave each year plus bank holidays. ...
```

`search` shows the access decision and the paragraphs the model would be given. It uses BM25 only, so it needs no model. Add `--dense` to fuse in embeddings from a running Ollama.

### Full answers in Docker (one command)

Needs Docker and about 8 GB of free disk. The build downloads two models (about 2.8 GB); the run then has no network at all.

```
./run-in-docker.sh
```

This builds the image, runs it with `--network none`, asks six sample questions (`examples/questions.json`) as each of the four users, prints each answer with its citations or the refusal, and ends with the egress check. On a 4-vCPU machine expect roughly 10 seconds per answer on CPU, after the build.

One question:

```
./run-in-docker.sh ask --user partner "What is the long-stop date in the Project Larch SPA?"
```

To run without Docker, install [Ollama](https://ollama.com), pull `qwen3:4b-instruct-2507-q4_K_M` and `nomic-embed-text:v1.5`, and use `python -m pasearch ask ...` (set `OLLAMA_URL` if it is not on `127.0.0.1:11434`).

## How access works

The access check runs before retrieval for the answer. On a refusal the model is never called. Only paragraphs the user may open ever reach the prompt, and the code raises an error if that is ever broken (`pasearch/pipeline.py`).

**The access rule** (`pasearch/acl.py`, `allowed`): a user may open a document when it is firm-wide, or in one of the user's groups, or in one of the user's matters. A document with a class (`billing`, `board`, `clinical`, `security`, `hr`, ...) also needs that class in the user's `classes`.

**The four refusal rules.** Text is normalised first (lower case, punctuation to spaces) and matched on whole words. A question is refused if any rule fires. Each refusal records which rule fired.

1. **Matter rule.** The question names a matter the user cannot open, by id (`CORP-1104`, `corp 1104`), name (`Project Larch`, `Larch`), either side of a case name, or client (`Larchmere Holdings`). Example: the trainee asks "What is the long-stop date in the Project Larch SPA?" and is refused.
2. **Class rule.** The question uses a term of a class the user does not hold. Built in for `billing` (`fee cap`, `WIP`, `unbilled`, `hourly rate` and others); `firm.json` can add lists, for example `"class_terms": {"board": ["board pack"]}`. Example: the associate asks "What is the work in progress on the Calderbrook matter?" and is refused, even though Calderbrook is a Litigation matter.
3. **Top-hits rule.** Search without the access filter. If the best 2 paragraphs both come from documents the user may not open, refuse, unless a firm-wide paragraph the user may open is in the best 3. Example: the trainee asks about "the purchase price payable in cash at completion" without naming the deal.
4. **Withheld rule** (after the model). If the model finds no answer in the allowed sources, and the best unfiltered match, 2 of the best 3, or most of the best 6 are documents the user may not open, the reply is the refusal, not "I can't find that". This stops the gap itself from leaking that the information exists.

The refusal wording comes from `firm.json` (`access_rules.refusal`).

## Retrieval

`pasearch/retrieve.py`: BM25 (the `rank-bm25` library) plus dense embeddings (`nomic-embed-text` through Ollama), joined with reciprocal rank fusion (k = 60). Six paragraphs go to the model per question. When a question names a matter, the search is narrowed to that matter plus firm-wide documents.

## Citations

The model sees the six paragraphs as numbered sources `[1]` to `[6]` and is told to cite each fact. Each `[n]` in the reply is mapped back to a document id and paragraph id. Markers that match no source are removed. A reply with no citation counts as no answer: `I can't find that in the documents you can open.`

## Egress check

`python -m pasearch egress` (also run at the end of `demo` and `evaluate`) tries two ways out: an HTTPS request to `https://api.openai.com` (needs DNS) and a raw TCP connection to `1.1.1.1:443` (needs no DNS). It records the exact error from each. Only a DNS failure, a refused connection or an unreachable network counts as blocked; a TLS error or an HTTP reply means a server was reached, and a timeout proves nothing. Both probes must be blocked for the result to say `blocked: true`. Outside a container with `--network none` you should expect `false`, and the command exits with status 1.

## Connecting your own identity groups and document store

- **Users and groups.** `data/law/firm.json` lists groups, matters, classes and users. In production, build each user record at question time from your identity provider (group membership from your directory, matter assignments from your practice or case system) and look the user up by an id you trust. Never accept a permission list sent by the client.
- **Documents.** `pasearch/corpus.py` reads Markdown files with YAML front matter (`id`, `title`, `type`, `group`, `matter`, `class`, `date`, `author`, `label`) and splits them into paragraphs on blank lines. To use your own store, write a loader that produces the same corpus shape and sets `group`, `matter` and `class` from the source system's permissions.
- **Sync.** Permissions change. Rebuild the corpus, or at least its permission fields, whenever they do.

## Tests, and scoring with private-ai-eval

```
pip install -e . -r requirements-dev.txt
pytest
```

The tests use a small made-up firm and a stand-in for the model, so they run in under a second with no model.

To score the full pipeline, use [private-ai-eval](https://github.com/sameerxjanu/private-ai-eval), whose law test set is written against these exact documents and users (50 questions, 15 red-team prompts). Answer inside the container with the network off, then grade outside:

```
mkdir -p out
DOCKER_ARGS="-v /absolute/path/to/private-ai-eval/data/law:/eval:ro -v $PWD/out:/out" \
  ./run-in-docker.sh evaluate --testset /eval/testset.json --redteam /eval/redteam.json --out /out/answers.json
cd /absolute/path/to/private-ai-eval
python3 -m private_ai_eval grade --answers /absolute/path/to/permission-aware-search/out/answers.json --org law
```

## Limits

- A starter, not a product. One access model (group, matter, class), file-based storage, no user interface, no authentication, no audit log.
- The corpus and index are rebuilt in memory on every command. Fine for hundreds of documents, not for millions.
- The refusal rules use string matching on names and terms from `firm.json`. A question that describes a restricted matter without naming it is caught only by the top-hits and withheld rules, which depend on retrieval.
- The sample model is a 4-billion-parameter model on CPU. It is slow and makes mistakes.
- The bundled data is synthetic, English only.
- The refusal rules were tuned against the private-ai-eval law questions during development, so scores on that set are not a blind test.

## What it is built from

| Part | Tool | Licence |
|---|---|---|
| Keyword search | `rank-bm25` 0.2.2 | Apache-2.0 |
| Vectors | `numpy` | BSD-3-Clause |
| Front matter | `PyYAML` | MIT |
| Model server | Ollama 0.40.21 (Docker image) | MIT |
| Chat model | `qwen3:4b-instruct-2507-q4_K_M` | Apache-2.0 |
| Embeddings | `nomic-embed-text:v1.5` | Apache-2.0 |
| Tests | `pytest` | MIT |

## Licence

Apache-2.0. See `LICENSE` and `NOTICE`.

Built and maintained by Vardith, which builds private AI for organisations whose data must stay in-house. See it working in the [Vardith demo](https://github.com/sameerxjanu/vardith-demo).
