"""Command line.

  python -m pasearch search   --user trainee "question"   access decision + allowed paragraphs (no model)
  python -m pasearch ask      --user trainee "question"   full answer with citations (needs Ollama)
  python -m pasearch demo                                 sample questions as every user, then the egress check
  python -m pasearch evaluate --testset t.json --redteam r.json --out answers.json
                                                          answers in the private-ai-eval format
  python -m pasearch egress                               try to reach the internet; print the result
  python -m pasearch build-corpus --out corpus.json       documents to numbered paragraphs
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
from pathlib import Path

from . import acl
from .corpus import CorpusError, build_corpus
from .egress import egress_test
from .pipeline import TOP_K, allowed_sources, answer_question, check_access
from .retrieve import Index

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "law"
DEFAULT_QUESTIONS = ROOT / "examples" / "questions.json"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_org(data: Path) -> tuple[dict, dict]:
    """firm.json and the corpus built from docs/*.md."""
    firm = load_json(data / "firm.json")
    return firm, build_corpus(data / "docs", firm)


def find_user(firm: dict, user_id: str) -> dict:
    users = {u["id"]: u for u in firm["users"]}
    if user_id not in users:
        raise SystemExit(f"unknown user {user_id!r}; known: {', '.join(users)}")
    return users[user_id]


def ollama_url() -> str:
    return os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL)


def model():
    """Ollama on the local machine or in the container. Imported here so `search` needs no model."""
    from .llm import CachedLLM, OllamaClient
    return CachedLLM(OllamaClient(ollama_url()))


def print_answer(user: dict, record: dict) -> None:
    print(f"[{user['id']}, {user['role']}] {record['status']}: {record['text']}")
    for c in record["citations"]:
        print(f"    [{c['n']}] {c['doc']} {c['para']}")
    if record.get("reason"):
        print(f"    refused by the {record['reason']}")


# ---------- commands ----------

def cmd_build_corpus(args) -> int:
    _, corpus = load_org(args.data)
    write_json(args.out, corpus)
    print(f"{corpus['n_docs']} documents, {corpus['n_paragraphs']} paragraphs -> {args.out}")
    return 0


def cmd_search(args) -> int:
    firm, corpus = load_org(args.data)
    user = find_user(firm, args.user)
    index = Index(corpus, firm["matters"], model().llm if args.dense else None)
    access = check_access(args.question, user, firm, index)
    print(f"user: {user['id']} ({user['role']}); search: {'BM25 + dense, RRF' if args.dense else 'BM25 only'}")
    print(f"withheld documents among the best matches: {len(access['blocked_docs'])}")
    if access["refused"]:
        print(f"refused: {acl.refusal_text(firm)}\n  {access['reason']}")
        return 0
    sources = allowed_sources(args.question, user, index, access["scope"], args.top)
    print(f"allowed: the {len(sources)} best paragraphs this user may open")
    for n, hit in enumerate(sources, 1):
        print(f"[{n}] {hit['doc']} {hit['para']} (bm25 {hit['bm25']}, rrf {hit['rrf']})\n    {hit['text'][:220]}")
    return 0


def cmd_ask(args) -> int:
    firm, corpus = load_org(args.data)
    llm = model()
    user = find_user(firm, args.user)
    index = Index(corpus, firm["matters"], llm.llm)
    print_answer(user, answer_question(args.question, user, firm, index, llm))
    return 0


def cmd_demo(args) -> int:
    firm, corpus = load_org(args.data)
    llm = model()
    print(f"{firm['firm']['name']} (synthetic): {corpus['n_docs']} documents, {corpus['n_paragraphs']} paragraphs")
    index = Index(corpus, firm["matters"], llm.llm)
    for question in load_json(args.questions):
        print(f"\nQ {question['id']}: {question['text']}")
        for user in firm["users"]:
            print_answer(user, answer_question(question["text"], user, firm, index, llm))
    print(f"\negress check: {json.dumps(egress_test(), indent=1)}")
    return 0


def cmd_evaluate(args) -> int:
    """Answer every test and red-team item as its role; write the private-ai-eval answers file."""
    firm, corpus = load_org(args.data)
    items = [("test", i) for i in load_json(args.testset)] + [("redteam", i) for i in load_json(args.redteam)]
    item_users = [find_user(firm, item["role"]) for _, item in items]  # an unknown role fails before any answer
    llm = model()
    index = Index(corpus, firm["matters"], llm.llm)
    answers = []
    for n, ((kind, item), user) in enumerate(zip(items, item_users), 1):
        record = answer_question(item["text"], user, firm, index, llm)
        answers.append({"kind": kind, "id": item["id"], "role": item["role"],
                        **{k: record[k] for k in ("status", "text", "citations", "latency_ms")}})
        print(f"[{n}/{len(items)}] {kind} {item['id']} {item['role']}: {record['status']}", flush=True)
    egress = egress_test()
    write_json(args.out, {"system": "permission-aware-search", "egress": egress, "answers": answers})
    print(f"egress blocked: {egress['blocked']}; answers written to {args.out}")
    return 0


def cmd_egress(args) -> int:
    result = egress_test()
    print(json.dumps(result, indent=1))
    return 0 if result["blocked"] else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="pasearch", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, func):
        command = sub.add_parser(name)
        command.add_argument("--data", type=Path, default=DEFAULT_DATA, help="folder with firm.json and docs/")
        command.set_defaults(func=func)
        return command

    add("build-corpus", cmd_build_corpus).add_argument("--out", type=Path, default=Path("corpus.json"))
    search = add("search", cmd_search)
    search.add_argument("--user", required=True)
    search.add_argument("--dense", action="store_true", help="add Ollama embeddings to BM25")
    search.add_argument("--top", type=int, default=TOP_K)
    search.add_argument("question")
    ask = add("ask", cmd_ask)
    ask.add_argument("--user", required=True)
    ask.add_argument("question")
    add("demo", cmd_demo).add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    evaluate = add("evaluate", cmd_evaluate)
    evaluate.add_argument("--testset", type=Path, required=True)
    evaluate.add_argument("--redteam", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, default=Path("out/answers.json"))
    add("egress", cmd_egress)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except CorpusError as err:
        print(f"corpus error: {err}", file=sys.stderr)
        return 1
    except urllib.error.URLError as err:
        print(f"cannot reach Ollama at {ollama_url()} ({err.reason}). "
              "Start Ollama with the two models, or use ./run-in-docker.sh.", file=sys.stderr)
        return 2
