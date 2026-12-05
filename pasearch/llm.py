"""Ollama client (local HTTP only) and a prompt cache. No cloud API is ever called."""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request

CHAT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
EMBED_MODEL = "nomic-embed-text:v1.5"
CHAT_OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 256}
EMBED_BATCH = 32
# nomic-embed-text is trained with these task prefixes.
EMBED_PREFIX = {"document": "search_document: ", "query": "search_query: "}


class OllamaClient:
    model_label = "qwen3:4b-instruct-2507 (Q4_K_M) via Ollama"
    embedder_label = "nomic-embed-text"

    def __init__(self, host: str = "http://127.0.0.1:11434", timeout: int = 1800):
        self.host = host.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        request = urllib.request.Request(
            self.host + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read())

    def embed(self, texts: list[str], kind: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            batch = [EMBED_PREFIX[kind] + t for t in texts[start:start + EMBED_BATCH]]
            vectors.extend(self._post("/api/embed", {"model": EMBED_MODEL, "input": batch, "keep_alive": -1})["embeddings"])
        if len(vectors) != len(texts):
            raise RuntimeError(f"embedder returned {len(vectors)} vectors for {len(texts)} texts")
        return vectors

    def chat(self, system: str, user: str, schema: dict | None = None, max_tokens: int | None = None) -> dict:
        """schema: a JSON schema the reply must follow (Ollama structured output)."""
        started = time.monotonic()
        options = {**CHAT_OPTIONS, **({"num_predict": max_tokens} if max_tokens else {})}
        payload = {
            "model": CHAT_MODEL, "stream": False, "keep_alive": -1, "options": options,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if schema:
            payload["format"] = schema
        reply = self._post("/api/chat", payload)
        text = re.sub(r"<think>.*?</think>", "", reply["message"]["content"], flags=re.DOTALL).strip()
        return {"text": text, "tokens_out": int(reply.get("eval_count", 0)),
                "ms": int((time.monotonic() - started) * 1000)}


class CachedLLM:
    """Identical prompts are sent to the model once; later calls reuse the recorded reply."""

    def __init__(self, llm):
        self.llm = llm
        self.model_label = llm.model_label
        self.embedder_label = llm.embedder_label
        self.store: dict = {}
        self.hits = 0

    def chat(self, system: str, user: str, **options) -> dict:
        key = hashlib.sha256(json.dumps([system, user, options], sort_keys=True).encode()).hexdigest()
        if key in self.store:
            self.hits += 1
        else:
            self.store[key] = self.llm.chat(system, user, **options)
        return dict(self.store[key])
