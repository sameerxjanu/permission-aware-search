# Ollama, both models and the pipeline in one image.
# The models download here, at build time, so the run itself needs no network at all.
FROM ollama/ollama:0.40.21@sha256:8079c3b9ed3c128e1eb2f5f59157f5ad895b7050eb8a9fcd4c06f496b282c3fd

ENV OLLAMA_HOST=127.0.0.1:11434 \
    OLLAMA_KEEP_ALIVE=-1 \
    OLLAMA_NUM_PARALLEL=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv \
 && rm -rf /var/lib/apt/lists/*

# Qwen3 4B instruct (Apache-2.0) and nomic-embed-text v1.5 (Apache-2.0), pinned by tag.
RUN ollama serve >/tmp/ollama-build.log 2>&1 & \
    until ollama list >/dev/null 2>&1; do sleep 1; done \
 && ollama pull qwen3:4b-instruct-2507-q4_K_M \
 && ollama pull nomic-embed-text:v1.5 \
 && ollama list

WORKDIR /app
COPY requirements.txt .
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt
COPY pasearch ./pasearch
COPY data ./data
COPY examples ./examples
COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["demo"]
