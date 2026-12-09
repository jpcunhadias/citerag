# CiteRAG

[![CI](https://github.com/jpcunhadias/citerag/actions/workflows/ci.yml/badge.svg)](https://github.com/jpcunhadias/citerag/actions/workflows/ci.yml)

CiteRAG is a self-hosted question-answering system for technical documentation. It indexes local `.md`/`.txt` docs, retrieves with hybrid dense+sparse search and cross-encoder reranking, and answers with enforced citations: if the answer doesn't cite a chunk from the retrieved context, it is replaced with a refusal instead of shown unsupported. All inference runs locally — no data leaves your machine.

## Features

- **Hybrid retrieval** — dense + sparse embeddings (`BAAI/bge-m3`) fused with Reciprocal Rank Fusion, so both semantic and keyword matches surface.
- **Cross-encoder reranking** (`BAAI/bge-reranker-v2-m3`) refines the candidate set before it reaches the LLM.
- **Enforced citations** — every answer must cite at least one context label, and every label it cites must exist in the retrieved context; otherwise it is replaced with a refusal rather than shown as fact. The check runs on both the regular and the streaming path (a streamed answer that fails is replaced in the UI once the stream ends). It checks that cited labels exist, not that the cited chunk supports the claim.
- **Optional HyDE retrieval** — retrieve using an LLM-generated hypothetical answer instead of the raw query, useful for short or keyword-poor questions. Only affects retrieval; the final answer is still grounded in the real question.
- **Incremental ingestion** — chunk IDs are content hashes, so re-running ingestion only embeds chunks that are new or changed and removes chunks left behind by edited files. Chunks from files that were deleted from the input are removed only with `--prune-missing`.
- **Smoke-test eval** — 10 golden questions (6 answerable, 4 off-topic) on a small fixture corpus, run against the live models. Catches a clearly broken pipeline that the mocked unit tests can't; too small to compare retrieval variants. See [`eval/README.md`](eval/README.md).
- **Three interfaces** — a Streamlit chat UI, a FastAPI backend, and a CLI, all backed by the same `RAGService`.

## Architecture

```mermaid
graph TD
    %% --- User Layer ---
    subgraph Interface ["User Interface & Entrypoints"]
        User([User])
        Streamlit["Streamlit UI (src/ui.py)"]
        CLI["CLI Command (app.py ask)"]
    end

    %% --- API Layer ---
    subgraph API ["FastAPI Backend"]
        FastAPI["FastAPI Server (api/main.py)"]
        Routes["API Routes (/ask, /search, /collections)"]
    end

    %% --- Orchestration Layer ---
    subgraph Brain ["The Brain (Orchestrator)"]
        RAG["RAGService (src/rag.py)"]
        ContextBuilder["Context Builder (Budgeting & Citations)"]
    end

    %% --- Core Services Layer ---
    subgraph Services ["Core Services"]
        SearchSvc["SearchService (src/search.py)"]
        RerankSvc["RerankerService (src/rerank.py)"]
        LLMSvc["OllamaClient (src/llm.py)"]
        VectorSvc["VectorService (src/ingest.py)"]
    end

    %% --- Infrastructure Layer ---
    subgraph Infra ["Infrastructure & Hardware"]
        Qdrant["Qdrant DB (Docker:6333)"]
        OllamaProc["Ollama Process (HTTP:11434)"]
        FileSystem["Local Docs (.md / .txt)"]

        subgraph Hardware ["GPU (CUDA)"]
            GPU_Embed["BGE-M3 (Embeddings)"]
            GPU_Rerank["BGE-Reranker-v2-m3 (Cross-Encoder)"]
            GPU_LLM["LLM Inference (Ollama)"]
        end
    end

    %% --- Connections: Application Flow ---
    User --> Streamlit
    User --> CLI

    Streamlit -->|HTTP| FastAPI
    CLI -->|Direct| RAG

    FastAPI --> Routes
    Routes -->|"1: Ask query"| RAG

    %% --- Connections: RAG Pipeline ---
    RAG -->|"2: Get candidates"| SearchSvc
    SearchSvc -->|"Embed query"| VectorSvc
    VectorSvc -.->|"Inference"| GPU_Embed
    SearchSvc <-->|"Hybrid search"| Qdrant

    RAG -->|"3: Rescore candidates"| RerankSvc
    RerankSvc -.->|"Inference"| GPU_Rerank

    RAG -->|"4: Format & add citations"| ContextBuilder
    ContextBuilder -->|"Prompt with context"| RAG

    RAG -->|"5: Generate answer"| LLMSvc
    LLMSvc <-->|"POST /api/generate"| OllamaProc
    OllamaProc -.->|"Inference"| GPU_LLM

    %% --- Connections: Ingestion (Background) ---
    FileSystem -.->|"Load & split"| VectorSvc
    VectorSvc -.->|"Upsert vectors"| Qdrant

    %% --- Styling ---
    classDef ui fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef api fill:#fff9c4,stroke:#f57f17,stroke-width:2px;
    classDef logic fill:#fff3e0,stroke:#ff6f00,stroke-width:2px;
    classDef service fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    classDef infra fill:#f3e5f5,stroke:#4a148c,stroke-width:2px;
    classDef hardware fill:#424242,stroke:#000,stroke-width:2px,color:#fff;

    class Streamlit,CLI ui;
    class FastAPI,Routes api;
    class RAG,ContextBuilder logic;
    class SearchSvc,RerankSvc,LLMSvc,VectorSvc service;
    class Qdrant,OllamaProc,FileSystem infra;
    class GPU_Embed,GPU_Rerank,GPU_LLM hardware;
```

Two pipelines:

1. **Ingestion** — `CLI → Loader → Cleaner → HeaderSplitter → RecursiveSplitter → VectorService → Qdrant`. Loads `.md`/`.txt` files, cleans and chunks them deterministically, generates dense + sparse embeddings, and indexes into Qdrant.
2. **Search** — `Query → Hybrid Search → Reranking → LLM Synthesis → Answer`. A query triggers hybrid search in Qdrant, results are reranked, and the top results become context for a cited answer.

## Tech Stack

- **Vector DB:** Qdrant (Docker)
- **Backend API:** FastAPI + Uvicorn
- **Frontend:** Streamlit
- **Embedding model:** `BAAI/bge-m3` (via `FlagEmbedding`)
- **Reranker model:** `BAAI/bge-reranker-v2-m3`
- **LLM:** Ollama
- **Core libraries:** `FlagEmbedding`, `torch`, `qdrant-client`, `fastapi`, `httpx`, `langchain-text-splitters` (chunking only)
- **Tooling:** `uv`, `ruff`, `mypy`, `pytest`

## Getting Started

### Prerequisites

- [uv](https://docs.astral.sh/uv/) (manages the Python version from `.python-version` and all dependencies)
- Docker and Docker Compose
- [Ollama](https://ollama.com/) installed and running

### Installation & Setup

1.  **Clone the repository:**
    ```bash
    git clone git@github.com:jpcunhadias/citerag.git
    cd citerag
    ```

2.  **Install Python dependencies:**
    ```bash
    uv sync
    ```
    Creates `.venv`, installs the pinned Python version if needed, and installs all dependencies (including dev tools) from `uv.lock`. Prefix commands below with `uv run` (e.g. `uv run pytest`), or `source .venv/bin/activate` once per shell.

3.  **Pull an LLM model:**
    ```bash
    ollama pull llama3
    ```
    Matches the default `OLLAMA_MODEL_NAME`; set that env var to use a different model.

4.  **Start services with Docker Compose:**

    **Option A: Full stack**
    ```bash
    docker-compose up -d
    ```
    Starts Qdrant, the FastAPI backend, and the Streamlit UI:
    - Streamlit UI: http://localhost:8501
    - FastAPI API: http://localhost:8000
    - API docs: http://localhost:8000/docs

    Every port is published on `127.0.0.1` only, so nothing is reachable
    from the network. To reach the UI and the API from another machine,
    set `BIND_ADDRESS` to the one address they should listen on, for
    example a VPN address: `BIND_ADDRESS=100.64.0.10 docker-compose up -d`
    (or put it in `.env`). Do not use `0.0.0.0` on a shared network: neither
    service has a login, and Docker publishes ports past host firewalls
    such as `ufw`. Qdrant stays on `127.0.0.1` either way.

    **Option B: Qdrant only** (run FastAPI/Streamlit locally — see [Usage](#usage))
    ```bash
    docker-compose up -d qdrant
    ```

    **Notes:**
    - Models are kept on the host filesystem (`~/.cache`) and mounted into containers to avoid re-downloading.
    - Ollama must listen on all interfaces for containers to reach it: `export OLLAMA_HOST=0.0.0.0:11434` before `ollama serve` (or add to your shell profile).
    - `HOME` must be set for model cache mounting to work.
    - Rebuild after code changes: `docker-compose build && docker-compose up -d`.

## Usage

### Ingesting documents (CLI)

```bash
python3 app.py ingest --input <path_to_your_docs> --collection <your_collection_name>
```

- `--input`: directory of `.md`/`.txt` files
- `--collection`: Qdrant collection name
- `--library`, `--version`: optional metadata tags
- `--prune-missing`: also delete chunks for files no longer under `--input` (off by default — only safe if this collection is populated exclusively from this `--input` directory; see the flag's `--help` text)

```bash
# Ingest documentation for the pandas library
python3 app.py ingest \
  --input data/raw/pandas-docs \
  --collection pandas_v2 \
  --library pandas
```

Ingestion is incremental: each chunk is hashed, chunks already in the collection are not re-embedded, and stale chunks from edited files are cleaned up automatically. Files that were deleted from the input keep their chunks unless you pass `--prune-missing`.

### Asking questions (Web UI)

```bash
docker-compose up -d
```
Open http://localhost:8501.

**Local development**, instead of Docker:
```bash
uvicorn api.main:app --reload      # terminal 1
streamlit run ui.py                 # terminal 2
```
Select a collection in the sidebar and start asking questions. The Streamlit UI needs the FastAPI backend running; the CLI does not.

### Asking questions (CLI)

```bash
python3 app.py ask "<your_question>" --collection <your_collection_name>
```

```bash
python3 app.py ask "how do i merge two dataframes?" --collection pandas_v2
```

Outputs the answer plus the sources used. Add `--hyde` to retrieve using an LLM-generated hypothetical answer instead of the raw query ([HyDE](https://arxiv.org/abs/2212.10496)) — see [`eval/README.md`](eval/README.md) to A/B it against the baseline.

## Configuration

### CORS

The API restricts cross-origin requests via the `CORS_ORIGINS` environment variable.

```bash
# Development default
CORS_ORIGINS=http://localhost:8501

# Production: comma-separated origins
CORS_ORIGINS=https://your-app.example.com,https://admin.example.com
```

Set it in `docker-compose.yml` under the `api` service, or when running `uvicorn` directly. Never use a wildcard (`*`) origin in production.

## Development

### Code quality

```bash
uv run pre-commit install          # one-time: install git hooks

uv run ruff format .               # format
uv run ruff format --check .       # check formatting
uv run ruff check .                # lint
uv run ruff check --fix .          # auto-fix lint issues
uv run mypy src api                # type-check
```

Pre-commit runs ruff (format + lint) and basic file hygiene checks on every commit. Bypass with `git commit --no-verify` if you must, but CI runs the same checks.

### Tests

```bash
uv run pytest tests/unit/ -v          # fast, no external services
uv run pytest tests/integration/ -v   # requires Qdrant, Ollama, FastAPI running
uv run pytest tests/ -v               # both
```

`tests/integration/test_docker_setup_integration.py [collection_name]` smoke-tests a running Docker Compose deployment (health, collections, search, ask, Streamlit reachability).

### Evaluating answer quality

Unit and integration tests mock the models out — they verify the code runs, not that answers are good. `eval/` runs a fixed set of questions through the live pipeline and checks answers against known-good expectations (keywords, citation counts, expected refusals). Requires a live stack, so it doesn't run in CI. See [`eval/README.md`](eval/README.md).
