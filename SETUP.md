# Environment Setup

This project uses **Python 3.12** (minimum 3.11 per `plan.md`).

## Quick start

```bash
cd "/Users/yaswanththottempudi/Documents/Research Assistant Agent"

# Activate the virtual environment
source .venv/bin/activate

# Copy env template and add your API keys
cp .env.example .env
```

## Virtual environment

The venv is already created at `.venv/` using Anaconda Python 3.12.

To recreate it manually:

```bash
/opt/anaconda3/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

## Environment variables

Copy `.env.example` to `.env` and fill in:

| Variable | Required | Purpose |
|---|---|---|
| `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` | Yes (one) | LLM calls |
| `TAVILY_API_KEY` | Yes | Web search |
| `DATABASE_URL` | Phase 1+ | PostgreSQL |
| `REDIS_URL` | Phase 1+ | Celery task queue |
| `LANGCHAIN_API_KEY` | Optional | LangSmith tracing |

## System dependencies (macOS)

### WeasyPrint (PDF export — Phase 3)

Installed via Homebrew:

```bash
brew install pango cairo gdk-pixbuf libffi
```

If WeasyPrint fails to import, add Homebrew libs to your shell profile:

```bash
export DYLD_FALLBACK_LIBRARY_PATH="/opt/homebrew/lib:${DYLD_FALLBACK_LIBRARY_PATH:-}"
```

### PostgreSQL & Redis (Phase 1)

These run via Docker Compose when coding starts. For local installs:

```bash
brew install postgresql@16 redis
```

## Verify installation

```bash
source .venv/bin/activate
python -c "import fastapi, langgraph, chromadb, ragas; print('Ready')"
```

## Installed Python packages

See `requirements.txt` for the full list. Key groups:

- **API:** FastAPI, Uvicorn, Pydantic
- **Agents:** LangGraph, LangChain, LiteLLM, LangSmith
- **RAG:** ChromaDB, sentence-transformers
- **Queue:** Celery, Redis
- **Database:** SQLAlchemy, asyncpg, Alembic
- **Search/scrape:** Tavily, aiohttp, newspaper4k, PyMuPDF
- **Eval:** RAGAS
- **UI:** Streamlit
- **Export:** WeasyPrint

## Notes

- `langchain-community` is pinned to `<0.4.0` because RAGAS still imports the legacy Vertex AI module removed in 0.4.x.
- LiteLLM may warn about missing `botocore` — safe to ignore unless you use AWS Bedrock/SageMaker.
- No application code has been scaffolded yet. Say when you're ready to start Phase 1.
