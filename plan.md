# AI Research Assistant Agent — Project Plan

## Executive Summary

This document reviews the original system design and proposes an improved architecture for an autonomous research assistant that accepts a topic, searches multiple sources, extracts and cross-checks findings, and produces a structured, cited report.

---

## Review of Original Plan

### Strengths
- Clear multi-agent decomposition (Planner → Search → Extract → Critic → Writer)
- Solid tech stack choices (LangGraph, FAISS/ChromaDB, FastAPI)
- Good coverage of RAG fundamentals (embeddings, chunking, reranking)

### Gaps & Improvements Identified

| Area | Issue | Fix |
|---|---|---|
| Orchestration | LangGraph alone gets unwieldy for dynamic replanning | Add a state machine with explicit retry/fallback edges |
| Memory | No distinction between session vs. long-term memory | Separate episodic (Redis) from semantic (vector DB) memory |
| Search | Single-pass search misses iterative refinement | Add a query-rewriting loop driven by the Critic |
| Verification | Critic described but no concrete method | Add claim-level citation grounding + confidence scoring pipeline |
| Evaluation | No eval harness mentioned | Add RAGAS + custom hallucination detector from day one |
| Observability | No tracing/logging plan | Add LangSmith / OpenTelemetry traces |
| Async pipeline | Not fully designed | Task queue with Celery + Redis, async aiohttp for scraping |
| Frontend | Choice between Streamlit or React left open | Phased: Streamlit for MVP, React+Tailwind for v2 |
| Deployment | Docker mentioned but no CI/CD | Add GitHub Actions pipeline |

---

## Improved System Architecture

```
┌─────────────────────────────────────────────────────┐
│                     User Interface                   │
│          Streamlit MVP  →  React + Tailwind v2       │
└────────────────────────┬────────────────────────────┘
                         │  REST / WebSocket
┌────────────────────────▼────────────────────────────┐
│                  FastAPI Gateway                      │
│   /research  /status/:id  /report/:id  /feedback     │
└──────┬─────────────────────────────────┬────────────┘
       │ enqueue                          │ read results
┌──────▼──────┐                 ┌─────────▼──────────┐
│ Celery +    │                 │   PostgreSQL        │
│ Redis Queue │                 │   (jobs, reports,   │
└──────┬──────┘                 │    citations)       │
       │                        └────────────────────┘
┌──────▼──────────────────────────────────────────────┐
│                  Orchestrator / LangGraph            │
│                                                      │
│  ┌─────────────┐    State Machine Edges              │
│  │ Planner     │──► decompose → replan on failure    │
│  └──────┬──────┘                                     │
│         │  tasks[]                                   │
│  ┌──────▼──────────────────────────┐                 │
│  │         Parallel Task Fan-out   │                 │
│  │  ┌──────────┐  ┌─────────────┐  │                 │
│  │  │ Search   │  │ Search      │  │  (async, N=3+)  │
│  │  │ Agent    │  │ Agent clone │  │                 │
│  │  └────┬─────┘  └──────┬──────┘  │                 │
│  └───────┼───────────────┼─────────┘                 │
│          │               │                           │
│  ┌───────▼───────────────▼──────┐                   │
│  │        Extractor Agent       │                    │
│  │  clean → chunk → embed →     │                    │
│  │  store in Vector DB          │                    │
│  └──────────────┬───────────────┘                    │
│                 │                                    │
│  ┌──────────────▼───────────────┐                   │
│  │     Critic / Verifier Agent  │                    │
│  │  claim extraction →          │                    │
│  │  cross-source grounding →    │                    │
│  │  contradiction flagging →    │                    │
│  │  confidence scoring          │                    │
│  └──────────────┬───────────────┘                    │
│                 │ low confidence → requery Planner   │
│  ┌──────────────▼───────────────┐                   │
│  │        Writer Agent          │                    │
│  │  RAG retrieve → draft →      │                    │
│  │  section generation →        │                    │
│  │  citation injection          │                    │
│  └──────────────────────────────┘                    │
└─────────────────────────────────────────────────────┘
       │                        │
┌──────▼──────┐        ┌────────▼────────┐
│  ChromaDB   │        │  LangSmith /    │
│  (vectors + │        │  OpenTelemetry  │
│   metadata) │        │  (traces/logs)  │
└─────────────┘        └─────────────────┘
```

---

## Agent Designs (Improved)

### 1. Planner Agent

**Responsibility:** Decompose query into typed sub-tasks; replan dynamically when the Critic flags insufficient evidence.

**Improvements over original:**
- Outputs structured `ResearchTask` objects (Pydantic), not plain strings
- Supports hierarchical tasks (main → sub-tasks)
- Maintains a `ResearchState` shared across all agents via LangGraph state

```python
class ResearchTask(BaseModel):
    id: str
    type: Literal["search", "extract", "verify", "synthesize"]
    query: str
    priority: int
    depends_on: list[str] = []
    status: Literal["pending", "running", "done", "failed"] = "pending"
```

**LangGraph edges:**
- `planner → search` (initial)
- `critic → planner` (replan on low confidence or contradictions)

---

### 2. Search Agent

**Responsibility:** Multi-source parallel search with query rewriting.

**Sources:**
- Academic: arXiv, Semantic Scholar, PubMed (via APIs)
- News/Web: Tavily API (preferred over SerpAPI — built for LLM agents)
- Industry: specific domain scrapers

**Improvements over original:**
- Query rewriting: LLM expands one query into 3–5 variants (HyDE technique)
- Deduplicate URLs by canonical URL hash before passing to Extractor
- Respect `robots.txt`; use exponential backoff

**Key code pattern:**
```python
async def parallel_search(tasks: list[ResearchTask]) -> list[SearchResult]:
    async with aiohttp.ClientSession() as session:
        return await asyncio.gather(*[search_one(t, session) for t in tasks])
```

---

### 3. Extractor Agent

**Responsibility:** Turn raw HTML/PDF/text into clean, chunked, embedded documents.

**Pipeline:**
```
Raw Source
  → Readability / newspaper4k (HTML cleaning)
  → PyMuPDF (PDF)
  → Recursive character splitter (chunk_size=512, overlap=64)
  → sentence-transformers/all-MiniLM-L6-v2 (embeddings)
  → ChromaDB (store with source metadata)
```

**Improvements over original:**
- Metadata stored per chunk: `{url, title, date, domain, chunk_index, word_count}`
- Cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) at retrieval time
- Duplicate chunk detection via cosine similarity threshold before inserting

---

### 4. Critic / Verification Agent

**Responsibility:** Claim-level verification and contradiction detection.

**Pipeline (new, concrete design):**
```
Retrieved chunks
  → Claim extraction (LLM: "List all factual claims in this text")
  → Per-claim retrieval (search vector DB for supporting evidence)
  → Entailment scoring (cross-encoder or NLI model)
  → Contradiction detection (claim A vs claim B: contradiction score > 0.7 → flag)
  → Source reliability scoring (domain rank, publication date, citation count)
  → Output: VerifiedClaim objects with confidence + evidence list
```

**Contradiction example handled:**
- Claim A: "LLM agents achieve 95% fraud detection accuracy"
- Claim B: "Accuracy drops to 60% on out-of-distribution transactions"
- → `ContradictionFlag(claims=[A,B], severity="high", suggested_followup="...")`

**If overall confidence < threshold:** sends signal back to Planner to search for more evidence.

---

### 5. Writer Agent

**Responsibility:** Produce a structured, cited report using verified claims only.

**Report schema:**
```python
class ResearchReport(BaseModel):
    title: str
    executive_summary: str
    sections: list[ReportSection]
    key_insights: list[str]
    contradictions: list[ContradictionFlag]
    knowledge_gaps: list[str]
    suggested_followups: list[str]
    citations: list[Citation]
    confidence_score: float
    generated_at: datetime
```

**Generation strategy:**
- Section-by-section generation with explicit RAG retrieval per section
- Citation injection: every claim → `[N]` inline footnote
- Self-critique pass: LLM asked "Does any claim lack citation?" before finalizing

---

## Phased Development Roadmap

### Phase 1 — Foundation (Week 1–2)
- [ ] Project scaffold: FastAPI + Celery + Redis + PostgreSQL (Docker Compose)
- [ ] LangGraph state machine skeleton
- [ ] Planner Agent with Pydantic task models
- [ ] Single-source Search Agent (Tavily)
- [ ] Basic Extractor (HTML → chunks → ChromaDB)
- [ ] Streamlit UI: submit query, poll status, view raw results

**Milestone:** End-to-end flow working for one query, no verification yet.

### Phase 2 — Intelligence (Week 3–4)
- [ ] Multi-source parallel Search Agent (arXiv + Semantic Scholar + Tavily)
- [ ] Cross-encoder reranker at retrieval
- [ ] Critic Agent: claim extraction + contradiction detection
- [ ] Writer Agent: section generation + citation injection
- [ ] LangSmith tracing integrated

**Milestone:** Full agent loop producing a cited report with contradiction flags.

### Phase 3 — Quality (Week 5–6)
- [ ] RAGAS evaluation harness (faithfulness, answer relevance, context recall)
- [ ] Query rewriting / HyDE
- [ ] Confidence-driven replanning loop
- [ ] Source reliability scoring
- [ ] Report export: Markdown + PDF (WeasyPrint)

**Milestone:** Measurable quality scores; automatic replanning on low-confidence results.

### Phase 4 — Production (Week 7–8)
- [ ] React + Tailwind frontend (replace Streamlit)
- [ ] GitHub Actions CI/CD
- [ ] Docker multi-stage builds
- [ ] Deploy to Railway / Render
- [ ] User feedback loop (thumbs up/down per report section → fine-tuning dataset)

**Milestone:** Publicly accessible deployment.

---

## Final Tech Stack (Confirmed)

| Layer | Technology | Reason |
|---|---|---|
| Language | Python 3.11+ | Async support, ecosystem |
| API | FastAPI | Async, auto docs, type safety |
| Orchestration | LangGraph | Stateful graphs, conditional edges |
| LLM | OpenAI GPT-4o / Anthropic Claude 3.5 | Best reasoning; swap via LiteLLM |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 | Fast, local, good quality |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | Improves retrieval precision |
| Vector DB | ChromaDB (dev) → Qdrant (prod) | Qdrant scales better |
| Relational DB | PostgreSQL | Jobs, reports, citations |
| Cache / Queue | Redis + Celery | Async task queue |
| Search API | Tavily | Purpose-built for LLM agents |
| Scraping | aiohttp + newspaper4k + PyMuPDF | Async + PDF support |
| Tracing | LangSmith | LangGraph native integration |
| Evaluation | RAGAS | RAG-specific metrics |
| Frontend v1 | Streamlit | Fastest to build |
| Frontend v2 | React + Tailwind + shadcn/ui | Production quality |
| Deployment | Docker Compose → Railway/Render | Simplest managed infra |

---

## Key Design Decisions

### Why LangGraph over raw LangChain?
LangGraph gives you an explicit state machine with typed state, conditional edges, and built-in retry logic. The critic→planner feedback loop is a single edge addition, not custom control flow hacking.

### Why Tavily over SerpAPI?
Tavily returns clean, LLM-ready content (not raw HTML links). It handles JavaScript-rendered pages and provides relevance scores out of the box.

### Why ChromaDB → Qdrant migration path?
ChromaDB is zero-config for development. Qdrant has a production-grade gRPC API, filtering, and horizontal scaling. Since both use the same embedding interface, migration is a config swap.

### Why RAGAS from day one?
Shipping without eval means you have no signal on whether your changes improve or regress quality. RAGAS gives automated scores for faithfulness and answer relevance that you can track per commit.

### Why claim-level verification vs. document-level?
Document-level verification ("is this source credible?") misses intra-document contradictions. Claim-level extraction + entailment scoring catches contradictions across sources at the sentence level.

---

## Suggested Follow-Up Enhancements (Post-v1)

1. **Memory across sessions** — store past research as a personal knowledge base; surface related past reports when a new query arrives
2. **Fine-tuning dataset** — collect user feedback (section ratings) to build a preference dataset for fine-tuning the Writer Agent
3. **Multi-modal support** — extract charts/figures from PDFs using GPT-4V; include in report
4. **Streaming reports** — stream Writer Agent output token-by-token to the frontend via Server-Sent Events
5. **Agent introspection UI** — real-time LangGraph state visualization showing which agent is active, what tasks are queued, confidence scores per claim
