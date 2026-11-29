# research-RAG-agent

A retrieval-augmented, multi-agent question answering service over chapters of the FAA Pilot's Handbook
of Aeronautical Knowledge (PHAK). Every answer cites the handbook passage it came from, and the system
declines when the sources do not support an answer. It is deployed to Google Cloud Run, tested in
Azure Pipelines, and measured with a passage-level evaluation harness.

> Status: working prototype, no public users yet. Numbers below are measured on my own small test set
> (see Limitations). Nothing here is claimed that has not been run.

## Results

Retrieval quality on a 59-question golden set (5 chapters, k=5). "Chunk" scoring counts a hit only when a
retrieved passage contains the evidence quote, which is stricter than checking the document.

| Pipeline | chunk recall@5 | chunk MRR | doc recall@5 | doc MRR |
|---|---|---|---|---|
| BM25 (keyword) | 0.890 | 0.798 | 0.966 | 0.936 |
| Dense (Gemini embeddings) | 0.898 | 0.766 | 0.949 | 0.958 |
| Hybrid (BM25 + dense, RRF) | 0.915 | 0.862 | 0.958 | 0.963 |
| Hybrid + LLM reranker | 0.975 | 0.912 | 0.992 | 0.970 |

Agent layer vs. a simple retrieve-and-answer baseline: in a small 11-question test the agent did not
improve answer quality and used more model calls. The full comparison (`ragassist.eval.answer_eval`)
is still to be run, so no quality claim is made for the agent.

One live Cloud Run request (agentic mode): 4 model calls, 2,102 input tokens, 62 output tokens, about
3 seconds end to end.

## How it works

```
FAA chapters (markdown)
      |  sentence-aware chunking (section parents, content hashes)
      v
 BM25 index  +  Gemini embeddings (saved to index.npz)
      |
      v  hybrid search, Reciprocal Rank Fusion  ->  top 20 candidates
      v  LLM listwise reranker                  ->  top 5 passages
      v
 Agent layer (plain Python)
   router    rewrites the question into a search query, or declines
   answerer  writes a short answer that cites passages
   critic    checks the answer against the passages; if unsupported it
             proposes a new query and retries (up to 3 times), then declines
      v
 FastAPI /ask  ->  Cloud Run  (API key from Secret Manager, IAM login required)
```

Design notes are in [docs/design.md](docs/design.md). Bugs I hit and what I learned are in
[docs/postmortems.md](docs/postmortems.md).

## Evaluation

- Golden set: 59 answerable questions (fact, explain, cross-chapter) with exact source quotes, plus 6
  questions the handbook cannot answer. Quotes are checked by script against the corpus.
- Metrics: recall@k and MRR, scored at passage level and document level.
- The CI gate fails the build if chunk recall drops below a threshold.
- Answer eval uses an LLM judge for correctness and a decline rate for unanswerable questions.

## Deployment and CI

- Cloud Run (private, IAM-authenticated, max 2 instances), GEMINI_API_KEY from Secret Manager,
  6 requests per minute per IP limit. Steps are in [docs/deploy-cloud-run.md](docs/deploy-cloud-run.md).
- Azure Pipelines CI (`azure-pipelines-ci.yml`) runs ruff, pytest, and the eval gate on Ubuntu and
  Windows. The Windows job exists because of a real encoding bug, see the postmortems.
- `azure-pipelines.yml` is a full build and deploy pipeline that has not been run yet.

## Run it locally (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,api,gcp]"
$env:GEMINI_API_KEY = "your key from Google AI Studio"   # never commit this

pytest
python -m ragassist.eval.run_eval --corpus data/phak/corpus --golden data/phak/golden.jsonl `
  --modes bm25 dense hybrid hybrid+rerank --embedder gemini --k 5
python scripts/build_index.py
uvicorn ragassist.api:app --port 8080
```

Free-tier Gemini keys have low daily limits. Model names change over time, so set `ROUTER_MODEL` and
`GENERATION_MODEL` as needed (`python scripts/list_models.py` shows what your key supports).

## Repository layout

```
src/ragassist/
  ingestion/chunking.py     sentence-aware chunks with parent ids and hashes
  retrieval/                BM25 + dense + RRF (hybrid.py), Gemini embedder, reranker
  agents/agentic.py         router, answerer, critic, baseline
  eval/                     metrics, retrieval eval, answer eval
  service.py, api.py        saved-index service and FastAPI app
data/phak/                  corpus (markdown), golden questions, SOURCES.md
tests/                      unit tests (no network needed)
docs/                       design, postmortems, deploy guide
```

## Limitations

- 59 questions only, written from the same text being searched, which favors keyword overlap.
- Questions and answers were drafted with AI help. Source quotes are script-checked; I am still
  reading the answers myself.
- Only 5 chapters, from an older handbook edition, so some content (such as drone rules) is dated.
- The vector index is an in-memory array, not a vector database.
- Cost per request is not reported because model prices change and I have not added a verified price table.
- The agent layer is plain Python, not a framework such as ADK.
- Source material is US government work, see [data/phak/SOURCES.md](data/phak/SOURCES.md). This is a
  study aid and must not be used for flight decisions.

## Roadmap

- [ ] Verify all golden answers, grow the set to 100+ questions, add the rest of chapters 5 and 8
- [ ] Tokens per second and cost per request in the API response
- [ ] OpenTelemetry traces to Cloud Trace, one span per agent step
- [ ] MCP server exposing the retriever
- [ ] ADK version of the agent layer and a full agent vs. baseline evaluation
- [ ] Real vector database (pgvector or Vertex AI Vector Search)
- [ ] Structured-data path (text-to-SQL over a small table)
- [ ] Deploy stage in Azure Pipelines using Workload Identity Federation
