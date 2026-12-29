<div align="center">

<h1>The GHGI Ledger</h1>
<p><strong>Seattle BEPS emissions pre-assessment</strong></p>

<p>
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-008878?style=flat-square&amp;logo=fastapi&amp;logoColor=white" />
  <img alt="React" src="https://img.shields.io/badge/React-087EA4?style=flat-square&amp;logo=react&amp;logoColor=white" />
  <img alt="LightGBM" src="https://img.shields.io/badge/LightGBM-467542?style=flat-square" />
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-544390?style=flat-square&amp;logo=langgraph&amp;logoColor=white" />
  <img alt="MongoDB" src="https://img.shields.io/badge/MongoDB-126645?style=flat-square&amp;logo=mongodb&amp;logoColor=white" />
  <img alt="Docker" src="https://img.shields.io/badge/Docker-1669BE?style=flat-square&amp;logo=docker&amp;logoColor=white" />
</p>

<p>
  <a href="#run-with-docker"><strong>Run with Docker</strong></a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#api-examples">API examples</a> ·
  <a href="ml_pipeline/01_eda_and_modeling.ipynb">Notebook</a> ·
  <a href="docs/verification_log.md">Evaluation</a>
</p>

</div>

A full-stack application for property managers and energy auditors in Seattle. Before an on-site audit, and before a
full year of utility bills is available, it estimates a building's annual greenhouse-gas emissions and GHG intensity
(GHGI) from its physical profile and fuel connections only. It then compares the estimate with the targets of the
Seattle Building Emissions Performance Standard (BEPS) and produces a cited assessment, a staged retrofit plan and
an audit record.

![GHGI assessment, emissions targets and electrification scenarios](docs/assessment.png)

> **Leakage rule**<br>
> the model only sees fields the API can collect before an audit (6 required, 6 optional). Metered
> energy, EUI, ENERGY STAR score and emission-intensity fields never reach the model. If a client sends them, the API
> ignores them and lists them in `input_audit.ignored_fields`.

## Architecture

```
 web  (React 18 + Vite + Tailwind, served by nginx on :8080)
      Assess | Model | Rulebook | Ledger
        |  /api/*, /health, /docs  (nginx reverse proxy)
        v
 api  (FastAPI on :8000)
      /api/v1/predict   LightGBM pipeline, missing-field check, OOD check, BEPS rules
      /api/v1/qa        hybrid retrieval (dense + BM25, RRF) + MMR, answer with enforced citations
      /api/v1/agent     LangGraph state graph, three routes (see below)
      /api/v1/audits, /api/v1/history, /api/v1/model, /health
        |                       |                         |
        v                       v                         v
 MongoDB 7               ChromaDB 1.5.9             Zhipu BigModel (hosted API)
 compliance_audits,      1,170 chunks, cosine       glm-5.3 (LLM and judge),
 interactions                                       embedding-3 (1024-d)
```

| Layer | Technology |
|---|---|
| Front end | React 18.3, Vite 5, Tailwind 3, served and proxied by nginx |
| Back end | FastAPI (OpenAPI at `/docs`), Pydantic Settings |
| Agent | LangGraph `StateGraph` with three LangChain tools |
| LLM and embeddings | Hosted OpenAI-compatible API: Zhipu `glm-5.3` and `embedding-3` |
| Application database | MongoDB 7 (`compliance_audits`, `interactions`) |
| Vector store | ChromaDB in its own container (metadata: `source`, `page`, `page_end`, `doc_title`, `chunk_type`) |

## Run with Docker

The front end and back end are published as public images on Docker Hub:

| Service | Image |
|---|---|
| Back end (FastAPI) | [`winstonlll/beps-api:latest`](https://hub.docker.com/r/winstonlll/beps-api) |
| Front end (React + nginx) | [`winstonlll/beps-web:latest`](https://hub.docker.com/r/winstonlll/beps-web) |

`docker-compose.yml` pulls these two images plus `mongo:7` and `chromadb/chroma:1.5.9`, so one command starts the
whole stack. Only `docker-compose.yml` and a `.env` file are needed; no source checkout or build is required.

```bash
cp .env.example .env          # set LLM_API_KEY (Zhipu BigModel key)
docker compose up -d          # pulls the images, then starts mongodb, chromadb, api, web
docker compose ps             # wait until api and web are "healthy"
docker compose down           # stop (add -v to also delete the database volumes)
```

To build the images from source instead of pulling them:

```bash
docker compose -f docker-compose.build.yml up --build
```

- Web app: http://localhost:8080
- API docs: http://localhost:8000/docs (also proxied at http://localhost:8080/docs)
- On first start the API fills an empty Chroma collection by running `knowledge_base/ingest.py` in the background
  (about 40 s; `/health` shows `chromadb.ingest: ready` when done).
- Without a key, `/health` and `/api/v1/predict` work normally, and `/api/v1/qa` and `/api/v1/agent` return a
  structured `degraded` response (the agent includes the model-only estimate) instead of an error.

Secrets are injected at run time from `.env` only. `.env` is excluded by `.gitignore` and `.dockerignore`, so the
images contain no credentials.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `LLM_API_KEY` | none | Key for the hosted LLM and embedding API (set in `.env`) |
| `LLM_BASE_URL` | `https://open.bigmodel.cn/api/paas/v4` | OpenAI-compatible endpoint |
| `LLM_MODEL` | `glm-5.3` | Generation and judge model |
| `LLM_REASONING_EFFORT` | `high` | GLM-5.x reasoning level (low, high, max) |
| `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | `embedding-3`, `1024` | Embedding model |
| `MONGO_URI`, `MONGO_DB` | `mongodb://localhost:27017`, `beps_platform` | Set to the container by compose |
| `CHROMA_HOST`, `CHROMA_PORT` | empty, `8000` | Empty host means an embedded local store (development) |
| `AUTO_INGEST` | `true` | Fill an empty vector store on start-up |
| `BORDERLINE_BAND_PCT` | `15` | Width of the borderline band around the target |
| `AGENT_MAX_TOOL_ROUNDS`, `AGENT_MAX_SCENARIOS` | `6`, `6` | Limits for the agent's planning loop |

### Using your own API key or provider

No key is included, so set your own in `.env` before the first start. With a Zhipu BigModel key, only `LLM_API_KEY`
is needed; the other values already have working defaults.

To use another OpenAI-compatible provider, also change these values:

```bash
LLM_API_KEY=<your key>
LLM_BASE_URL=<provider base URL, without /chat/completions>
LLM_MODEL=<chat model>
# leave empty if the model does not accept reasoning_effort
LLM_REASONING_EFFORT=
EMBEDDING_MODEL=<embedding model>
EMBEDDING_DIMENSIONS=<vector size supported by that model>
```

- One base URL and one key serve both chat and embeddings, so the provider must offer both.
- The chat model must support function calling and JSON mode, and accept `max_tokens` and `temperature`.
- The embedding endpoint must accept the `dimensions` parameter.
- After changing the embedding model, run `docker compose down -v` and start again so the documents are embedded
  again. This also deletes the stored audits and conversations.

The application has been tested with Zhipu only.

## Local development (without Docker)

```bash
# Local runs need the full chromadb package (embedded store); the container uses chromadb-client
grep -v chromadb-client apps/api/requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt chromadb==1.5.9 xgboost seaborn jupyter
python data/scripts/fetch_assets.py                      # download the CSV and the three PDFs, then check them
jupyter nbconvert --to notebook --execute --inplace ml_pipeline/01_eda_and_modeling.ipynb
python knowledge_base/ingest.py                          # idempotent (--force rebuilds, --dry-run only chunks)
python knowledge_base/evaluate_rag.py                    # writes knowledge_base/eval_report.json
cd apps/api && uvicorn app.main:app --port 8000          # needs a local MongoDB
cd apps/web && npm install && npm run dev                # http://localhost:5173, proxied to :8000
pytest apps/api/tests/test_core.py -q                    # offline tests (mongomock, no key needed)
```

## API examples

```bash
# 1) Prediction. Missing required fields return insufficient_info; no defaults are filled in.
curl -X POST localhost:8000/api/v1/predict -H "Content-Type: application/json" -d '{
  "primary_property_type":"Office","property_gfa_building":250000,"year_built":1985,
  "has_natural_gas":true,"has_steam":false,"has_electricity":true}'
# -> predicted_total_ghg_mtco2e, estimated_ghgi_kgco2e_per_sf, prediction_uncertainty_band_pct,
#    beps_covered, building_size_tier, is_all_electric, out_of_distribution (+ ood_details),
#    compliance_flag, beps_assessment (status, targets, schedule), input_audit

# 2) Question answering with citations; refuses when the documents have no answer
curl -X POST localhost:8000/api/v1/qa -H "Content-Type: application/json" \
  -d '{"question":"What distinguishes BEPS Path A, Path B and Path C?"}'

# 3) Agent, single-building assessment (predict -> regulation and retrofit search -> audit record)
curl -X POST localhost:8000/api/v1/agent -H "Content-Type: application/json" -d '{
  "message":"Assess this 1962 office building and give a staged retrofit roadmap.",
  "building_input":{"primary_property_type":"Office","property_gfa_building":185000,"year_built":1962,
                    "has_natural_gas":true,"has_steam":true,"has_electricity":true}}'

# 4) Agent, what-if analysis: the LLM plans its own tool calls
curl -X POST localhost:8000/api/v1/agent -H "Content-Type: application/json" -d '{
  "message":"If this 1985 gas-heated office were fully electrified, how would its GHGI and BEPS status change? Record an audit for the current building.",
  "building_input":{"primary_property_type":"Office","property_gfa_building":250000,"year_built":1985,
                    "has_natural_gas":true,"has_steam":false,"has_electricity":true}}'
# -> intent=scenario_analysis, scenarios[] (kind, changed_vs_baseline, status), audits[], plan steps in tool_trace

# 5) Audit records and conversation log
curl "localhost:8000/api/v1/audits?status=NON_COMPLIANT_ACTION_REQUIRED"
curl "localhost:8000/api/v1/audits/<audit_id>/export?format=md"
curl  localhost:8000/api/v1/history
```

## Design notes

**Data.** City of Seattle Building Energy Benchmarking CSV (2015-2025, 38,309 rows). The current export renames two
columns (`PrimaryPropertyType` is now `EPAPropertyType`, `PropertyGFABuilding(s)` is now `PropertyGFABuildings`);
the notebook maps them explicitly. Only the latest valid year of each building is kept (3,654 buildings), so the
same building cannot appear in both the training and the test set. `TotalGHGEmissions` in the dataset uses the BEPS
emission factors (electricity 0.0058, gas 0.053, steam 0.081 kgCO2e/kBtu), so GHGI = total x 1000 / floor area
matches the regulation's definition.

**Scope.** The platform assesses single buildings. Campus, master and portfolio records (more than 3 buildings, or a
name containing campus or master) follow separate BEPS rules; they are excluded from training, and at inference
`number_of_buildings > 3` is flagged as out of distribution. Manufacturing and industrial plants are exempt.

**Model.** `TransformedTargetRegressor` (log1p / expm1) around LightGBM, with a positive monotone constraint on
`property_gfa_building`. Scaling the floor area of 300 random test buildings gave no decreasing prediction.

**Compliance status.** Decided by rules in `apps/api/app/services/beps_rules.py`, with values taken from the
official PDFs; the LLM only writes the narrative. GHGI within ±15% of the 2031-2035 target gives
`BORDERLINE_REVIEW`, above that `NON_COMPLIANT_ACTION_REQUIRED`, and below it (or all-electric) `COMPLIANT`. An
out-of-distribution input is never marked compliant without review.

**Agent (`apps/api/app/agent/`).** One LangGraph `StateGraph`. The `understand` node asks the LLM for the intent and
for building values stated in the message, then routes:

1. `policy_question`: hybrid retrieval, then an answer that must cite the retrieved passages.
2. `building_assessment`: a fixed, reproducible pipeline for one building:
   `predict -> retrieve (regulation and retrofit searches in parallel) -> compose -> persist_audit`.
   When a required field is missing it stops at `missing_info` and stores nothing.
3. `scenario_analysis` (what-if questions, comparisons, option ranking): the `agent_plan <-> agent_act` loop in
   `planner.py`. Through function calling the LLM decides which tools to call, with which arguments, how many times
   (independent calls can run in the same round) and whether to store an audit. Tool results go back to the LLM
   until it answers; `agent_finalize` then checks the citations and builds the scenario table.

Checks enforced in code rather than in the prompt:
- The compliance status only comes from the rule layer.
- A `baseline_variant` scenario is the user's input plus explicit `overrides`, so the as-is scenario cannot contain
  values the LLM made up. A `separate_building` is another building described in the message. Every override is
  shown to the user.
- An audit can only be stored for a scenario that was predicted successfully in the same run, once per scenario.
- Tool arguments are validated with Pydantic. Invalid arguments, unknown tools and back-end errors are returned to
  the LLM as error results instead of failing the request.
- Tool rounds and scenarios are capped (`AGENT_MAX_TOOL_ROUNDS`, `AGENT_MAX_SCENARIOS`). When the budget is used up
  the LLM gets no more tools and must answer.
- Every citation in the final answer is checked against the passages retrieved in that run. Malformed tags are
  normalized first; citations that point outside the evidence are removed.

The three tools are implemented once in `tools.py` and shared by the fixed pipeline and the planner. The function
schemas shown to the LLM are generated from the Pydantic models.

**RAG.** PDFs are parsed with pymupdf and running headers and footers are removed. Body text is chunked across page
breaks (800 characters, 150 overlap) and keeps its first and last page. Target tables and timeline pages are kept
whole, with a row-by-row restatement parsed from the same page. Retrieval runs the original question plus
LLM-generated sub-queries (merged round-robin), each through dense search and BM25 fused with RRF, then MMR and
neighbour-chunk expansion. After generation every `[Source: file, p.N]` tag is checked against the retrieved
passages.

**Front end.** Four views: Assess (case files, building dossier and the agent conversation, with a findings spread
showing a building elevation against its allowance and the 2027-2050 target schedule), Model (direct calls to the
prediction endpoint), Rulebook (answers with sources as margin notes) and Ledger (stored audits and conversations).

## Repository layout

```
apps/api/            FastAPI service: app/ (routes, config, schemas, services, agent), tests/, Dockerfile
apps/web/            React front end, nginx config, Dockerfile
ml_pipeline/         01_eda_and_modeling.ipynb, beps_features.py (feature contract), artifacts/
knowledge_base/      ingest.py, evaluate_rag.py, eval_report.json
data/                scripts/fetch_assets.py, docs/ (the three PDFs), raw/ (CSV, downloaded by the script)
docs/                verification_log.md (test and evaluation results)
docker-compose.yml        mongodb, chromadb, api, web (pulls the published images)
docker-compose.build.yml  same stack, built from source
```
