# Test and evaluation log

Numbers below are copied from command output (Windows 11, Python 3.11.9, Docker 29.9.3, Compose v5.7.1).
Where a target was not fully met, the reason is given.

## 1. Data sources and baseline checks

`python data/scripts/fetch_assets.py` writes `data/raw/assets_manifest.json`.

| Asset | Size | Check |
|---|---|---|
| Building_Energy_Benchmarking_Data__2015-Present.csv | 17,094,143 B | 38,309 rows x 46 columns, DataYear 2015-2025, 3,871 buildings |
| BEPS-Policy-Guide.pdf | 3,995,608 B | 4 pages, 8,918 text characters |
| BEPS-GHGI-Targets.pdf | 273,129 B | 2 pages, 6,026 text characters |
| EPA_BUM.pdf | 4,338,891 B | 265 pages, 730,660 text characters |

The live CSV renames two columns (`PrimaryPropertyType` to `EPAPropertyType`, `PropertyGFABuilding(s)` to
`PropertyGFABuildings`); the fetch script checks the new names and the notebook maps them. Numeric columns arrive as
comma-formatted strings and are parsed.

Baseline check (notebook section 4.1): default LightGBM on the whitelisted raw features, `log1p` target, evaluated on
a 20% split carved out of the training set so the final test set stays untouched.

```
BASELINE default LightGBM holdout: {'RMSE': 97.5478, 'MAE': 38.0733, 'R2': 0.5292, 'R2_log': 0.8056, 'RMSLE': 0.6215}
BASELINE CHECK  R2(log1p target) >= 0.65 : PASS (0.8056)
                R2(original MTCO2e scale)   : 0.5292 below 0.65
```

The check uses the log scale the model is trained on. R2 on the original scale is driven by a few very large
emitters (its CV standard deviation is 0.15-0.19), so it is reported but not used as the threshold.

PDF extraction: pymupdf reads `BEPS-GHGI-Targets.pdf` p.1 as clean text. All 24 building-activity rows x 4 intervals
are parsed (`knowledge_base/ingest.py --dry-run`), e.g. `Office: 2031-2035 = 0.81; 2036-2040 = 0.47`. The p.2
emission-factor table is also readable.

## 2. Data mining and regression (`ml_pipeline/01_eda_and_modeling.ipynb`)

Run end to end with `jupyter nbconvert --execute --inplace`, no errors, all outputs and figures kept.

| Item | Result (from notebook output) |
|---|---|
| Cleaning | demolished -329, missing target -1,236, no electricity record -110, campus/master/portfolio -827, manufacturing/industrial (exempt) -108, GHGI outside the 0.5-99.5% quantiles -38 buildings |
| Cross-year leakage | latest valid year per `OSEBuildingID`: 3,654 buildings; train and test share no building (asserted) |
| Feature whitelist | asserted `X.columns == INPUT_FIELDS` and no overlap with the 14 metered or derived energy columns |
| Figures | GHGI by property type, age vs GHGI by fuel, all-electric (median GHGI 0.152) vs fossil (0.922), Spearman heatmap |
| Split | train 2,923 / test 731 (80/20, seed 42) |
| Ablation (5-fold CV on train) | raw features RMSLE 0.6378 ± 0.0236 vs raw + all engineered 0.6443 ± 0.0267; forward selection (gain > 0.002 in at least 4 of 5 folds) kept no engineered feature |
| Five algorithms (5-fold CV) | LightGBM RMSLE 0.6378 ± 0.0236 · MLP 0.6379 ± 0.0241 · XGBoost 0.6487 ± 0.0226 · Ridge 0.6529 ± 0.0253 · RandomForest 0.6549 ± 0.0168 |
| Significance, top two | LightGBM vs MLP: paired t p = 0.986, Wilcoxon p = 1.0, not significant; the simpler and faster LightGBM is chosen |
| Monotone constraint | `property_gfa_building` +1 (`monotone_constraints_method="advanced"`) |
| Tuning (RandomizedSearchCV, 40 draws) | CV RMSLE gain 0.0092 > paired-difference SE 0.0037, and the train-validation gap fell from 0.225 to 0.127, so the tuned parameters are kept |
| Final CV (train) | RMSLE 0.6287 ± 0.0250, R2 (log) 0.8039 ± 0.0140, R2 0.4977 ± 0.1477 |
| Holdout test (used once) | RMSLE 0.6823, R2 (log) 0.7789, R2 (original) 0.5702, MAE 52.1, RMSE 140.6 MTCO2e |
| Sensitivity scans | 4 profiles: floor-area scans all monotone, neighbouring decades differ by at most 23%, all-electric below gas in every profile |
| Monotonicity audit | 300 random test buildings, floor area x1 to x3: 0 violations |
| Error analysis | weakest types: Other (RMSLE 0.99), Self-Storage (0.99), Multifamily LR (0.95); best: Multifamily Housing 0.50, Hotel 0.53. Process loads are unknown before an audit |
| Uncertainty | out-of-fold absolute relative error p50 0.32, p68 0.51, p80 0.72; the API band is ±51.1% overall and 36.9% (multifamily) to 125.7% (self-storage) by type |
| K-Means | elbow and silhouette pick k = 3 (0.329); ARI over 6 seeds (15 pairs) mean 0.9979, min 0.9962; three profiles: old small fossil-heavy high intensity, newer large mixed fuel, mid-age small near all-electric low intensity |
| OOD detector | p01-p99 bounds for 6 numeric fields + IsolationForest (log floor area, year built); file 418 KB; a 5,000,000 SF input is flagged |

Artifacts: `model_pipeline.joblib`, `ood_detector.joblib`, `model_metadata.json` (input contract, valid categories,
CV and test metrics, residual bands).

## 3. Knowledge base (`knowledge_base/`)

`python knowledge_base/ingest.py`: 1,170 chunks (Policy Guide 11, GHGI Targets 2, EPA manual 1,157; 25 whole-page
table chunks), 39 s with `embedding-3`. A second run reports `up to date (1170 chunks) - nothing to do`.

`python knowledge_base/evaluate_rag.py`: 10 questions (3 single-document, 2 multi-document, 2 easily confused,
3 with no answer in the documents), k = 3, 3 repeats, generator and judge `glm-5.3`.

| Metric (k = 3) | mean | min-max over 3 runs |
|---|---|---|
| Source Hit@3 | 1.000 | 1.000-1.000 (dense-only baseline 1.000) |
| MRR@3 | 1.000 | 1.000-1.000 (dense-only baseline 0.929) |
| Document coverage@3 (multi-document) | 0.881 | 0.881 |
| Citation integrity | 1.000 | 0 citations outside the evidence (43 citations in total) |
| Abstention accuracy | 1.000 | strict refusals 1.000 |
| False abstention on answerable questions | 0.000 | 0.000 |
| Key-fact recall | 0.952 | 0.929-0.964 |
| Judge faithfulness / correctness (out of 5) | 5.00 / 4.97 | correctness 4.9-5.0 |

How the retriever got here: the first version used dense retrieval with MMR, chunks bounded by pages and loose
refusal detection. It reached Hit@3 1.0 but refused 29% of answerable questions and recalled 0.67 of the key facts;
multi-document questions missed the emission-factor page, and EPA stage 5 sat on the following page. Cross-page
chunks with `page`/`page_end`, BM25 + dense fusion, query decomposition, neighbour expansion and treating "token +
citations" as a partial answer brought false refusals to 0. Decomposition on its own sometimes drifted away from the
target table (Hit@3 0.95), so the original question is now always the first retrieval list, merged round-robin with
the sub-queries. Gold pages were not changed after seeing results.

## 4. API, agent and tests (`apps/api/`)

`pytest apps/api/tests/test_core.py -q`: 30 passed locally and 30 passed inside the api container.

Covered: monotonicity in floor area (4 profiles); out-of-distribution flags (5 M SF, more than 3 buildings); each
required field missing gives `insufficient_info` with no estimate; leakage fields ignored without changing the
prediction; invalid property type; size tiers and coverage; status distribution over 160 predictions (not all
non-compliant, all-electric always compliant); the ±15% borderline rule; no-key `/agent` and `/qa` return
`degraded` (HTTP 200, conversation still logged); `/health`; the predict tool over HTTP; the persist tool with the
audit filter and Markdown/JSON export; the fixed pipeline stops at `missing_info` without an audit. Planner loop:
parallel tool calls and a single audit for the as-is scenario; invented and malformed citations removed; audits
refused for scenarios without an estimate; the baseline cannot be overwritten; missing fields reported when the LLM
skips prediction; invalid arguments and unknown tools rejected; the round budget forces an answer; generated
function schemas contain no `$ref` or `anyOf`.

Live runs against `glm-5.3` (compose stack):

| Request | Route and tool sequence | Result |
|---|---|---|
| Form: 1985 gas office, 250,000 SF; "what if fully electrified? record the current building" | scenario_analysis: 2 predictions + 2 searches in one round, then persist, then answer | as-is GHGI 0.53, electrified 0.20 (target 0.81); one audit (as-is); valid citations only |
| Text only: compare a 1962 gas + steam office (185,000 SF) with a 2019 all-electric mid-rise (80,000 SF) | scenario_analysis: as-is + separate_building, 3 searches over 2 rounds, 2 audits | office 2.38 vs 0.81, action required; apartments 0.087, compliant; each with its own tier schedule |
| Text only: "will my 1975 gas office comply if electrified?" (no floor area or fuel details) | scenario_analysis: prediction refused for missing fields, one search | `insufficient_info`, asks for the floor area, nothing guessed, no audit |
| Form: 1962 office, "assess and give a staged retrofit roadmap" | building_assessment (fixed pipeline) | action required, audit stored, 7 citations |
| "What distinguishes BEPS Path A, Path B and Path C?" | policy_question | cited answer |

Problems found in the live runs and fixed: a single-building "assessment + roadmap" request was routed to the planner
(intent definitions tightened); with incomplete input the LLM filled the as-is scenario with guessed fuel flags
(scenarios are now baseline + explicit overrides); a malformed citation tag passed validation (tags are normalized
before checking).

## 5. Docker and front end

`docker compose up --build -d`: mongodb, chromadb, api and web all healthy. On first start the API found the Chroma
container empty and ingested 1,170 chunks (about 40 s). `/health` reports ok for api, model_pipeline, ood_detector,
mongodb, chromadb and llm. `/docs` returns 200.

Front end, checked in a browser at http://localhost:8080: the what-if case file runs end to end (findings with the
building elevation, the 2027-2050 target schedule, two scenario elevations, the stored audit number, a 10-step
dispatch log and the cited sources); the Model view updates from live `/predict` calls; the Rulebook answers with
margin notes; the Ledger lists the audits and opens each one as a document with Markdown and JSON export.

Credential check: the key string was searched for in the api image file system, `docker image inspect`,
`docker history --no-trunc` and every repository file except `.env`: no matches. The key is only injected at run
time through `env_file: .env`.

## 6. Known limitations

1. Pre-audit features explain about 78-80% of the variance on the log scale. The error for a single building is
   wide (±51% at p68), which is why the borderline band and the on-site verification wording exist.
2. The mapping from ESPM property types to BEPS activity types uses direct name matches. "Mixed Use", "Other" and
   "Distribution Center" are approximate and flagged, because the Director's Rule appendix is not in the knowledge base.
3. The hosted LLM is not bit-reproducible, so RAG metrics are reported as mean, min and max over three repeats.
4. The local Python environment has an unrelated package (`mlxtend`) that asks for scikit-learn 1.8 or later; the
   project pins 1.6.1 to match the trained pipeline.
