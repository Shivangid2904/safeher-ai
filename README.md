# SafeHer AI

## Geospatial Intelligence & Agentic AI for Evidence-Based Safer Travel

**Status:** Research prototype — **frozen** at the current research-backed stage. Milestones 1–9 completed; Milestone 10-A research complete; supervised incident ML deferred (insufficient genuine labelled data).

SafeHer AI is a geospatial safety platform designed to recommend routes using multiple dimensions of evidence — not simply the shortest or fastest path. The platform combines OpenStreetMap road-network data, a deterministic rule-based risk index, community incident reporting with spatiotemporal decay, safe-haven proximity analysis, and explainable route safety scoring.

**Research geography:** Vijayawada, Andhra Pradesh, India.

> SafeHer AI does not claim that any route is completely safe. It provides evidence-based, explainable route safety analysis.

---

## Table of Contents

- [Project Vision](#project-vision)
- [Current Status](#current-status)
- [System Architecture](#system-architecture)
- [Completed Milestones (1–6)](#completed-milestones-1-6)
- [API Reference](#api-reference)
- [Current Data & Known Limitations](#current-data--known-limitations)
- [Milestone 7 — Incident Data Audit & Provenance Design](#milestone-7--incident-data-audit--provenance-design)
- [Roadmap (Milestones 8–13)](#roadmap-milestones-8-13)
- [Technology Strategy](#technology-strategy)
- [Research & Ethical Principles](#research--ethical-principles)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Project Status & Research Limitations](#project-status--research-limitations)
- [Documentation](#documentation)

---

## Project Vision

Traditional navigation systems optimise routes based on travel time or distance.

SafeHer AI answers a different question:

> "What is the safest route given the current conditions?"

The platform evaluates routes using:

- **Road infrastructure** — road class, segment length, connectivity (from OpenStreetMap).
- **Street-lighting information** — OSM `lit` tagging where available (currently sparse; see [Known Limitations](#current-data--known-limitations)).
- **Community-reported incidents** — harassment, stalking, poor lighting, unsafe areas, suspicious activity.
- **Spatial and temporal incident patterns** — distance-decayed, 7-day-window risk penalties.
- **Safe havens** — nearby police stations, hospitals and pharmacies.
- **Explainable risk analysis** — deterministic scoring with human-readable factor attribution.

The long-term direction is **Geospatial Intelligence and Agentic AI for Evidence-Based Safer Travel**: machine-learned risk signals, conditional computer-vision infrastructure evidence, and a controlled LangGraph agent that orchestrates the existing deterministic services — without ever inventing routes, incidents, geometry or scores.

---

## Current Status

| Area | Status |
|---|---|
| Milestones 1–6 (spatial infra → explainable safety analysis) | **COMPLETED** — verified against the running application (Dec 2026 recovery audit) |
| Leaflet frontend | **COMPLETED** — route planning, mode selection, risk visualisation, incident reporting, safety panel |
| Milestone 7 — incident data audit & provenance design | **COMPLETED (research)** |
| Milestone 8-A — provenance migration | **COMPLETED** — 4 columns applied; 200 synthetic / 2 test / 2 unknown |
| Milestone 8-B — safe reporting workflow | **COMPLETED** — verified-only routing eligibility, provenance on new submissions, internal verification CLI, pytest suite (41 tests). Consent-record & moderator-auth gaps remain open |
| Milestone 9 — incident intelligence | **COMPLETED (engineering)** — Pydantic extraction (rules-based, **no LLM provider integrated**), Sentence Transformers embeddings (pgvector), duplicate-candidate detection + CLI human review. **No supervised incident classifier trained.** |
| Real-report community pilot (~30 reports) | **NOT STARTED** — protocol documented only; **no real community incident dataset currently exists** |
| Milestone 10-A — dataset discovery & feasibility audit | **COMPLETED (research-only)** — no public incident-level Vijayawada dataset verified; supervised ML not justified (`research/milestone_10a_dataset_discovery_report.md`) |
| Milestones 10-B–13 (ML → conditional CV → agentic AI → demonstration) | **NOT STARTED / PLANNED** |

**Open blockers before real data collection:** no consent-record mechanism for submissions; no moderator authentication (verifier/reviewer identities are self-asserted CLI strings); no labelled evaluation set for the M9 duplicate detector; **zero genuine labelled Vijayawada incident records exist** (M10-A).

---

## System Architecture

```
                        Leaflet Frontend (frontend/index.html)
                        served by Flask at /
                                   │
                                   │ fetch() → /api/* (same origin; CORS enabled)
                                   ▼
┌──────────────────────────────────────────────────────────────────┐
│                     Flask REST API (backend/app.py)               │
│                                                                   │
│  routing_bp      POST /api/route          core.routing_service    │
│  analysis_bp     POST /api/route/analyze  + route_analyzer        │
│                                       + safety_score             │
│  safe_havens_bp  GET  /api/safe-havens*   raw SQL → safe_havens   │
│  sri_bp          GET  /api/sri/*          raw SQL → edge_risk_…   │
│  reports_bp      GET/POST /api/reports*   raw SQL → community_…   │
└──────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
        core/routing_service.py — NetworkX DiGraph (in-memory cache)
        core/incident_engine.py — runtime incident penalty overlay
        core/sri_engine.py      — deterministic edge risk scoring
        core/route_analyzer.py  — route → feature extraction
        core/safety_score.py    — 0–100 safety score + explanations
                                   │
                                   ▼
              PostgreSQL 15 + PostGIS (Docker Compose)
              spatial source of truth: road_nodes, road_edges,
              edge_risk_profiles, safe_havens, community_reports
```

### Component responsibilities

| Component | Responsibility |
|---|---|
| `frontend/index.html` | Single-file Leaflet UI: pick start/end (map click or Nominatim geocoding), choose routing mode, view route + edge-risk colouring, safe-haven markers, incident markers, submit reports, view safety-analysis panel. |
| `backend/app.py` | Flask app factory: registers 5 blueprints, warms the graph cache at startup, serves the frontend. |
| `backend/api/*` | Thin HTTP layer: validation, raw SQL queries, response shaping. No business logic. |
| `backend/core/routing_service.py` | Builds the directed `nx.DiGraph` once from PostGIS (`road_nodes` + `road_edges` LEFT JOIN `edge_risk_profiles`), caches it, finds nearest nodes via PostGIS KNN, runs Dijkstra with mode-weighted costs, reconstructs GeoJSON from edge geometries. |
| `backend/core/incident_engine.py` | Computes runtime incident penalties (distance tiers × 3-step time decay, clamped [0,20]) **without mutating the cached graph**. |
| `backend/core/sri_engine.py` | Stateless deterministic SafeHer Risk Index: road-type penalty + lighting penalty + length penalty − safe-haven bonus → 0–100 score. |
| `backend/core/route_analyzer.py` | Stateless extraction of a normalised feature dict from a route result. |
| `backend/core/safety_score.py` | Stateless deterministic 0–100 route safety score, level classification (SAFE → CRITICAL), positive/negative factors, recommendations. |
| `backend/db/models.py` | SQLAlchemy/GeoAlchemy2 models used by `init_db.py`. **Note:** drifts from the live schema (missing `safe_havens`, `severity`, `description`, `created_at`); runtime code uses raw SQL. |
| `backend/scripts/` | Idempotent DB migrations and ingestion/generation scripts, plus manual integration test scripts. |
| `docker-compose.yml` | Custom image `safeher-postgis-pgvector:15-3.3` (built from `docker/postgres-pgvector/Dockerfile` = `postgis/postgis:15-3.3` + pgvector 0.8.0) on host port `${POSTGRES_PORT:-5432}`. |

**Data flow for a route request** (`POST /api/route` and `/api/route/analyze` share the pipeline):

1. Validate coordinates and `mode` (`fastest` | `balanced` | `safest`).
2. Snap endpoints to nearest `road_nodes` via PostGIS `<->` KNN.
3. Load active incident penalties (reports < 7 days, within 200 m of edges).
4. Dijkstra where edge cost combines distance and `effective_risk = clamp(base_SRI + incident_penalty)`.
5. Fetch per-edge geometries → GeoJSON LineString.
6. Enrich: safe havens within 200 m of the route; count of reports within 200 m and 7 days.
7. `/api/route/analyze` additionally extracts features and computes the safety assessment.

**M9 incident intelligence is fully offline.** Extraction, embedding and
duplicate-candidate detection run only via CLI scripts against the two M9
tables (`report_embeddings`, `duplicate_candidates`). They are not part of
the request path and cannot modify SRI, the road graph, report statuses or
routing penalties — duplicate review is a human decision recorded in
`duplicate_candidates` only.

---

## Completed Milestones (1–6)

All six milestones are **COMPLETED** and were re-verified live during the December 2026 recovery audit.

### Milestone 1 — Spatial Infrastructure · COMPLETED
- OSM road-network ingestion via OSMnx for a ~1 km research bbox in Vijayawada.
- PostgreSQL + PostGIS with GiST spatial indexes; geometry validation; nearest-node/edge queries.
- **Verified:** 818 `road_nodes`, 2,007 `road_edges`.

### Milestone 2 — Routing Engine · COMPLETED
- Directed NetworkX graph built once and cached in memory.
- Dijkstra shortest path; GeoJSON Feature output; `/api/route`.

### Milestone 3 — Safe Haven Layer · COMPLETED
- `safe_havens` table (20 records: police stations, hospitals, pharmacies) imported from OSM/Overpass with a `--seed` fallback.
- Nearby-haven spatial queries and 200 m route-proximity linking; Leaflet markers.

### Milestone 4 — SafeHer Risk Index (SRI) · COMPLETED
- Deterministic rule-based edge scoring 0–100 (road type, lighting, segment length, safe-haven proximity).
- Persisted in `edge_risk_profiles` (2,007 rows) with JSONB attribution breakdowns.
- Multi-objective routing modes: `fastest` (distance), `balanced` (0.6·distance + 0.4·risk), `safest` (0.2·distance + 0.8·risk).
- `/api/sri/statistics`, `/api/sri/edge`, `/api/sri/health`.

### Milestone 5 — Dynamic Incident-Aware Routing · COMPLETED
- `POST /api/reports` (validated community submissions), `GET /api/reports`, `/api/reports/nearby`, `/api/reports/statistics`.
- Runtime incident overlay: distance tiers (+20 ≤50 m, +12 ≤100 m, +5 ≤200 m) × time decay (100%/70%/40% over 0–24 h / 1–3 d / 3–7 d), clamped [0,20] per edge. Base SRI and the graph cache are never mutated.
- Verified live: routing, report CRUD and statistics endpoints all functional.

### Milestone 6 — Explainable Route Safety Analysis · COMPLETED
- `POST /api/route/analyze` reuses the full routing pipeline, then extracts features and computes a deterministic 0–100 safety score.
- Levels: SAFE (80–100), LOW RISK (60–79), MODERATE (40–59), HIGH RISK (20–39), CRITICAL (0–19); fixed rule-based confidence 0.95.
- Returns positive/negative factor explanations and contextual recommendations (e.g., "3 safe havens within 200 m", "prefer daytime travel").
- Frontend safety-analysis panel (uncommitted UI work exists in the working tree — see Repository Status).

---

## API Reference

All endpoints are served by the Flask app (`cd backend && python app.py`, port 5000). Health endpoints exist per blueprint.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Serves the Leaflet frontend |
| `POST` | `/api/route` | Compute route. Body: `start_lat, start_lon, end_lat, end_lon, mode?`. Returns distance, node path, risk stats, GeoJSON, nearby safe havens, incident count. |
| `POST` | `/api/route/analyze` | Same body as `/api/route`; returns `{route, analysis}` where analysis contains `safety_score`, `safety_level`, `confidence`, `positive_factors`, `negative_factors`, `recommendations`, `features`. |
| `GET` | `/api/sri/statistics` | Aggregate SRI stats + category distribution over `edge_risk_profiles`. |
| `GET` | `/api/sri/edge?u=<int>&v=<int>` | Full SRI profile for one edge. |
| `GET` | `/api/sri/health` | Liveness. |
| `POST` | `/api/reports` | Submit incident report. Body: `latitude, longitude, category, severity (1–5), description`, optional `incident_occurred_at` (ISO-8601). New reports are stored as `source_type='community'`, `status='PENDING'`; server controls all provenance/verification fields. |
| `GET` | `/api/reports` | All reports. |
| `GET` | `/api/reports/nearby?lat=&lon=&radius=` | Reports within radius (m), distance-sorted. |
| `GET` | `/api/reports/statistics` | Totals by category/severity, latest timestamp. |
| `GET` | `/api/reports/health` | Liveness. |
| `GET` | `/api/safe-havens` | All havens; optional `?category=police\|hospital\|pharmacy`. |
| `GET` | `/api/safe-havens/nearby?lat=&lon=&radius=` | Havens within radius (default 1000 m, clamped 1–5000 m). |
| `GET` | `/api/safe-havens/health` | Liveness. |
| `GET` | `/api/health` | Routing service liveness. |
| `GET` | `/api/analysis/health` | Analysis service liveness. |

Valid report categories (current API): `harassment`, `stalking`, `poor_lighting`, `road_hazard`, `unsafe_area`, `suspicious_activity`. The alias `lighting_failure` is normalised to `poor_lighting` before storage.

---

## Current Data & Known Limitations

Verified during the recovery audit and Milestone 7 research (details: `research/project_recovery_report.md`, `research/incident_data_audit.md`):

- **Road graph:** ~818 nodes; `road_edges` holds 2,007 rows covering ~1 km around (16.5062, 80.6480), Vijayawada. Two directed (u,v) pairs are stored twice with different parallel-edge `key` values, so the cached NetworkX `DiGraph` resolves them to **2,005 edges** (keeps the shorter segment) — pre-existing behaviour since the M4/M5 graph loader, unrelated to M9.
- **Incident data:** 204 reports exist — **none are real community incidents.** Provenance (M8-A, applied): 200 `synthetic` (generator), 2 `test` (`test_reports.py`), 2 `unknown` (manual API submissions, unproven). All are `PENDING`; all predate the 7-day window. Since M8-B, **only `source_type='community'` + `status='VERIFIED'` reports within 7 days and 200 m can affect routing penalties or route incident counts** — currently zero reports qualify.
- **Report status IS now used by the routing engine (M8-B):** only `source_type='community'` + `status='VERIFIED'` reports within the 7-day window contribute penalties/counts. Open gaps: no consent-record mechanism and no moderator authentication — verification is CLI-only (`scripts/verify_report.py`).
- **Lighting data is missing, not "unlit":** all 2,007 edges have `is_lit=false`. This reflects absent OSM `lit` tags and default handling in `populate_road_metadata.py`, **not** observed unlit roads. A future tri-state representation (`lit` / `unlit` / `unknown`) is proposed — **not implemented**.
- **SRI distribution today:** LOW 231, MODERATE 1734, HIGH 42, CRITICAL 0 (avg 38.27, range 10–55).
- **Orphaned prototype:** `backend/flask_api/`, `ml_models/`, `data/synthetic/`, `visualization/`, `test.http` are an early disconnected TensorFlow experiment trained on random synthetic data — not part of the product; do not treat its outputs as real predictions.
- **Dev-grade security posture:** Flask dev server (`debug=True`), wide-open CORS, unauthenticated report submission. Acceptable for research; must be addressed before any public deployment.
- **Uncommitted work:** `frontend/index.html` (Milestone 6 UI) and a `docker-compose.yml` port-configuration change are modified but uncommitted; `frontend/index.html.bak` is untracked.

---

## Milestone 7 — Incident Data Audit & Provenance Design

**Status: research COMPLETE; migration APPLIED under M8-A** (see Roadmap below).

The audit established that none of the 204 existing reports are real community incidents — 200 generator rows, 2 test-script rows, and 2 manual API test submissions of inferred-but-unproven provenance — reconstructed their provenance, and designed a minimal provenance/verification schema extension.

**Proposed schema addition** (4 nullable columns on `community_reports`; existing `status` column is reused as the verification status):

| Column | Purpose |
|---|---|
| `source_type` | Provenance: `synthetic` / `community` / `imported` / `test` / `unknown` |
| `incident_occurred_at` | When the incident happened (nullable; distinct from submission `created_at`) |
| `verified_at` | When verification occurred (nullable; never fabricated) |
| `verified_by` | Verifier identifier (nullable; free text until auth exists) |

The evidence-based classification is: **200 rows → `synthetic`** (generator templates), **2 rows → `test`** (`test_reports.py` artifacts), and **2 rows → `unknown`** (manual API submissions — inferred test traffic, but provenance not conclusively established). Their `PENDING` status, timestamps and descriptions are preserved; no verification or occurrence information is fabricated.

**Research documents:**

- `research/project_recovery_report.md` — full repository/database recovery audit
- `research/incident_data_audit.md` — statistical audit of all 204 reports
- `research/incident_schema_design.md` — field-by-field schema rationale
- `research/milestone_7_migration_plan.md` — idempotent migration SQL, rollback, impact analysis
- `research/real_report_collection_protocol.md` — consent-based ~30-report pilot protocol

---

## Roadmap (Milestones 8–13)

### Milestone 8 — Provenance Migration and Safe Reporting Workflow · COMPLETED

*Establish trustworthy incident data before collecting real reports.*

**M8-A — Provenance migration** · **COMPLETED**
- Backed up `community_reports` (`backups/community_reports_pre_m8a_20261222.sql`), applied the 4-column migration via `backend/scripts/add_provenance_columns.py` (idempotent, transactional, reversible).
- Evidence-based classification applied: 200 generator rows → `synthetic`, 2 test-script rows → `test`, 2 manual submissions → `unknown`. All rows remain `PENDING`; no verification/occurrence data fabricated.

**M8-B — Safe reporting workflow** · **COMPLETED (functionality implemented & tested)**
- `POST /api/reports` now writes `source_type='community'`, `status='PENDING'`, NULL verification fields; accepts optional validated `incident_occurred_at`; server controls all provenance/verification fields (client-supplied values ignored).
- Category handling: `lighting_failure` → `poor_lighting` alias; `road_hazard` added as a new valid category.
- **Verified-only eligibility:** a single shared predicate (`source_type='community' AND status='VERIFIED' AND created_at >= NOW() - INTERVAL '7 days'`) now governs incident penalties (`incident_engine`), route incident counts (`/api/route`, `/api/route/analyze`). PENDING/REJECTED/synthetic/test/unknown reports cannot affect routing.
- Internal verification workflow: `core/verification.py` state machine (PENDING→VERIFIED/REJECTED; VERIFIED restricted to `community` source) exposed only via `scripts/verify_report.py` CLI — **no public verification endpoint exists**.
- pytest suite introduced: `tests/test_m8b_reporting.py` — 41 tests covering the eligibility matrix, API validation, verification transitions, and response-shape regression.
- **Known gaps (open):** no consent-record mechanism for submissions; no moderator authentication — the CLI verifier identity is self-asserted. These must be resolved before the pilot.

### Milestone 9 — Incident Intelligence · COMPLETED (engineering milestone)

*Structured and semantic understanding of community reports — pipeline built and tested; no real-data accuracy claims.*

- **Extraction:** `core/extraction.py` — Pydantic v2 `ExtractedIncident` schema (strict, `extra="forbid"`, evidence spans, explicit `missing_information`) + deterministic `rules-v1` engine + pluggable `ExtractionEngine` protocol. No LLM provider wired (requires API key/cost approval). Extraction never invents coordinates, dates, severity or verification state.
- **Embeddings:** `core/embeddings.py` — `BAAI/bge-small-en-v1.5`, 384-dim, normalised, CPU-only sentence-transformers; model/version recorded per vector; empty input → no embedding; idempotent backfill (`scripts/backfill_embeddings.py`) — 204/204 reports embedded.
- **pgvector:** derivative image `safeher-postgis-pgvector:15-3.3` (`docker/postgres-pgvector/Dockerfile`) compiles pgvector v0.8.0 on the unchanged PostGIS 15-3.3 base — same PG 15.4, same volume, no data migration.
- **Schema:** `report_embeddings` (vector(384) + model/version metadata, FK to reports) and `duplicate_candidates` (similarity/distance/Δt/basis/reasons + review fields) via `scripts/create_incident_intelligence_tables.py`.
- **Duplicate detection:** `core/duplicate_detector.py` — PostGIS prefilter (same category, ≤50 m, active-model embeddings only) → temporal gate (occurrence time when both available, else submission time — basis recorded) → cosine ≥0.85. Produces **candidates only**; never merges/deletes/changes reports.
- **Human review:** `core/duplicate_review.py` + `scripts/review_duplicate.py` CLI — PENDING_REVIEW → CONFIRMED_DUPLICATE | NOT_DUPLICATE; row-locked, transactional; **no public endpoint**; reviewer id self-asserted (no moderator auth yet).
- **Isolation verified:** pipeline writes only to the two M9 tables; M8-B eligibility, SRI and graph untouched (72/72 pytest tests pass, incl. 31 new M9 tests).
- Live dry run on demo data: 64 spatial pairs → 2 candidates (identical synthetic descriptions — expected; these are candidates, not confirmed duplicates).
- **Known gaps:** no LLM extraction provider, extraction results not persisted to a table, no moderator authentication, no labelled evaluation set — precision/recall claims deferred until the community pilot produces real labelled pairs.
- Full details: `research/milestone_9_implementation_report.md`.

### Milestone 10 — Machine Learning and Evaluation · M10-A COMPLETE (research) / M10-B NOT STARTED

*M10-A (`research/milestone_10a_dataset_discovery_report.md`) found **no usable genuine incident-level dataset for Vijayawada** and zero genuine labelled records — supervised ML is deferred until the consented community pilot produces real labels.*

*Measurable incident classification — only with sufficient labelled data.*

- **Initial baseline:** TF-IDF + Logistic Regression (scikit-learn).
- Supervised training proceeds **only** when enough suitable labelled data exists. Transformer fine-tuning is conditional on an adequately sized, independently labelled dataset (preferably >300 useful examples with reasonable class balance).
- **Metrics:** per-class precision/recall, macro F1, confusion matrix, extraction and location accuracy, duplicate-detection P/R/F1, invalid-extraction rate.
- Prevent leakage from repeated contributors and near-duplicates.
- If data is insufficient, document the limitation — do not claim successful ML.

### Milestone 11 — Conditional Computer Vision · CONDITIONAL

*Investigate visual infrastructure intelligence — feasibility-gated.*

- Before any implementation: verify Mapillary Vistas coverage/licensing for relevant classes; assess local Vijayawada imagery availability; evaluate feasibility of collecting/annotating ~200–300 local images.
- **Candidate technologies:** PyTorch, OpenCV, Label Studio, FiftyOne, one pretrained detector/segmenter chosen after feasibility checks.
- Evaluate against independently labelled local test data (detection P/R/mAP or segmentation IoU/mIoU).
- **Hard limitations:** a detected streetlight does not prove it works; a detected footpath does not prove continuity. Visual evidence must retain source, timestamp, location, model version, confidence and verification status. Unknown stays unknown; unverified predictions must not silently modify SRI.

### Milestone 12 — Agentic Intelligence with LangGraph · PLANNED

*One controlled agent orchestrating existing deterministic capabilities.*

- **Technology:** LangGraph + Pydantic, calling existing Flask/PostGIS tools.
- **Planned tools:** `find_routes`, `analyse_route`, `get_incidents_nearby`, `get_safe_havens`, `get_infrastructure_evidence`, `verify_route_constraints`, `compare_routes`.
- **Workflow:** user intent → constraint extraction → tool orchestration → deterministic verification → grounded explanation.
- **The LLM must never:** invent incidents/coordinates/geometry/scores; mutate NetworkX weights; override user constraints silently; present uncertain evidence as fact.
- **Benchmark:** ~50–100 requests covering missing locations, conflicting constraints, unavailable routes, insufficient evidence, API failures. Measure tool-call accuracy, constraint satisfaction, groundedness, hallucinations, failure handling, latency, cost.

### Milestone 13 — Integration, Evaluation and Demonstration · PLANNED

- Integrate completed milestones; add automated/regression tests; stabilise Docker; limited Leaflet improvements; document APIs/architecture; final evaluation; research demonstration; deployment/CI where appropriate.
- Preserve the Flask + PostGIS + NetworkX + Leaflet architecture unless a demonstrated requirement justifies change.

---

## Technology Strategy

### Core (in use or agreed)

| Technology | Role |
|---|---|
| Python, Flask, Flask-CORS | Backend API |
| PostgreSQL + PostGIS | Spatial source of truth |
| SQLAlchemy, GeoAlchemy2, psycopg2 | ORM (init scripts) + raw DB access |
| OSMnx, Overpass/overpy | OSM ingestion |
| NetworkX | In-memory road graph & routing |
| Leaflet | Frontend map UI |
| Docker Compose | PostGIS container |
| scikit-learn | Planned: ML baselines (M10) |
| Sentence Transformers | In use: report embeddings (M9) — bge-small-en-v1.5 |
| pgvector | In use: vector storage (M9) — v0.8.0 on PostGIS image |
| Pydantic | In use: extraction schema (M9); planned M12 |
| LangGraph | Planned: agent orchestration (M12) |
| pytest | In use: automated testing (M8-B/M9; expansion in M13) |
| MLflow | Planned: experiment tracking **after** actual model training |

### Conditional (only if feasibility checks pass)

PyTorch, OpenCV, Label Studio, FiftyOne, one pretrained detection/segmentation model (Milestone 11). Ultralytics YOLO requires licensing review (AGPL-3.0 / commercial) before selection.

### Explicitly deferred (deliberate scope decisions, not forgotten tasks)

LlamaIndex, additional vector databases, DVC, LangSmith, Weights & Biases, PEFT/LoRA, Kafka, Kubernetes, CrewAI, AutoGen, React rewrite, transformer fine-tuning without sufficient data, authentication/trusted-contacts/SOS milestone (deprioritised).

---

## Research & Ethical Principles

- **Consent:** explicit opt-in for every community submission; withdrawal honoured via documented procedure.
- **Privacy:** anonymisation, coarse location precision (~110 m or edge-snapped), no unnecessary personal data, no scraping of personal/social-media sources without direct consent.
- **Human oversight:** verification and duplicate decisions require human review; no automatic merging.
- **Provenance:** clear distinction between `synthetic`, `community`, `imported`, `test` and `unknown` data; original descriptions preserved.
- **Honesty:** disclose missing/uncertain infrastructure data (`unknown` stays `unknown`); no claim that any route is completely safe; no unsupported accuracy claims.
- **Retention:** defined retention and deletion procedures for unverified reports.
- **Data integrity:** synthetic data may be used for development/testing only — never represented as real incidents or used for real-world performance claims.

---

## Repository Structure

```
safeher-ai/
├── backend/
│   ├── app.py                  # Flask entry point (blueprints, graph warm-up, static frontend)
│   ├── config.py               # POSTGRES_* env config
│   ├── api/                    # routes, analysis, safe_havens, sri, reports blueprints
│   ├── core/                   # routing_service, incident_engine, sri_engine,
│   │                           # route_analyzer, safety_score, verification (M8-B),
│   │                           # extraction/embeddings/duplicate_* (M9)
│   ├── db/models.py            # SQLAlchemy models (init_db only; drifts from live schema)
│   ├── flask_api/app.py        # ORPHANED TensorFlow prototype — not part of the product
│   └── scripts/                # migrations, ingestion, generators, verify_report.py,
│                               # review_duplicate.py, M9 intelligence CLIs
├── tests/                      # pytest suite (M8-B + M9 + engine unit tests — 82 total)
├── frontend/
│   ├── index.html              # Leaflet UI (M6 analysis panel — uncommitted changes)
│   └── index.html.bak          # untracked backup
├── ml_models/risk_prediction/  # ORPHANED prototype artifacts (model.h5, train.py)
├── data/synthetic/             # ORPHANED random dataset + generator
├── visualization/              # ORPHANED prototype visualisations
├── cache/                      # OSMnx cache artifact
├── research/                   # design docs + recovery/M7 audit documents
├── docker-compose.yml          # PostGIS+pgvector service (safeher-postgis-pgvector:15-3.3)
├── requirements.txt
└── test.http                   # ORPHANED — targets prototype endpoint
```

*Planned future components (M10–M13) — ML baselines, evaluation harnesses, conditional CV feasibility, LangGraph agent — do not exist yet.*

**Git status:** all milestone work through the project freeze is committed on `main`. Remaining uncommitted (preserved): `frontend/index.html` + `index.html.bak` (M6 UI), `docker-compose.yml` `${POSTGRES_PORT}` port override, `backend/scripts/add_provenance_columns.py`, and older untracked research documents.

---

## Getting Started

### 1. Clone and configure

```bash
git clone <repo-url> safeher-ai
cd safeher-ai
cp .env.example .env   # fill POSTGRES_USER / POSTGRES_PASSWORD / POSTGRES_DB / HOST / PORT
```

### 2. Install Python dependencies

`requirements.txt` is fully pinned. **PyTorch must be installed before
sentence-transformers** — the pinned CPU build (`torch==2.6.0+cpu`) is not
on PyPI and requires the PyTorch package index:

```bash
pip install torch==2.6.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install pytest==8.4.2   # test runner (also pinned in requirements.txt)
```

### 3. Start the database (PostgreSQL 15 + PostGIS + pgvector)

```bash
docker compose up -d --build postgis
```

This builds `safeher-postgis-pgvector:15-3.3` from
`docker/postgres-pgvector/Dockerfile` (pgvector 0.8.0 compiled on top of
`postgis/postgis:15-3.3`). To roll back to plain PostGIS, restore
`image: postgis/postgis:15-3.3` in `docker-compose.yml` and re-run
`docker compose up -d` — the data volume is untouched.

### 4. One-time database setup

> ⚠ `backend/scripts/init_db.py` has **known SQLAlchemy 2.x compatibility issues** identified in the recovery audit (`engine.execute()` was removed in SQLAlchemy 2.0, plus legacy `Query.get()` usage). The sequence below reflects the intended setup but is **not guaranteed to run cleanly** on the pinned SQLAlchemy 2.x environment — verify or repair before relying on it for a fresh database. Do **not** rerun destructive initialisation scripts on an existing database.

```bash
cd backend
python scripts/init_db.py                  # road graph import (requires OSMnx cache/network; see warning above)
python scripts/create_safe_havens_table.py && python scripts/import_safe_havens.py --seed
python scripts/create_edge_risk_table.py
python scripts/populate_road_metadata.py   # highway_type + is_lit from cached OSMnx graph
python scripts/generate_sri.py             # populate edge_risk_profiles
python scripts/add_report_columns.py       # report schema extension (M5)
python scripts/generate_demo_reports.py    # OPTIONAL synthetic demo reports
```

### 5. Milestone migrations (idempotent — safe to re-run, skip if already applied)

These are **additive, transactional migrations**, not destructive setup.
Run each once on a fresh database; all are safe to re-run.

```bash
cd backend

# M8-A — provenance/verification columns on community_reports
python scripts/add_provenance_columns.py

# M9 — pgvector extension + report_embeddings + duplicate_candidates tables
python scripts/create_incident_intelligence_tables.py

# M9 — generate embeddings for all existing reports (BAAI/bge-small-en-v1.5;
# downloads the model once from Hugging Face; fast on CPU)
python scripts/backfill_embeddings.py
```

Optional M9/M8 operations (manual/internal only — no public endpoints):

```bash
python scripts/find_duplicates.py                    # detect duplicate candidates
python scripts/review_duplicate.py --list            # show PENDING_REVIEW candidates
python scripts/review_duplicate.py --candidate-id <uuid> \
    --decision CONFIRMED_DUPLICATE --reviewer moderator:<name>
python scripts/verify_report.py --help               # M8-B internal verification CLI
```

### 6. Run the application

If the database already exists (e.g., the Docker volume is populated), skip
the setup and migration steps and go directly to:

```bash
cd backend
python app.py                # http://localhost:5000
```

### Automated tests

```bash
python -m pytest tests/ -v    # 82 tests (M8-B reporting + M9 intelligence + core-engine units)
```

### Manual integration checks

Require the server running on port 5000: `python scripts/test_route.py`, `test_sri.py`, `test_reports.py`, `test_analysis.py`.

---

## Project Status & Research Limitations

SafeHer AI is **frozen as a research-backed prototype**. This section states
honestly what exists and what does not.

### Completed and verified in code

- **M1–M6:** OSM/PostGIS spatial infrastructure, NetworkX routing, safe
  havens, deterministic SRI, incident-aware routing, explainable
  route-safety analysis.
- **M7:** incident-data audit and provenance design (research).
- **M8-A:** provenance migration applied (4 nullable columns; evidence-based
  classification of the 204 historical records).
- **M8-B:** verified-only routing eligibility
  (`source_type='community' AND status='VERIFIED'` within 7 days / 200 m),
  server-controlled provenance on new submissions, internal CLI
  verification, pytest suite.
- **M9:** incident intelligence — Pydantic extraction (rules-based; **no
  LLM provider integrated**), Sentence Transformers embeddings
  (`BAAI/bge-small-en-v1.5`, 384-dim, pgvector), duplicate-*candidate*
  detection, CLI human review.

### Research findings (M10-A)

- **No publicly accessible genuine geolocated incident-level dataset for
  Vijayawada was verified.** NCRB/MoRTH statistics are city-level
  aggregates — context, not per-report labels. SafetiPin has no Andhra
  Pradesh coverage. Foreign geocoded datasets are not Vijayawada evidence.
- **Zero genuine labelled Vijayawada incident records exist.** The 204
  stored reports are synthetic/test/unknown and are excluded from routing
  evidence and from any supervised training.
- **Supervised incident ML is deferred** — there is insufficient genuine
  labelled data to train or honestly evaluate a classifier.

### What this project is NOT

- Not deployed in any real-world public-safety environment.
- Not validated against actual community incident data.
- Not a claim that any route is safe — it provides evidence-based,
  explainable risk analysis only.
- M10-B and later milestones have **not started**.

### Known limitations carried forward

- Consent recording and moderator authentication are unresolved; the
  ~30-report community pilot has **not been conducted**.
- OSM `lit` tagging is sparse; `is_lit=false` may reflect missing source
  tags, not confirmed unlit roads (tri-state representation proposed,
  not implemented).
- Duplicate candidates are review candidates, never auto-confirmed;
  M9 intelligence never modifies SRI, routing or verification.
- Dev-grade security posture (Flask `debug=True`, wide-open CORS,
  unauthenticated report submission) — not for public deployment.

---

## Documentation

| Document | Contents |
|---|---|
| `research/project_recovery_report.md` | Full project recovery audit (Dec 2026) |
| `research/incident_data_audit.md` | M7 audit of all 204 reports |
| `research/incident_schema_design.md` | M7 provenance/verification schema design |
| `research/milestone_7_migration_plan.md` | M8-A migration SQL + rollback plan |
| `research/milestone_8_implementation_report.md` | M8-B reporting workflow + verified-only eligibility |
| `research/milestone_9_implementation_report.md` | M9 extraction/embeddings/duplicate-detection pipeline |
| `research/milestone_10a_dataset_discovery_report.md` | M10-A dataset feasibility audit — no usable Vijayawada incident dataset |
| `research/real_report_collection_protocol.md` | ~30-report consent pilot protocol |
| `research/safe_route_recommendation_engine_design.md` | Original engine design |
| `research/safeher_architecture_analysis.md` | Architecture analysis |
| `research/safeher_risk_index_design.md` | SRI design |
| `research/safeher_data_architecture.md` | Data architecture |
| `research/safeher_community_trust_reputation_design.md` | Trust/reputation design (deferred) |
| `research/safeher_explainability_uncertainty_engine_design.md` | Explainability design |
| `research/safeher_privacy_security_architecture_design.md` | Privacy/security design (deferred) |

---

**Author:** Shivangi Dubey
