# SafeHer AI — Milestone 9 Implementation Report

**Incident Intelligence: structured extraction, embeddings, duplicate candidates, human review**

Date: 2026-12-23 · Status: implemented and tested (engineering milestone — no real-data claims)

---

## 1. Architecture and pipeline design

```
community_reports.description
        │
        ├── core/extraction.py      → ExtractedIncident (Pydantic v2 schema)
        │                            rules-v1 engine now; LLM engine is a
        │                            validated protocol — none wired in yet
        │
        └── core/embeddings.py      → BAAI/bge-small-en-v1.5 (384-dim,
                                     normalized) → report_embeddings (pgvector)
                                        │
                                        ▼
                          core/duplicate_detector.py
                            1. PostGIS prefilter: same category, ≤50 m,
                               both reports have active-model embedding
                            2. Temporal gate: |Δt| ≤ 2 h
                               (occurrence_time if BOTH occurred_at present,
                                else submission_time — basis is recorded)
                            3. Semantic gate: cosine ≥ 0.85
                                        │
                                        ▼
                          duplicate_candidates (PENDING_REVIEW)
                                        │
                                        ▼
                          core/duplicate_review.py + scripts/review_duplicate.py
                            PENDING_REVIEW → CONFIRMED_DUPLICATE | NOT_DUPLICATE
```

The intelligence pipeline is **read-only with respect to routing**: it writes
only to `report_embeddings` and `duplicate_candidates`. It never touches
`community_reports`, `edge_risk_profiles`, SRI, or the NetworkX graph.

## 2. Pydantic schema (`core/extraction.py`)

`ExtractedIncident` (Pydantic v2, `extra="forbid"`):

| Field | Type | Notes |
|---|---|---|
| category | Literal[6 canonical cats] \| None | same taxonomy as `api/reports.py` |
| summary | str \| None | ≤200 chars |
| severity_estimate | int 1–5 \| None | only when text explicitly supports it |
| occurrence_time_text | str \| None | verbatim mention, never parsed/invented |
| environmental_conditions | list[str] | keyword-evidenced |
| infrastructure_problems | list[str] | keyword-evidenced |
| safety_concerns | list[str] | keyword-evidenced |
| confidence | float 0–1 | heuristic |
| missing_information | list[str] | explicit unknowns |
| evidence | dict[str,str] | field → verbatim supporting span |

Guarantees enforced by tests: no coordinate/date/severity invention
(schema has no such fields and forbids extras), engine failures and
malformed output raise `ExtractionError`, empty descriptions rejected.

**Engine status:** `RuleBasedExtractor` (`rules-v1`) is the only wired
engine — deterministic, offline, no cost. An `ExtractionEngine` protocol
exists for a future LLM provider; every response is validated through the
same schema. **No LLM provider is configured** — that would introduce an
API key and recurring cost and requires explicit approval first.

## 3. Extraction approach

- Keyword/regex extraction over the canonical 6-category taxonomy.
- Category ordering fixed so `stalking` is not shadowed by `harassment`.
- Occurrence time captured as verbatim text only (`occurrence_time_text`);
  it is **not** written to `incident_occurred_at` — that column remains a
  validated API input only.
- Extraction output is currently not persisted to a table (no schema for it
  was requested); it is computed on demand. Persisting it is future work.

## 4. Embedding model

| Property | Value |
|---|---|
| Model | `BAAI/bge-small-en-v1.5` (Hugging Face) |
| Version tag | `EMBEDDING_VERSION = "1.0"` |
| Dimensions | 384 |
| Preprocessing | strip → collapse whitespace → lowercase (`preprocess()`) |
| Normalization | `normalize_embeddings=True` (unit vectors) |
| Runtime | sentence-transformers on CPU, lazy singleton |
| Empty input | zero vector, never stored |

Model artifacts are cached under the HF hub cache; no API key required.
Vectors from different models are never mixed — the detector and storage
key on `(report_id, embedding_model)`; a model change requires
re-generation, not reuse.

## 5. pgvector configuration

- Base image `postgis/postgis:15-3.3` (unchanged Postgres 15.4 / PostGIS
  3.3.4 / same named volume — zero data migration).
- New derivative image `safeher-postgis-pgvector:15-3.3`
  (`docker/postgres-pgvector/Dockerfile`) compiles pgvector **v0.8.0**
  from source against `postgresql-server-dev-15`.
- Debian bullseye is EOL: the dead `bullseye-pgdg` repo was repointed to
  PGDG's official archive `apt-archive.postgresql.org`, and the broken
  `bullseye-security` suite was dropped (build tools come from main only).
  `clang` + `llvm-11` are installed because PGXS builds LLVM bitcode.
- `CREATE EXTENSION vector` — version 0.8.0.

**Rollback:** set `image: postgis/postgis:15-3.3` in docker-compose and
`docker compose up -d`; the data volume is untouched. M9 objects are only
the `vector` extension plus the two new tables; `community_reports` is
unmodified (pre-M9 backup: `backups/safeher_pre_m9_20261223.sql`).

## 6. Database changes

```sql
CREATE EXTENSION vector;

report_embeddings (
  report_id UUID REFERENCES community_reports(report_id) ON DELETE CASCADE,
  embedding vector(384) NOT NULL,
  embedding_model VARCHAR(100) NOT NULL,
  embedding_version VARCHAR(50),
  created_at TIMESTAMPTZ DEFAULT NOW(),
  PRIMARY KEY (report_id, embedding_model)
);

duplicate_candidates (
  candidate_id UUID PK DEFAULT gen_random_uuid(),
  report_a_id UUID REFERENCES community_reports ON DELETE CASCADE,
  report_b_id UUID REFERENCES community_reports ON DELETE CASCADE,
  semantic_similarity DOUBLE PRECISION,
  spatial_distance_m DOUBLE PRECISION,
  time_difference_seconds DOUBLE PRECISION,
  temporal_basis VARCHAR(20),          -- 'occurrence_time' | 'submission_time'
  category_compatible BOOLEAN,
  reasons JSONB,
  status VARCHAR(20) CHECK (status IN
      ('PENDING_REVIEW','CONFIRMED_DUPLICATE','NOT_DUPLICATE')),
  created_at, reviewed_at, reviewed_by, review_notes,
  CHECK (report_a_id <> report_b_id),
  UNIQUE (report_a_id, report_b_id)
);
```

Indexes: `duplicate_candidates(status)`, `report_embeddings(embedding_model)`.
Migration script: `backend/scripts/create_incident_intelligence_tables.py`
(idempotent, transactional). Backfill: `scripts/backfill_embeddings.py`
→ **204/204 reports embedded** under `BAAI/bge-small-en-v1.5 v1.0`.

## 7. Duplicate detection methodology

`find_duplicate_candidates(conn, max_distance_m=50,
max_time_diff_seconds=7200, similarity_threshold=0.85)`:

1. **Spatial+category prefilter in PostGIS** — self-join on
   `community_reports` with `ST_DWithin(geography, 50 m)`, same category,
   canonical `a.report_id < b.report_id` ordering, INNER JOIN on
   active-model embeddings. Only surviving pairs are fetched for vectors —
   no N×N comparison.
2. **Temporal gate** — if *both* reports have `incident_occurred_at`, diff
   is on occurrence time (`basis='occurrence_time'`); otherwise on
   `created_at` submission time (`basis='submission_time'`, explicitly
   recorded — submission time is never silently treated as occurrence
   time). Pairs > 2 h apart are dropped.
3. **Semantic gate** — cosine similarity computed in numpy over the
   fetched vectors; pairs < 0.85 dropped.
4. Survivors are returned as candidate dicts (similarity, distance, Δt,
   basis, category compatibility, reasons) and optionally persisted via
   `record_duplicate_candidates()` as `PENDING_REVIEW`.

Persistence is idempotent and **never resets a review decision**:
`ON CONFLICT DO UPDATE` refreshes metrics/reasons only; `status`,
`reviewed_at`, `reviewed_by`, `review_notes` are untouched.

Live run on current data: 64 spatial pairs → **2 candidates**
(sim=1.000 — identical synthetic template descriptions, as expected for
generated demo data). These are *candidates*, not confirmed duplicates.

## 8. Human review workflow

- States: `PENDING_REVIEW` → `CONFIRMED_DUPLICATE` | `NOT_DUPLICATE`
  (decisions are final; row lock `FOR UPDATE`; transaction per decision).
- `review_candidate()` validates decision vocabulary, requires a non-empty
  reviewer id, rejects invalid transitions and unknown ids.
- CLI only: `scripts/review_duplicate.py --list` /
  `--candidate-id … --decision … --reviewer moderator:<name> [--notes]`.
- **No public HTTP endpoint exists.** Reviewer identity is self-asserted
  text — same limitation as the M8-B verifier CLI; there is no moderator
  authentication system.
- A review decision writes only to `duplicate_candidates`. It never merges,
  deletes, re-statuses or re-provenances reports (verified by test).

## 9. Tests and results

`tests/test_m9_incident_intelligence.py` — 31 tests; full suite
`python -m pytest tests/` → **72 passed** (41 M8-B regression + 31 M9).

Coverage:

- **Extraction:** valid output, no-invention (NULLs + missing_information),
  empty input, extra-field smuggling (coordinates/status rejected),
  invalid category, out-of-range severity, non-dict response, engine
  failure, valid engine output.
- **Embeddings:** 384 dims, empty/whitespace → zero vector, repeated text
  deterministic, preprocessing consistency, storage idempotency,
  model/version metadata, foreign-model vectors never satisfy lookups.
- **Detection:** identical pair flagged; orthogonal embeddings at same
  spot not flagged; 500 m distance not flagged; >2 h not flagged;
  different category not flagged; similarity-threshold boundary;
  occurrence-time vs submission-time basis; persistence preserves review.
- **Review:** confirm/reject, invalid transitions, bad inputs,
  never-modifies-reports (status/provenance identical, row count stable).
- **Regression:** PENDING duplicate candidates produce zero routing
  penalties; SRI table (2007 rows) and graph (818 nodes / 2005 edges)
  untouched.

All DB tests run in rolled-back transactions — no test rows persist.

## 10. Evaluation limitations

- The 204 existing reports are synthetic/test/unknown — **not a labelled
  dataset**. No precision/recall/F1 claims are made.
- Planned evaluation (future, requires the community pilot):
  - *Positive pairs:* reports confirmed as duplicates by human reviewers
    (`CONFIRMED_DUPLICATE`) form the positive set.
  - *Negative pairs:* spatially/temporally close pairs reviewed as
    `NOT_DUPLICATE`, plus random non-pairs.
  - Reviewers establish ground truth via `review_duplicate.py`; two-reviewer
    agreement should be measured before trusting labels.
  - Threshold calibration: sweep `similarity_threshold` (0.75–0.95),
    `max_distance_m` (25–100 m), `max_time_diff_seconds` (1–4 h) against the
    labelled set; report precision/recall/F1 per configuration.
  - Spatial/temporal thresholds evaluated independently by ablating each
    gate.
- Until a labelled set exists, detector output is **duplicate candidates
  for human review**, nothing more.

## 11. Security and privacy

- Embeddings are derived vectors of report text; they reveal no more than
  the description already stored in `community_reports`.
- No new public endpoints; review is CLI-only with self-asserted reviewer
  ids (documented limitation — no moderator auth exists).
- No external API calls at runtime: the embedding model is local
  (sentence-transformers + torch CPU). The only network use is the one-time
  HF model download.
- No report content is sent to third parties.

## 12. Remaining blockers / future work

- **No LLM extraction provider wired** — needs API key + cost approval.
  Rules engine is the interim solution.
- **Extraction results not persisted** — no `extraction_results` table yet;
  compute-on-demand only.
- **No moderator authentication** — verifier and reviewer identities are
  self-asserted strings.
- **No consent-record mechanism** (carried over from M8-B).
- **30-report community pilot: NOT STARTED** — and cannot produce
  meaningful duplicate labels until real reports exist.
- Embeddings exist for all 204 demo reports, but they are synthetic text —
  useful for pipeline verification only, not model evaluation.
- Optional: HNSW/IVFFlat index on `embedding` once report volume grows
  (exact cosine in Python is fine at current scale).

## 13. Files

**Created:**
- `backend/core/extraction.py`
- `backend/core/embeddings.py`
- `backend/core/duplicate_detector.py`
- `backend/core/duplicate_review.py`
- `backend/scripts/create_incident_intelligence_tables.py`
- `backend/scripts/backfill_embeddings.py`
- `backend/scripts/find_duplicates.py`
- `backend/scripts/review_duplicate.py`
- `docker/postgres-pgvector/Dockerfile`
- `tests/test_m9_incident_intelligence.py`
- `research/milestone_9_implementation_report.md` (this file)

**Modified:**
- `docker-compose.yml` — postgis service builds the pgvector derivative
  image (rollback note in comments)
- `requirements.txt` — pydantic 2.x, sentence-transformers, torch (CPU)
- `README.md` — M9 status section

**Unchanged (verified):** `community_reports` rows (204, all PENDING,
provenance intact), `edge_risk_profiles` (2007 rows, latest calc
2026-07-02), routing eligibility predicate, SRI formula, NetworkX graph.
