# Milestone 8-B — Safe Reporting Workflow: Implementation Report

**Date:** 2026-12-23
**Status:** Implemented and tested. Awaiting review.

## 1. Files changed

| File | Change |
|---|---|
| `backend/core/incident_engine.py` | Added `ELIGIBLE_INCIDENTS_PREDICATE` constant; penalty query now filters on it |
| `backend/api/routes.py` | Route incident-count query uses the shared predicate |
| `backend/api/analysis.py` | Same predicate in the `/api/route/analyze` count query |
| `backend/api/reports.py` | Category aliases + `road_hazard`, optional `incident_occurred_at`, server-controlled provenance fields |
| `backend/core/verification.py` | **New** — internal verification state machine |
| `backend/scripts/verify_report.py` | **New** — CLI wrapper for verification (no HTTP endpoint) |
| `tests/conftest.py`, `tests/test_m8b_reporting.py` | **New** — pytest suite (41 tests) |
| `README.md` | Status table, API reference, M8 section, structure updated |

No frontend, Docker, SRI, routing-algorithm, or schema changes. The M8-A columns are untouched.

## 2. API changes

- `POST /api/reports`:
  - Accepts optional `incident_occurred_at` (ISO-8601; naive → UTC; future >5 min skew → 400; unparseable → 400). Stored separately from server-side `created_at`.
  - `lighting_failure` normalises to `poor_lighting` before validation/storage; `road_hazard` is now a valid category. Invalid categories → 400.
  - Server writes `source_type='community'`, `status='PENDING'`, `verified_at`/`verified_by` NULL, credibilities 1.0. Client-supplied `source_type`, `status`, `verified_*`, `*_credibility` are ignored (verified by test).
  - Response gains `status` and `source_type` fields (additive, backwards compatible).
- `/api/reports/statistics` category map now includes `road_hazard` (value 0 until used).
- **No new HTTP endpoints.** Verification is CLI-only.

## 3. Provenance handling

New submissions are recorded as `source_type='community'` — this records the **submission channel** truthfully. It does **not** assert consent: no consent mechanism exists, and every submission remains `PENDING` and therefore ineligible for routing until a verification decision is made through the internal workflow.

## 4. Category normalisation

`normalize_category()` applies `CATEGORY_ALIASES = {"lighting_failure": "poor_lighting"}` after lowercase/trim, then validates against `VALID_CATEGORIES` (now 6 values). Aliases never reach the DB — no duplicate categories.

## 5. Verification workflow & limitations

`core/verification.py::verify_report(report_id, decision, verifier_id, conn=None)`:

- State machine: `PENDING → VERIFIED | REJECTED` only; any other current status → `VerificationError`.
- `VERIFIED` requires `source_type='community'` — synthetic/test/unknown can never become eligible community incidents this way (they can still be `REJECTED` for moderation).
- Sets `status`, `verified_at=NOW()`, `verified_by=<verifier>` in one transaction with `SELECT … FOR UPDATE`.
- Exposed only via `backend/scripts/verify_report.py` CLI.

**Limitations (documented, not worked around):**
- **No moderator authentication.** `verified_by` is self-asserted text; anyone with DB access could run the CLI. Acceptable for a single-researcher pilot; must be replaced by authenticated moderation before real data collection at any scale.
- **No consent record.** The API cannot prove consent was obtained; the pilot protocol handles this procedurally (documented consent per report), and verification review is the human checkpoint.
- `verified_by` is VARCHAR, not a user FK — no users table exists (auth deprioritised).

## 6. Routing eligibility rule

Single shared constant in `core/incident_engine.py`:

```sql
source_type = 'community'
AND status = 'VERIFIED'
AND created_at >= NOW() - INTERVAL '7 days'
```

Applied identically to:
1. `get_active_incident_penalties()` (runtime penalty overlay),
2. `_count_active_reports_near_route()` in `api/routes.py`,
3. the same helper copy in `api/analysis.py`.

Unchanged: 200 m influence distance, distance tiers (+20/+12/+5), 3-step decay (1.0/0.7/0.4), [0,20] clamp, graph-cache immutability, base SRI, Dijkstra modes. Eligibility keys off `created_at` (submission time), **not** `incident_occurred_at` — tested explicitly.

## 7. Automated test results

`python -m pytest tests/ -v` → **41 passed, 0 failed** (~4 s).

Coverage:
- Eligibility matrix: all 10 source_type×status×age combinations (synthetic/test/unknown/community × PENDING/VERIFIED/REJECTED × fresh/expired) — only `community+VERIFIED+fresh` produces a penalty.
- Distance (>200 m → no penalty) and occurrence-time independence.
- Penalty math regression (tiers/decay/clamp unchanged).
- API: valid/alias/new/invalid categories, forced-field rejection, `incident_occurred_at` accept/reject paths.
- Verification: happy path, reject path, invalid transitions, non-community VERIFIED refusal, bad inputs, no public endpoint (404/405).
- Response-shape regression for statistics/route/analyze; graph-cache immutability.

DB-backed tests run in rolled-back transactions; API tests delete only their own inserted rows.

## 8. Database integrity results (post-implementation, VERIFIED)

| Check | Result |
|---|---|
| Total reports | 204 (unchanged) |
| source_type | synthetic 200 / test 2 / unknown 2 / community 0 |
| status | PENDING 204 |
| Fabricated verification/occurrence fields | 0 |
| Distinct descriptions / created_at range | 18 / 2026-06-25 → 2026-09-19 (unchanged) |
| Category distribution | unchanged (road_hazard count 0) |

All 204 pre-existing rows are byte-for-byte untouched (the migration UPDATE only ever wrote `source_type` in M8-A; M8-B made no data modifications).

## 9. Known limitations

- Open `/api/reports` endpoint still accepts unauthenticated submissions (now safely quarantined as PENDING/community, but volume/abuse controls don't exist).
- Verification CLI identity is self-asserted (no auth).
- No consent-record storage.
- `GET /api/reports*` browsing endpoints still return all reports including synthetic ones — acceptable for development; UI should eventually filter by `source_type`.
- `init_db.py` SQLAlchemy 2.x issues remain (pre-existing, out of scope).

## 10. Remaining work before pilot collection

1. Decide consent-record mechanism (procedural vs stored consent flag).
2. Decide moderator authentication approach (even a simple token-gated endpoint or authenticated CLI wrapper).
3. Update `generate_demo_reports.py` / `test_reports.py` to write `source_type` explicitly if they are ever re-run.
4. Optional: UI filter so synthetic/unknown reports are visually distinguished.
5. Pilot recruitment per `research/real_report_collection_protocol.md`.
